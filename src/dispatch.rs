use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    sync::{Arc, Mutex, atomic::Ordering::Relaxed},
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use crate::{
    Buffer, Error, Gpu, Kernel, Result,
    device::Core,
    kernel::Pipeline,
    limit,
    memory::{Allocation, RawBuffer},
    profiler::{Profile, Timing},
};
use ash::vk;
use bytemuck::Pod;

const MAX_IDLE_SUBMISSION_RESOURCES: usize = 16;
const MAX_REUSABLE_DESCRIPTORS: u32 = 1024;

struct TaskState<T> {
    result: Option<T>,
    waker: Option<Waker>,
}

pub(crate) struct Task<T>(Mutex<TaskState<T>>);

impl<T> Task<T> {
    pub fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(TaskState {
            result: None,
            waker: None,
        })))
    }

    pub fn finish(&self, result: T) {
        let mut state = self.0.lock().unwrap();
        state.result = Some(result);
        let waker = state.waker.take();
        drop(state);
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    pub fn poll(&self, cx: &Context<'_>) -> Poll<T> {
        let mut state = self.0.lock().unwrap();
        if let Some(result) = state.result.take() {
            return Poll::Ready(result);
        }
        state.waker = Some(cx.waker().clone());
        Poll::Pending
    }
}

struct Fence {
    core: Arc<Core>,
    raw: vk::Fence,
}

impl Fence {
    fn wait(&self) -> Result<()> {
        unsafe {
            self.core
                .device
                .wait_for_fences(&[self.raw], true, u64::MAX)
        }?;
        Ok(())
    }

    fn completed(&self) -> Result<bool> {
        Ok(unsafe { self.core.device.get_fence_status(self.raw) }?)
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        unsafe { self.core.device.destroy_fence(self.raw, None) };
    }
}

pub(crate) struct Recorder {
    core: Arc<Core>,
    pool: vk::CommandPool,
    descriptors: vk::DescriptorPool,
    capacity: (u32, u32),
    pub command: vk::CommandBuffer,
    pub storage: Vec<Arc<Allocation>>,
    pub staging: Vec<Arc<RawBuffer>>,
    pipelines: Vec<Arc<Pipeline>>,
    timing: Option<Arc<Timing>>,
    measure_queue: bool,
}

impl Drop for Recorder {
    fn drop(&mut self) {
        // Owners release a submitted recorder only after completion or device shutdown.
        unsafe {
            self.core.device.destroy_command_pool(self.pool, None);
            self.core
                .device
                .destroy_descriptor_pool(self.descriptors, None);
        }
    }
}

struct Flight {
    fence: Arc<Fence>,
    recording: Recording,
}

enum Recording {
    Once(Recorder),
    Replay(Arc<Recorder>),
}

impl Recording {
    fn recorder(&self) -> &Recorder {
        match self {
            Self::Once(recorder) => recorder,
            Self::Replay(recorder) => recorder,
        }
    }
}

#[derive(Default)]
pub(crate) struct QueueState {
    in_flight: VecDeque<Flight>,
    idle: Vec<Recorder>,
    idle_fences: Vec<Arc<Fence>>,
}

impl QueueState {
    pub fn reap(&mut self) -> Result<()> {
        while let Some(flight) = self.in_flight.front() {
            if !flight.fence.completed()? {
                break;
            }
            let Flight { fence, recording } = self.in_flight.pop_front().unwrap();
            // A live Submission can still observe this fence as signaled.
            if Arc::strong_count(&fence) == 1
                && self.idle_fences.len() < MAX_IDLE_SUBMISSION_RESOURCES
            {
                self.idle_fences.push(fence);
            }
            if let Recording::Once(mut recorder) = recording
                && recorder.capacity.1 <= MAX_REUSABLE_DESCRIPTORS
            {
                recorder.reset()?;
                if self.idle.len() == MAX_IDLE_SUBMISSION_RESOURCES {
                    self.idle.remove(0);
                }
                self.idle.push(recorder);
            }
        }
        Ok(())
    }
}

/// A Vulkan submission that can be polled, awaited, or waited on.
pub struct Submission {
    gpu: Gpu,
    fence: Arc<Fence>,
    task: Option<Arc<Task<Result<()>>>>,
    pub(crate) queue_submit: Duration,
}

impl Submission {
    pub fn is_complete(&self) -> bool {
        self.fence.completed().unwrap_or(false)
    }

    pub fn wait(self) -> Result<()> {
        let Self { gpu, fence, .. } = self;
        fence.wait()?;
        drop(fence);
        gpu.poll()
    }

    fn wait_fence(gpu: &Gpu, fence: &Fence) -> Result<()> {
        fence.wait()?;
        gpu.poll()
    }
}

impl Future for Submission {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.task.is_none() {
            if self.is_complete() {
                return Poll::Ready(self.gpu.poll());
            }
            let task = Task::new();
            let done = task.clone();
            let fence = self.fence.clone();
            let gpu = self.gpu.clone();
            self.gpu.enqueue_poll(Box::new(move || {
                done.finish(Self::wait_fence(&gpu, &fence))
            }))?;
            self.task = Some(task);
        }
        self.task.as_ref().unwrap().poll(cx)
    }
}

struct Binding {
    id: u32,
    size: u64,
    allocation: Arc<Allocation>,
}

/// Describes one compute dispatch. Storage bindings belong to WGSL group 0.
pub struct Dispatch {
    gpu: Gpu,
    kernel: Kernel,
    bindings: Vec<Binding>,
    groups: [u32; 3],
    params: Vec<u32>,
    error: Option<Error>,
}

/// An ordered set of dispatches recorded into one Vulkan command buffer.
pub struct Batch {
    gpu: Gpu,
    commands: Vec<Dispatch>,
}

/// A pre-recorded batch with fixed pipelines, dispatch sizes, and buffer bindings.
pub struct Executable {
    gpu: Gpu,
    recorder: Arc<Recorder>,
    dispatches: u64,
}

impl Executable {
    /// Submit another execution on the device queue.
    pub fn launch(&self) -> Result<Submission> {
        self.gpu
            .submit_recording(Recording::Replay(self.recorder.clone()), self.dispatches)
    }
}

impl Gpu {
    /// Wait for submissions that were enqueued before this call acquired the queue.
    pub fn synchronize(&self) -> Result<()> {
        let fence = self
            .0
            .queue
            .lock()
            .unwrap()
            .in_flight
            .back()
            .map(|flight| flight.fence.clone());
        if let Some(fence) = fence {
            fence.wait()?;
            drop(fence);
        }
        self.poll()
    }

    pub fn dispatch(&self, kernel: &Kernel) -> Dispatch {
        Dispatch {
            gpu: self.clone(),
            kernel: kernel.clone(),
            bindings: Vec::new(),
            groups: [1, 1, 1],
            params: Vec::new(),
            error: self.same(&kernel.gpu, "kernel").err(),
        }
    }

    pub fn batch(&self) -> Batch {
        Batch {
            gpu: self.clone(),
            commands: Vec::new(),
        }
    }

    pub(crate) fn recorder(&self, sets: u32, descriptors: u32) -> Result<Recorder> {
        self.begin_recording(
            sets,
            descriptors,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        )
    }

    fn begin_recording(
        &self,
        sets: u32,
        descriptors: u32,
        usage: vk::CommandBufferUsageFlags,
    ) -> Result<Recorder> {
        let capacity = (sets, descriptors);
        let reusable = {
            let mut queue = self.0.queue.lock().unwrap();
            queue
                .idle
                .iter()
                .position(|recorder| recorder.capacity == capacity)
                .map(|index| queue.idle.swap_remove(index))
        };
        let recorder = match reusable {
            Some(recorder) => recorder,
            None => self.create_recorder(capacity)?,
        };
        unsafe {
            self.0.core.device.begin_command_buffer(
                recorder.command,
                &vk::CommandBufferBeginInfo::default().flags(usage),
            )
        }?;
        let destination = if sets == 0 {
            vk::PipelineStageFlags::TRANSFER
        } else {
            vk::PipelineStageFlags::COMPUTE_SHADER
        };
        // A compute dispatch can have zero storage bindings.
        let destination = destination | vk::PipelineStageFlags::COMPUTE_SHADER;
        recorder.barrier(
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
            destination,
        );
        Ok(recorder)
    }

    fn create_recorder(&self, capacity: (u32, u32)) -> Result<Recorder> {
        let (sets, descriptors) = capacity;
        let core = &self.0.core;
        let device = &core.device;
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(core.family)
                    .flags(vk::CommandPoolCreateFlags::TRANSIENT),
                None,
            )
        }?;
        let mut recorder = Recorder {
            core: core.clone(),
            pool,
            command: vk::CommandBuffer::null(),
            descriptors: vk::DescriptorPool::null(),
            capacity,
            storage: Vec::new(),
            staging: Vec::new(),
            pipelines: Vec::new(),
            timing: None,
            measure_queue: false,
        };
        recorder.command = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }?[0];
        if sets != 0 {
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(descriptors)];
            recorder.descriptors = unsafe {
                device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(sets)
                        .pool_sizes(&sizes),
                    None,
                )
            }?;
        }
        Ok(recorder)
    }

    pub(crate) fn submit_recorded(
        &self,
        recorder: Recorder,
        dispatches: u64,
    ) -> Result<Submission> {
        unsafe { self.0.core.device.end_command_buffer(recorder.command) }?;
        self.submit_recording(Recording::Once(recorder), dispatches)
    }

    fn submit_recording(&self, recording: Recording, dispatches: u64) -> Result<Submission> {
        let core = &self.0.core;
        let device = &core.device;
        let recorder = recording.recorder();
        let commands = [recorder.command];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        let mut queue = self.0.queue.lock().unwrap();
        queue.reap()?;
        let fence = if let Some(fence) = queue.idle_fences.pop() {
            unsafe { device.reset_fences(&[fence.raw]) }?;
            fence
        } else {
            let raw = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }?;
            Arc::new(Fence {
                core: core.clone(),
                raw,
            })
        };
        let start = recorder.measure_queue.then(Instant::now);
        unsafe { device.queue_submit(core.queue, &[submit], fence.raw) }?;
        let queue_submit = start.map_or(Duration::ZERO, |start| start.elapsed());
        queue.in_flight.push_back(Flight {
            fence: fence.clone(),
            recording,
        });
        self.0.submissions.fetch_add(1, Relaxed);
        self.0.dispatches.fetch_add(dispatches, Relaxed);
        Ok(Submission {
            gpu: self.clone(),
            fence,
            task: None,
            queue_submit,
        })
    }
}

impl Recorder {
    fn reset(&mut self) -> Result<()> {
        let device = &self.core.device;
        // The fence has completed and the recorder is exclusively owned.
        unsafe {
            device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            if self.descriptors != vk::DescriptorPool::null() {
                device.reset_descriptor_pool(
                    self.descriptors,
                    vk::DescriptorPoolResetFlags::empty(),
                )?;
            }
        }
        self.storage.clear();
        self.staging.clear();
        self.pipelines.clear();
        self.timing = None;
        self.measure_queue = false;
        Ok(())
    }

    pub fn copy(&self, src: vk::Buffer, dst: vk::Buffer, size: u64) {
        unsafe {
            self.core.device.cmd_copy_buffer(
                self.command,
                src,
                dst,
                &[vk::BufferCopy::default().size(size)],
            )
        };
    }

    pub fn fill(&self, buffer: vk::Buffer, bytes: u64, value: u32) {
        unsafe {
            self.core
                .device
                .cmd_fill_buffer(self.command, buffer, 0, bytes, value)
        };
    }

    pub fn host_read(&self) {
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            self.core.device.cmd_pipeline_barrier(
                self.command,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            )
        };
    }

    fn barrier(&self, source: vk::PipelineStageFlags, destination: vk::PipelineStageFlags) {
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        unsafe {
            self.core.device.cmd_pipeline_barrier(
                self.command,
                source,
                destination,
                vk::DependencyFlags::empty(),
                &[memory],
                &[],
                &[],
            )
        };
    }

    fn record(&mut self, dispatch: Dispatch, index: u32) -> Result<()> {
        let device = &self.core.device;
        let pipeline = dispatch.kernel.pipeline;
        unsafe {
            device.cmd_bind_pipeline(self.command, vk::PipelineBindPoint::COMPUTE, pipeline.raw)
        };
        if !dispatch.bindings.is_empty() {
            let layouts = [pipeline.descriptors];
            let set = unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.descriptors)
                        .set_layouts(&layouts),
                )
            }?[0];
            let infos: Vec<_> = dispatch
                .bindings
                .iter()
                .map(|binding| {
                    vk::DescriptorBufferInfo::default()
                        .buffer(binding.allocation.raw())
                        .range(binding.size)
                })
                .collect();
            let writes: Vec<_> = dispatch
                .bindings
                .iter()
                .zip(&infos)
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding.id)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(info))
                })
                .collect();
            unsafe {
                device.update_descriptor_sets(&writes, &[]);
                device.cmd_bind_descriptor_sets(
                    self.command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[set],
                    &[],
                );
            }
        }
        if !dispatch.params.is_empty() {
            unsafe {
                device.cmd_push_constants(
                    self.command,
                    pipeline.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytemuck::cast_slice(&dispatch.params),
                )
            };
        }
        let [x, y, z] = dispatch.groups;
        if let Some(timing) = &self.timing {
            timing.write(self.command, index * 2, vk::PipelineStageFlags::TOP_OF_PIPE);
        }
        unsafe { device.cmd_dispatch(self.command, x, y, z) };
        if let Some(timing) = &self.timing {
            timing.write(
                self.command,
                index * 2 + 1,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            );
        }
        self.storage.extend(
            dispatch
                .bindings
                .into_iter()
                .map(|binding| binding.allocation),
        );
        self.pipelines.push(pipeline);
        Ok(())
    }
}

impl Dispatch {
    /// Provide the single WGSL f32 push constant without specializing the pipeline.
    pub fn push_f32(self, value: f32) -> Self {
        self.push_words(&[value.to_bits()])
    }

    /// Supply the WGSL push block in native 32-bit words, including any padding.
    pub fn push_words(mut self, words: &[u32]) -> Self {
        self.params = words.to_vec();
        self
    }

    pub(crate) fn bind_if_used<T: Pod>(self, id: u32, buffer: &Buffer<T>) -> Self {
        if self
            .kernel
            .pipeline
            .bindings
            .iter()
            .any(|&(binding, _)| binding == id)
        {
            self.bind(id, buffer)
        } else {
            self
        }
    }

    pub fn bind<T: Pod>(mut self, id: u32, buffer: &Buffer<T>) -> Self {
        if self.error.is_some() {
            return self;
        }
        if let Err(error) = self.gpu.same(&buffer.gpu, "buffer") {
            self.error = Some(error);
        } else if self.bindings.iter().any(|binding| binding.id == id) {
            self.error = Some(Error::Argument(format!("duplicate binding {id}")));
        } else if !buffer.bytes.is_multiple_of(4) || buffer.raw.is_none() {
            self.error = Some(Error::Argument(format!(
                "storage binding {id} requires a nonempty, four-byte-aligned size"
            )));
        } else {
            self.bindings.push(Binding {
                id,
                size: buffer.bytes,
                allocation: buffer.raw.as_ref().unwrap().clone(),
            });
        }
        self
    }

    pub fn workgroups(mut self, groups: [u32; 3]) -> Self {
        self.groups = groups;
        self
    }

    pub fn submit(self) -> Result<Submission> {
        self.gpu.clone().batch().push(self).submit()
    }

    pub fn profile(self) -> Result<Profile> {
        self.gpu.clone().batch().push(self).profile()
    }
}

impl Batch {
    pub fn push(mut self, command: Dispatch) -> Self {
        self.enqueue(command);
        self
    }

    pub(crate) fn enqueue(&mut self, command: Dispatch) {
        self.commands.push(command);
    }

    pub fn submit(self) -> Result<Submission> {
        self.encode(None, false)
    }

    pub fn profile(self) -> Result<Profile> {
        crate::profiler::profile(self.gpu.clone(), self)
    }

    /// Pre-record fixed bindings and dispatch sizes for repeated execution.
    pub fn compile(self) -> Result<Executable> {
        let gpu = self.gpu.clone();
        let (recorder, dispatches) =
            self.record(None, false, vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)?;
        unsafe { gpu.0.core.device.end_command_buffer(recorder.command) }?;
        Ok(Executable {
            gpu,
            recorder: Arc::new(recorder),
            dispatches,
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.commands.len()
    }

    pub(crate) fn encode(
        self,
        timing: Option<Arc<Timing>>,
        measure_queue: bool,
    ) -> Result<Submission> {
        let gpu = self.gpu.clone();
        let (recorder, count) = self.record(
            timing,
            measure_queue,
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
        )?;
        gpu.submit_recorded(recorder, count)
    }

    fn record(
        self,
        timing: Option<Arc<Timing>>,
        measure_queue: bool,
        usage: vk::CommandBufferUsageFlags,
    ) -> Result<(Recorder, u64)> {
        let Self { gpu, commands } = self;
        let mut sets = 0u32;
        let mut descriptors = 0u32;
        for command in &commands {
            let bindings = &command.bindings;
            sets += u32::from(!bindings.is_empty());
            descriptors = descriptors
                .checked_add(bindings.len() as u32)
                .ok_or_else(|| Error::Argument("too many descriptors in batch".into()))?;
        }
        let mut recorder = gpu.begin_recording(sets, descriptors, usage)?;
        if let Some(timing) = &timing {
            timing.reset(recorder.command);
        }
        recorder.timing = timing;
        recorder.measure_queue = measure_queue;
        let count = commands.len() as u64;
        for (index, mut command) in commands.into_iter().enumerate() {
            if let Some(error) = command.error.take() {
                return Err(error);
            }
            gpu.same(&command.gpu, "dispatch")?;
            if command.kernel.pipeline.push_bytes as usize != command.params.len() * 4 {
                return Err(Error::Argument(
                    "dispatch push constant size does not match kernel".into(),
                ));
            }
            for (count, max) in command.groups.into_iter().zip(gpu.0.core.grid_limits) {
                limit("workgroups per dimension", count.into(), max.into())?;
            }
            command.bindings.sort_unstable_by_key(|binding| binding.id);
            let expected = &command.kernel.pipeline.bindings;
            if !command
                .bindings
                .iter()
                .map(|binding| binding.id)
                .eq(expected.iter().map(|&(id, _)| id))
            {
                return Err(Error::Validation(format!(
                    "expected bindings {:?}",
                    expected.iter().map(|&(id, _)| id).collect::<Vec<_>>()
                )));
            }
            for (binding, &(_, min)) in command.bindings.iter().zip(expected) {
                if binding.size < min {
                    return Err(Error::Validation(format!(
                        "binding {} needs at least {min} bytes",
                        binding.id
                    )));
                }
            }
            if index != 0 {
                recorder.barrier(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
            }
            recorder.record(command, index as u32)?;
        }
        Ok((recorder, count))
    }
}
