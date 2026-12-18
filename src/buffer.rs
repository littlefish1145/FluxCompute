use std::{
    future::Future,
    marker::PhantomData,
    mem::size_of,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use crate::{
    Error, Gpu, Result, Submission,
    dispatch::Task,
    limit,
    memory::{Allocation, RawBuffer},
};
use ash::vk;
use bytemuck::Pod;

/// A logical array in device memory. Clones share the same storage.
#[derive(Clone)]
pub struct Buffer<T: Pod> {
    pub(crate) gpu: Gpu,
    pub(crate) raw: Option<Arc<Allocation>>,
    pub(crate) bytes: u64,
    len: usize,
    element: PhantomData<T>,
}

pub type Array<T = f32> = Buffer<T>;

pub struct Readback<T: Pod> {
    task: Arc<Task<Result<Vec<T>>>>,
}

struct Pending {
    staging: Arc<RawBuffer>,
    submission: Submission,
}

impl<T: Pod> Future for Readback<T> {
    type Output = Result<Vec<T>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.task.poll(cx)
    }
}

impl Gpu {
    /// Upload host data to device storage. Subsequent submissions see the uploaded data.
    pub fn upload<T: Pod>(&self, data: &[T]) -> Result<Buffer<T>> {
        let buffer = self.allocate(data.len())?;
        self.upload_into(&buffer, data)?;
        Ok(buffer)
    }

    pub(crate) fn upload_into<T: Pod>(&self, buffer: &Buffer<T>, data: &[T]) -> Result<()> {
        debug_assert_eq!(buffer.len(), data.len());
        if let Some(raw) = &buffer.raw {
            let bytes = bytemuck::cast_slice(data);
            let size = buffer.bytes.next_multiple_of(4);
            let staging = Arc::new(RawBuffer::new(
                &self.0.core,
                size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                true,
            )?);
            if bytes.len().is_multiple_of(4) {
                staging.write(bytes)?;
            } else {
                let mut padded = bytes.to_vec();
                padded.resize(size as usize, 0);
                staging.write(&padded)?;
            }
            let mut recorder = self.recorder(0, 0)?;
            recorder.copy(staging.raw, raw.raw(), size);
            recorder.staging.push(staging);
            recorder.storage.push(raw.clone());
            self.submit_recorded(recorder, 0)?;
        }
        Ok(())
    }

    pub fn alloc<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        let buffer = self.allocate(len)?;
        if let Some(raw) = &buffer.raw {
            let mut recorder = self.recorder(0, 0)?;
            recorder.fill(raw.raw(), buffer.bytes.next_multiple_of(4), 0);
            recorder.storage.push(raw.clone());
            self.submit_recorded(recorder, 0)?;
        }
        Ok(buffer)
    }

    pub(crate) fn allocate<T: Pod>(&self, len: usize) -> Result<Buffer<T>> {
        if size_of::<T>() == 0 {
            return Err(Error::Argument("zero-sized buffer element type".into()));
        }
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::Argument("buffer length overflow".into()))?
            as u64;
        let raw = if bytes == 0 {
            None
        } else {
            let padded = bytes
                .checked_next_multiple_of(4)
                .ok_or_else(|| Error::Argument("buffer size overflow".into()))?;
            let limits = &self.0.caps.limits;
            limit(
                "storage binding bytes",
                bytes,
                limits.max_storage_buffer_binding_size.into(),
            )?;
            limit("buffer bytes", padded, limits.max_buffer_size)?;
            self.poll()?;
            Some(
                self.0
                    .pool
                    .take(&self.0.core, bytes, limits.max_buffer_size)?,
            )
        };
        Ok(Buffer {
            gpu: self.clone(),
            raw,
            bytes,
            len,
            element: PhantomData,
        })
    }

    pub(crate) fn copy_into<T: Pod>(&self, src: &Buffer<T>, dst: &Buffer<T>) -> Result<()> {
        if let (Some(source), Some(dest)) = (&src.raw, &dst.raw) {
            let mut recorder = self.recorder(0, 0)?;
            recorder.copy(source.raw(), dest.raw(), dst.bytes.next_multiple_of(4));
            recorder.storage.extend([source.clone(), dest.clone()]);
            self.submit_recorded(recorder, 0)?;
        }
        Ok(())
    }
}

impl<T: Pod> Buffer<T> {
    pub(crate) fn reinterpret<U: Pod>(&self, len: usize) -> Result<Buffer<U>> {
        let bytes = len
            .checked_mul(size_of::<U>())
            .ok_or_else(|| Error::Argument("buffer reinterpretation overflow".into()))?
            as u64;
        if size_of::<U>() == 0 || bytes > self.bytes.next_multiple_of(4) {
            return Err(Error::Argument(
                "buffer reinterpretation exceeds allocated bytes".into(),
            ));
        }
        limit(
            "storage binding bytes",
            bytes,
            self.gpu
                .capabilities()
                .limits
                .max_storage_buffer_binding_size
                .into(),
        )?;
        Ok(Buffer {
            gpu: self.gpu.clone(),
            raw: self.raw.clone(),
            bytes,
            len,
            element: PhantomData,
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    pub fn to_vec(&self) -> Result<Vec<T>> {
        self.read()
    }

    pub fn read(&self) -> Result<Vec<T>> {
        let Some(pending) = self.start_read()? else {
            return Ok(Vec::new());
        };
        decode(pending, self.len)
    }

    pub fn read_async(&self) -> Result<Readback<T>>
    where
        T: Send,
    {
        let task = Task::new();
        if let Some(pending) = self.start_read()? {
            let done = task.clone();
            let len = self.len;
            self.gpu
                .enqueue_poll(Box::new(move || done.finish(decode(pending, len))))?;
        } else {
            task.finish(Ok(Vec::new()));
        }
        Ok(Readback { task })
    }

    fn start_read(&self) -> Result<Option<Pending>> {
        let Some(raw) = &self.raw else {
            return Ok(None);
        };
        let size = self.bytes.next_multiple_of(4);
        let staging = Arc::new(RawBuffer::new(
            &self.gpu.0.core,
            size,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
        )?);
        let mut recorder = self.gpu.recorder(0, 0)?;
        recorder.copy(raw.raw(), staging.raw, size);
        recorder.host_read();
        recorder.staging.push(staging.clone());
        recorder.storage.push(raw.clone());
        let submission = self.gpu.submit_recorded(recorder, 0)?;
        Ok(Some(Pending {
            staging,
            submission,
        }))
    }
}

fn decode<T: Pod>(pending: Pending, len: usize) -> Result<Vec<T>> {
    pending.submission.wait()?;
    let mut result = vec![T::zeroed(); len];
    pending
        .staging
        .read(bytemuck::cast_slice_mut(&mut result))?;
    Ok(result)
}
