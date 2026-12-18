use std::{
    sync::mpsc,
    time::{Duration, Instant},
};

use wgpu::util::DeviceExt;

use super::{BenchResult, Measurements, WARMUP, WGSL};

pub(super) fn measure(
    adapter_info: &fluxcompute::AdapterInfo,
    grid: [u32; 3],
    input_a: &[f32],
    input_b: &[f32],
    runs: usize,
    passes: u32,
    inline_passes: bool,
) -> BenchResult<Measurements> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .enumerate_adapters(wgpu::Backends::VULKAN)
        .into_iter()
        .find(|adapter| {
            let candidate = adapter.get_info();
            candidate.vendor == adapter_info.vendor
                && candidate.device == adapter_info.device
                && candidate.name == adapter_info.name
        })
        .ok_or("could not select the same Vulkan adapter for the wgpu baseline")?;
    let features = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: features,
        required_limits: adapter.limits(),
        ..Default::default()
    }))?;
    let bytes = std::mem::size_of_val(input_a) as u64;
    let make_input = |data: &[f32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let a = make_input(input_a);
    let b = make_input(input_b);
    let out = buffer(
        &device,
        bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let layout = pipeline.get_bind_group_layout(0);
    let entries = [&a, &b, &out].map(|buffer| buffer.as_entire_binding());
    let entries = std::array::from_fn::<_, 3, _>(|i| wgpu::BindGroupEntry {
        binding: i as u32,
        resource: entries[i].clone(),
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &entries,
    });
    let timing = features.contains(wgpu::Features::TIMESTAMP_QUERY).then(|| {
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve = buffer(
            &device,
            16,
            wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        );
        let read = buffer(
            &device,
            16,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        );
        (queries, resolve, read)
    });
    let mut measured = Measurements::default();
    for i in 0..WARMUP + runs {
        let start = Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        if inline_passes {
            // One pass, many dispatches: isolates dispatch cost from pass boundaries.
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: timing.as_ref().map(|(queries, _, _)| {
                    wgpu::ComputePassTimestampWrites {
                        query_set: queries,
                        beginning_of_pass_write_index: Some(0),
                        end_of_pass_write_index: Some(1),
                    }
                }),
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            for _ in 0..passes {
                pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
            }
        } else {
            for pass_index in 0..passes {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: timing.as_ref().and_then(|(queries, _, _)| {
                        let beginning = (pass_index == 0).then_some(0);
                        let end = (pass_index + 1 == passes).then_some(1);
                        (beginning.is_some() || end.is_some()).then(|| {
                            wgpu::ComputePassTimestampWrites {
                                query_set: queries,
                                beginning_of_pass_write_index: beginning,
                                end_of_pass_write_index: end,
                            }
                        })
                    }),
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &group, &[]);
                pass.dispatch_workgroups(grid[0], grid[1], grid[2]);
            }
        }
        if let Some((queries, resolve, read)) = &timing {
            encoder.resolve_query_set(queries, 0..2, resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, read, 0, 16);
        }
        let submit = queue.submit([encoder.finish()]);
        let cpu = start.elapsed() / passes;
        let gpu = if let Some((_, _, read)) = &timing {
            let ticks = mapped(&device, read, submit, |data| {
                let begin = u64::from_ne_bytes(data[..8].try_into().unwrap());
                let end = u64::from_ne_bytes(data[8..].try_into().unwrap());
                end.wrapping_sub(begin)
            })?;
            Some(Duration::from_secs_f64(
                ticks as f64 * f64::from(queue.get_timestamp_period()) * 1e-9 / f64::from(passes),
            ))
        } else {
            device.poll(wgpu::PollType::wait_indefinitely())?;
            None
        };
        if i >= WARMUP {
            measured.push(gpu, cpu, start.elapsed() / passes);
        }
    }
    let read = buffer(
        &device,
        bytes,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
    mapped(&device, &read, queue.submit([encoder.finish()]), |data| {
        assert!(
            bytemuck::cast_slice::<u8, f32>(data)
                .iter()
                .all(|&x| x == 3.75)
        );
    })?;
    Ok(measured)
}

fn buffer(device: &wgpu::Device, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn mapped<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    index: wgpu::SubmissionIndex,
    read: impl FnOnce(&[u8]) -> T,
) -> BenchResult<T> {
    let (send, receive) = mpsc::channel();
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: Some(index),
        timeout: None,
    })?;
    receive.recv()??;
    let view = slice.get_mapped_range();
    let result = read(&view);
    drop(view);
    buffer.unmap();
    Ok(result)
}
