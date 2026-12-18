use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{Batch, Gpu, Result, device::Core, limit};
use ash::vk;

/// CPU submission, total wall time and optional GPU time for each dispatch.
#[derive(Debug, Clone)]
pub struct Profile {
    pub cpu_submit: Duration,
    /// Time spent inside vkQueueSubmit. Included in cpu_submit.
    pub queue_submit: Duration,
    pub wall: Duration,
    pub gpu_passes: Option<Vec<Duration>>,
}

pub(crate) struct Timing {
    core: Arc<Core>,
    queries: vk::QueryPool,
    count: u32,
}

impl Timing {
    fn new(core: &Arc<Core>, passes: usize) -> Result<Self> {
        limit(
            "profiled batch passes",
            passes as u64,
            u64::from(u32::MAX / 2),
        )?;
        let count = passes as u32 * 2;
        let queries = unsafe {
            core.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(count),
                None,
            )
        }?;
        Ok(Self {
            core: core.clone(),
            queries,
            count,
        })
    }

    pub fn reset(&self, command: vk::CommandBuffer) {
        unsafe {
            self.core
                .device
                .cmd_reset_query_pool(command, self.queries, 0, self.count)
        };
    }

    pub fn write(&self, command: vk::CommandBuffer, index: u32, stage: vk::PipelineStageFlags) {
        unsafe {
            self.core
                .device
                .cmd_write_timestamp(command, stage, self.queries, index)
        };
    }

    fn results(&self) -> Result<Vec<Duration>> {
        let mut values = vec![0u64; self.count as usize];
        unsafe {
            self.core.device.get_query_pool_results(
                self.queries,
                0,
                &mut values,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }?;
        let period = f64::from(self.core.timestamp_period) * 1e-9;
        let mask = u64::MAX >> (64 - self.core.timestamp_bits);
        Ok(values
            .chunks_exact(2)
            .map(|pair| {
                Duration::from_secs_f64((pair[1].wrapping_sub(pair[0]) & mask) as f64 * period)
            })
            .collect())
    }
}

impl Drop for Timing {
    fn drop(&mut self) {
        unsafe { self.core.device.destroy_query_pool(self.queries, None) };
    }
}

pub(crate) fn profile(gpu: Gpu, batch: Batch) -> Result<Profile> {
    let timing = if gpu.capabilities().timestamps && batch.len() != 0 {
        Some(Arc::new(Timing::new(&gpu.0.core, batch.len())?))
    } else {
        None
    };
    let start = Instant::now();
    let submission = batch.encode(timing.clone(), true)?;
    let cpu_submit = start.elapsed();
    let queue_submit = submission.queue_submit;
    submission.wait()?;
    let gpu_passes = timing.map(|timing| timing.results()).transpose()?;
    Ok(Profile {
        cpu_submit,
        queue_submit,
        wall: start.elapsed(),
        gpu_passes,
    })
}
