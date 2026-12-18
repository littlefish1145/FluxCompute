use fluxcompute::{Gpu, GpuOptions, Result};
use std::time::Instant;

#[test]
#[ignore = "requires at least 256 MiB available Vulkan memory"]
fn reuse_large_buffers() -> Result<()> {
    for (name, gpu) in [
        (
            "128MiB",
            Gpu::new(GpuOptions {
                pool_budget: 128 << 20,
                ..Default::default()
            })?,
        ),
        ("auto", Gpu::auto()?),
    ] {
        let mut timings = Vec::new();
        let mut host = Vec::new();
        for _ in 0..13 {
            gpu.synchronize()?;
            let start = Instant::now();
            let buf = gpu.alloc::<u8>(160 << 20)?;
            host.push(start.elapsed().as_micros());
            gpu.synchronize()?;
            drop(buf);
            timings.push(start.elapsed().as_micros());
        }
        timings[3..].sort_unstable();
        host[3..].sort_unstable();
        let s = gpu.stats();
        println!(
            "{name} first_us={} wall_p50_us={} host_p50_us={} hits={} misses={} cached={}",
            timings[0], timings[7], host[7], s.pool_hits, s.pool_misses, s.pool_idle_bytes
        );
        if name == "128MiB" {
            assert_eq!(s.pool_hits, 0);
        }
        if name == "auto" && gpu.pool_budget() >= 256 << 20 {
            assert_eq!((s.pool_hits, s.pool_misses), (12, 1));
        }
        gpu.trim_storage_cache();
        assert_eq!(gpu.storage_stats().cached_bytes, 0);
    }
    Ok(())
}
