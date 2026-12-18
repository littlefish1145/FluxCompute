use std::time::Duration;

pub fn samples(case: &str, metric: &str, values: &mut [Duration]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let micros = |index: usize| values[index].as_secs_f64() * 1e6;
    let p50 = micros(values.len() / 2);
    if std::env::var_os("FLUXCOMPUTE_BENCH_TSV").is_some() {
        let p95 = micros((values.len() * 95).div_ceil(100) - 1);
        let min = micros(0);
        let max = micros(values.len() - 1);
        println!(
            "FLUX_SAMPLE\t{case}\t{metric}\t{}\t{p50:.6}\t{p95:.6}\t{min:.6}\t{max:.6}",
            values.len()
        );
    }
    Some(p50)
}

pub fn counter(case: &str, metric: &str, value: f64) {
    if std::env::var_os("FLUXCOMPUTE_BENCH_TSV").is_some() {
        println!("FLUX_COUNTER\t{case}\t{metric}\t{value:.9}");
    }
}
