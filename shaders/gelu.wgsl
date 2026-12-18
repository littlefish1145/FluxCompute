@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> destination: array<f32>;

// Approximate erfc with a polynomial in t. Evaluate the negative GELU
// tail using erfc directly to avoid cancellation in 1 + erf(x).
fn erfc_positive(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let p = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
        - 0.284496736) * t + 0.254829592) * t;
    return p * exp(-x * x);
}

fn compute_at(i: u32) {
    if i >= arrayLength(&destination) {
        return;
    }
    let x = source[i];
    let tail = 0.5 * erfc_positive(abs(x) * 0.7071067811865476);
    destination[i] = x * select(1.0 - tail, tail, x < 0.0);
}
