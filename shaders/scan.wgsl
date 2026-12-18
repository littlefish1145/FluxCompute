@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
var<push_constant> stride: u32;

fn pair(i: u32) -> f32 {
    var sum = input[i];
    if i >= stride { sum += input[i - stride]; }
    return sum;
}

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    var sum = pair(i);
    if i >= stride * 2u { sum += pair(i - stride * 2u); }
    output[i] = sum;
}
