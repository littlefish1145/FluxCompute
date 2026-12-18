@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> stride: u32;

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    var sum = input[i];
    if i >= stride { sum += input[i - stride]; }
    output[i] = sum;
}
