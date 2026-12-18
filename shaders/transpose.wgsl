@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> shape: vec2<u32>;

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    let col = i / shape.x;
    let row = i % shape.x;
    output[i] = input[row * shape.y + col];
}
