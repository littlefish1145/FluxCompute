@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<u32>;

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    output[i] = 0xffffffffu;
    if i < arrayLength(&input) { output[i] = input[i]; }
}
