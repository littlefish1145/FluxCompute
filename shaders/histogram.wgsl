@group(0) @binding(0) var<storage, read> input: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<atomic<u32>>;

fn compute_at(i: u32) {
    if i >= arrayLength(&input) { return; }
    let value = input[i];
    if value < arrayLength(&output) {
        atomicAdd(&output[value], 1u);
    }
}
