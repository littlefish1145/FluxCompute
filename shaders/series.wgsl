@group(0) @binding(0) var<storage, read> params: array<u32, 3>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

fn compute_at(i: u32) {
    let len = arrayLength(&output);
    if i >= len { return; }
    if params[0] == 0u {
        output[i] = f32(bitcast<i32>(params[1]) + i32(i));
        return;
    }
    let start = bitcast<f32>(params[1]);
    let end = bitcast<f32>(params[2]);
    if i == 0u { output[i] = start; return; }
    if i == len - 1u { output[i] = end; return; }
    let t = f32(i) / f32(len - 1u);
    output[i] = start * (1.0 - t) + end * t;
}
