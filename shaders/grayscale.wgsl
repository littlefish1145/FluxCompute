@group(0) @binding(0) var<storage, read> rgba: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    output[i] = dot(rgba[i].xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
}
