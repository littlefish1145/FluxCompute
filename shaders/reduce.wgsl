// The caller supplies read_value, input_count and the output binding.
override workgroup_width: u32;
override mode: u32;
var<workgroup> partial: array<f32, 256>;

fn combine(a: f32, b: f32) -> f32 {
    switch mode {
        case 1u: { return max(a, b); }
        case 2u: { return min(a, b); }
        default: { return a + b; }
    }
}

@compute @workgroup_size(workgroup_width)
fn main(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let group = id.x + id.y * groups.x;
    if group >= arrayLength(&output) { return; }
    let base = group * 2u * workgroup_width;
    let i = base + lane;
    let j = i + workgroup_width;
    var value = 0.0;
    if mode != 0u { value = read_value(base); }
    if i < input_count() { value = read_value(i); }
    if j < input_count() { value = combine(value, read_value(j)); }
    partial[lane] = value;
    workgroupBarrier();
    for (var stride = workgroup_width / 2u; stride != 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] = combine(partial[lane], partial[lane + stride]);
        }
        workgroupBarrier();
    }
    if lane == 0u { output[group] = partial[0]; }
}
