override tree_width:u32;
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

fn pair(base:u32, offset:u32) -> f32 {
    let i = base + offset;
    let j = i + tree_width;
    var value = 0.0;
    if i < input_count() { value = read_value(i); }
    else if mode != 0u { value = read_value(base); }
    if j < input_count() { value = combine(value, read_value(j)); }
    return value;
}

fn full(i: u32) -> f32 {
    return combine(read_value(i), read_value(i + tree_width));
}

fn four_full(i: u32) -> f32 {
    let q = tree_width / 4u;
    return combine(combine(full(i), full(i + 2u*q)),
                   combine(full(i + q), full(i + 3u*q)));
}

fn four_tail(base: u32, i: u32) -> f32 {
    let q = tree_width / 4u;
    return combine(combine(pair(base,i), pair(base,i + 2u*q)),
                   combine(pair(base,i + q), pair(base,i + 3u*q)));
}

@compute @workgroup_size(workgroup_width)
fn main(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) id: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let group = id.x + id.y * groups.x;
    if group >= arrayLength(&output) { return; }
    let base = group * 2u * tree_width;
    // Preserve the original tree, including the padding in the last group.
    var value: f32;
    if tree_width < 8u {
        value = pair(base, lane);
    } else if input_count() - base >= 2u * tree_width {
        value = combine(four_full(base + lane), four_full(base + lane + workgroup_width));
    } else {
        value = combine(four_tail(base, lane), four_tail(base, lane + workgroup_width));
    }
    partial[lane] = value;
    workgroupBarrier();
    for (var stride = workgroup_width / 2u; stride != 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] = combine(partial[lane], partial[lane + stride]);
        }
        workgroupBarrier();
    }
    if lane == 0u { output[group] = finish(partial[0]); }
}
