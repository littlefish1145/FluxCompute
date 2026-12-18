override lanes: u32;
var<push_constant> cols: u32;
var<workgroup> scratch: array<f32, 256>;

fn row_sum(lane: u32, value: f32) -> f32 {
    scratch[lane] = value;
    for (var stride = lanes / 2u; stride != 0u; stride /= 2u) {
        workgroupBarrier();
        if lane < stride { scratch[lane] += scratch[lane + stride]; }
    }
    workgroupBarrier();
    let result = scratch[0];
    // All readers must finish before a second reduction reuses scratch.
    workgroupBarrier();
    return result;
}

@compute @workgroup_size(lanes)
fn main(@builtin(local_invocation_index) lane: u32,
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
    let row = group.x + group.y * grid.x;
    if row >= arrayLength(&out) / cols { return; }
    let base = row * cols;
    var acc = 0.0;
    for (var j = lane; j < cols; j += lanes) {
        let i = base + j;
        acc += map_value(i);
    }
    let total = row_sum(lane, acc);
    let stats = finalize(lane, row, base, total);
    for (var j = lane; j < cols; j += lanes) {
        let i = base + j;
        out[i] = transform(i, j, stats);
    }
}
