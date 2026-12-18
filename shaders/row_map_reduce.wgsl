override lanes: u32;
override width: u32;
var<private> row_slot: u32;
var<push_constant> cols: u32;
var<workgroup> scratch: array<f32, 256>;

fn row_sum(lane: u32, value: f32) -> f32 {
    scratch[row_slot + lane] = value;
    for (var stride = lanes / 2u; stride != 0u; stride /= 2u) {
        workgroupBarrier();
        if lane < stride { scratch[row_slot + lane] += scratch[row_slot + lane + stride]; }
    }
    workgroupBarrier();
    let result = scratch[row_slot];
    // All readers must finish before a second reduction reuses scratch.
    workgroupBarrier();
    return result;
}

@compute @workgroup_size(width)
fn main(@builtin(local_invocation_index) tid: u32,
        @builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>) {
    let lane = tid % lanes;
    row_slot = tid - lane;
    let row = (group.x + group.y * grid.x) * (width / lanes) + tid / lanes;
    let rows = arrayLength(&out) / cols;
    // Spare rows participate in all barriers, but never write results.
    let base = min(row, rows - 1u) * cols;
    var acc = 0.0;
    for (var j = lane; j < cols; j += lanes) {
        let i = base + j;
        acc += map_value(i);
    }
    let total = row_sum(lane, acc);
    let stats = finalize(lane, row, base, total);
    if row >= rows { return; }
    for (var j = lane; j < cols; j += lanes) {
        let i = base + j;
        out[i] = transform(i, j, stats);
    }
}
