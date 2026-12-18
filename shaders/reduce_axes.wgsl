@group(0) @binding(0) var<storage,read> input: array<f32>;
@group(0) @binding(1) var<storage,read_write> output: array<f32>;
var<workgroup> scratch: array<f32,256>;

@compute @workgroup_size(width)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
    let count = layout_data[0];
    let block = group.x + group.y * grid.x;
    let tile = width / lanes;
    let row = block * tile + select(lane / lanes, lane % tile, interleave);
    let local = select(lane % lanes, lane / tile, interleave);
    var acc = 0.0;
    if row < arrayLength(&output) {
        for (var k = local; k < count; k += lanes) {
            acc += input[offset(row,k)];
        }
    }
    scratch[lane] = acc;
    for (var step = lanes / 2u; step > 0u; step /= 2u) {
        workgroupBarrier();
        if local < step { scratch[lane] += scratch[lane + step * select(1u, tile, interleave)]; }
    }
    if local == 0u && row < arrayLength(&output) {
        output[row] = select(scratch[lane], scratch[lane] / f32(count), average);
    }
}
