// A workgroup reads the preceding tile as a halo. This computes the first
// log2(width) Hillis-Steele stages without changing their addition order.
@group(0) @binding(0) var<storage,read> input: array<f32>;
@group(0) @binding(1) var<storage,read_write> output: array<f32>;
override width: u32;
var<workgroup> values: array<f32,512>;

@compute @workgroup_size(width)
fn main(@builtin(workgroup_id) group: vec3<u32>,
        @builtin(num_workgroups) grid: vec3<u32>,
        @builtin(local_invocation_index) lane:u32) {
    let block = group.x + group.y * grid.x;
    let base = block * width;
    if base >= arrayLength(&input) { return; }
    let i = base + lane;
    if block != 0u { values[lane] = input[i - width]; }
    if i < arrayLength(&input) { values[width + lane] = input[i]; }
    workgroupBarrier();
    for (var step=1u; step<width; step*=2u) {
        var left = values[lane];
        var right = values[width + lane];
        if lane >= step { left += values[lane-step]; }
        if i >= step { right += values[width+lane-step]; }
        workgroupBarrier();
        values[lane] = left;
        values[width+lane] = right;
        workgroupBarrier();
    }
    if i < arrayLength(&output) { output[i] = values[width + lane]; }
}
