// A workgroup reads the preceding tile as a halo. This computes the first
// log2(width) Hillis-Steele stages without changing their addition order.
@group(0) @binding(0) var<storage,read> input: array<f32>;
@group(0) @binding(1) var<storage,read_write> output: array<f32>;
var<push_constant> shape: vec2<u32>;

// Consecutive lanes scan consecutive elements of one logical axis.
fn address(i:u32)->u32 {
    if shape.y == 1u { return i; }
    let row = i / shape.x;
    return (row / shape.y * shape.x + i % shape.x) * shape.y + row % shape.y;
}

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
    if block != 0u { values[lane] = input[address(i - width)]; }
    if i < arrayLength(&input) { values[width + lane] = input[address(i)]; }
    var pos = i;
    var prev = lane;
    if shape.x < arrayLength(&input) {
        pos = i % shape.x;
        if block != 0u { prev = (i-width) % shape.x; }
    }
    workgroupBarrier();
    for (var step=1u; step<width; step*=2u) {
        var left = values[lane];
        var right = values[width + lane];
        if lane >= step && prev >= step { left += values[lane-step]; }
        if pos >= step { right += values[width+lane-step]; }
        workgroupBarrier();
        values[lane] = left;
        values[width+lane] = right;
        workgroupBarrier();
    }
    if i < arrayLength(&output) { output[address(i)] = values[width + lane]; }
}
