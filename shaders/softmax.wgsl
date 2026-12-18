@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

override width: u32;
var<workgroup> scratch: array<f32, 256>;

@compute @workgroup_size(width)
fn main(@builtin(local_invocation_index) lane: u32) {
    let len = arrayLength(&input);
    var peak = input[0];
    for (var i = lane; i < len; i += width) {
        peak = max(peak, input[i]);
    }
    scratch[lane] = peak;
    workgroupBarrier();
    for (var span = width / 2u; span > 0u; span /= 2u) {
        if lane < span {
            scratch[lane] = max(scratch[lane], scratch[lane + span]);
        }
        workgroupBarrier();
    }
    peak = scratch[0];
    workgroupBarrier();
    var total = 0.0;
    for (var i = lane; i < len; i += width) {
        total += exp(input[i] - peak);
    }
    scratch[lane] = total;
    workgroupBarrier();
    for (var span = width / 2u; span > 0u; span /= 2u) {
        if lane < span {
            scratch[lane] += scratch[lane + span];
        }
        workgroupBarrier();
    }
    total = scratch[0];
    for (var i = lane; i < len; i += width) {
        output[i] = exp(input[i] - peak) / total;
    }
}
