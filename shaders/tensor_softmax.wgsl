@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

override safe_rows: u32 = 0u;
override lanes: u32;
var<push_constant> columns: u32;
var<workgroup> scratch: array<u32, 256>;

// Order FP32 bit patterns with ordinary unsigned max, and make every NaN
// dominate any finite or infinite value.
fn ordered_value(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    if (bits & 0x7fffffffu) > 0x7f800000u {
        return 0xffffffffu;
    }
    return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

@compute @workgroup_size(lanes)
fn main(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let row = group.x + group.y * grid.x;
    if row >= arrayLength(&input) / columns {
        return;
    }
    let base = row * columns;
    var peak = 0x007fffffu;
    for (var col = lane; col < columns; col += lanes) {
        peak = max(peak, ordered_value(input[base + col]));
    }
    scratch[lane] = peak;
    workgroupBarrier();
    for (var span = lanes / 2u; span > 0u; span /= 2u) {
        if lane < span {
            scratch[lane] = max(scratch[lane], scratch[lane + span]);
        }
        workgroupBarrier();
    }

    peak = scratch[0];
    workgroupBarrier();
    let bits = select(~peak, peak ^ 0x80000000u, (peak & 0x80000000u) != 0u);
    let valid = (bits & 0x7fffffffu) < 0x7f800000u;
    let shift = bitcast<f32>(bits);
    var total = 0.0;
    if valid {
        for (var col = lane; col < columns; col += lanes) {
            total += exp(input[base + col] - shift);
        }
    }
    scratch[lane] = bitcast<u32>(total);
    workgroupBarrier();
    for (var span = lanes / 2u; span > 0u; span /= 2u) {
        if lane < span {
            let pair = bitcast<f32>(scratch[lane]) + bitcast<f32>(scratch[lane + span]);
            scratch[lane] = bitcast<u32>(pair);
        }
        workgroupBarrier();
    }

    if valid {
        let inverse_total = 1.0 / bitcast<f32>(scratch[0]);
        for (var col = lane; col < columns; col += lanes) {
            output[base + col] = exp(input[base + col] - shift) * inverse_total;
        }
    } else {
        // Match PyTorch for rows containing NaN or +Inf and rows of all -Inf.
        for (var col = lane; col < columns; col += lanes) {
            output[base + col] = select(bitcast<f32>(0x7fc00000u), 0.0, safe_rows != 0u && bits == 0xff800000u);
        }
    }
}
