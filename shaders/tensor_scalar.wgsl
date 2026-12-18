@group(0) @binding(0) var<storage, read> source: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> destination: array<vec4<f32>>;

override workgroup_width: u32;
override scalar_bits: u32;
override operation: u32;

@compute @workgroup_size(workgroup_width)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.x + id.y * groups.x * workgroup_width;
    if i >= arrayLength(&destination) {
        return;
    }

    let lhs = source[i];
    let rhs = vec4<f32>(bitcast<f32>(scalar_bits));
    switch operation {
        case 0u: { destination[i] = lhs + rhs; }
        case 1u: { destination[i] = lhs - rhs; }
        case 2u: { destination[i] = lhs * rhs; }
        default: { destination[i] = lhs / rhs; }
    }
}
