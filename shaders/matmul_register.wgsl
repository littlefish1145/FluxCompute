@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;

override m: u32;
override k: u32;
override n: u32;

const block = 64u;
const depth = 16u;
const columns = block / 4u;
var<workgroup> left_tile: array<f32, 1024>;
var<workgroup> right_tile: array<vec4<f32>, 256>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let a_stride = k / 4u;
    let b_stride = n / 4u;
    let row_base = group.y * block;
    let col = group.x * columns + local.x;
    let row = row_base + local.y;
    let a_row = row_base + lane / 4u;
    let a_col = lane % 4u;
    let b_row = local.y;
    var accum0 = vec4<f32>(0.0);
    var accum1 = vec4<f32>(0.0);
    var accum2 = vec4<f32>(0.0);
    var accum3 = vec4<f32>(0.0);

    for (var base = 0u; base < k; base += depth) {
        var av = vec4<f32>(0.0);
        var bv = vec4<f32>(0.0);
        if a_row < m && base / 4u + a_col < a_stride {
            av = a[a_row * a_stride + base / 4u + a_col];
        }
        if base + b_row < k && col < b_stride {
            bv = b[(base + b_row) * b_stride + col];
        }
        let a_slot = a_col * 4u * block + lane / 4u;
        left_tile[a_slot] = av.x;
        left_tile[a_slot + block] = av.y;
        left_tile[a_slot + block * 2u] = av.z;
        left_tile[a_slot + block * 3u] = av.w;
        right_tile[lane] = bv;
        workgroupBarrier();

        for (var j = 0u; j < depth; j += 1u) {
            let a_index = j * block + local.y;
            let rhs = right_tile[j * columns + local.x];
            accum0 = fma(vec4<f32>(left_tile[a_index]), rhs, accum0);
            accum1 = fma(vec4<f32>(left_tile[a_index + 16u]), rhs, accum1);
            accum2 = fma(vec4<f32>(left_tile[a_index + 32u]), rhs, accum2);
            accum3 = fma(vec4<f32>(left_tile[a_index + 48u]), rhs, accum3);
        }
        workgroupBarrier();
    }

    if col < b_stride {
        if row < m { output[row * b_stride + col] = accum0; }
        if row + 16u < m { output[(row + 16u) * b_stride + col] = accum1; }
        if row + 32u < m { output[(row + 32u) * b_stride + col] = accum2; }
        if row + 48u < m { output[(row + 48u) * b_stride + col] = accum3; }
    }
}
