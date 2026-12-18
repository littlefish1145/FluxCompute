struct Dimensions { m: u32, k: u32, n: u32 }
var<push_constant> dims: Dimensions;
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;


const block = 64u;
const depth = 32u;
const columns = block / 4u;
// The extra two scalars separate the four K-lanes into different shared banks.
const left_pitch = 66u;
var<workgroup> left_tile: array<f32, 2112>;
var<workgroup> right_tile: array<vec4<f32>, 512>;

fn load_tile(slot: u32, row_base: u32, column_base: u32, base: u32) {
    let a_stride = dims.k / 4u;
    let b_stride = dims.n / 4u;
    let a_row = row_base + slot / 8u;
    let a_column = base / 4u + slot % 8u;
    let b_row = base + slot / columns;
    let b_column = column_base + slot % columns;
    var av = vec4<f32>(0.0);
    var bv = vec4<f32>(0.0);
    if (dims.m % block == 0u || a_row < dims.m) && (dims.k % depth == 0u || a_column < a_stride) {
        av = a[a_row * a_stride + a_column];
    }
    if (dims.k % depth == 0u || b_row < dims.k) && (dims.n % block == 0u || b_column < b_stride) {
        bv = b[b_row * b_stride + b_column];
    }
    let a_slot = slot % 8u * 4u * left_pitch + slot / 8u;
    left_tile[a_slot] = av.x;
    left_tile[a_slot + left_pitch] = av.y;
    left_tile[a_slot + left_pitch * 2u] = av.z;
    left_tile[a_slot + left_pitch * 3u] = av.w;
    right_tile[slot] = bv;
}

fn store_row(row: u32, col: u32, value: vec4<f32>) {
    if dims.m % block == 0u || row < dims.m {
        output[row * (dims.n / 4u) + col] = value;
    }
}

@compute @workgroup_size(16, 8)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row_base = group.y * block;
    let column_base = group.x * columns;
    let row = row_base + local.y;
    let col = column_base + local.x;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    var a4 = vec4<f32>(0.0);
    var a5 = vec4<f32>(0.0);
    var a6 = vec4<f32>(0.0);
    var a7 = vec4<f32>(0.0);

    for (var base = 0u; base < dims.k; base += depth) {
        load_tile(lane, row_base, column_base, base);
        load_tile(lane + 128u, row_base, column_base, base);
        load_tile(lane + 256u, row_base, column_base, base);
        load_tile(lane + 384u, row_base, column_base, base);
        workgroupBarrier();

        for (var j = 0u; j < depth; j += 1u) {
            let at = j * left_pitch + local.y;
            let rhs = right_tile[j * columns + local.x];
            a0 = fma(vec4<f32>(left_tile[at]), rhs, a0);
            a1 = fma(vec4<f32>(left_tile[at + 8u]), rhs, a1);
            a2 = fma(vec4<f32>(left_tile[at + 16u]), rhs, a2);
            a3 = fma(vec4<f32>(left_tile[at + 24u]), rhs, a3);
            a4 = fma(vec4<f32>(left_tile[at + 32u]), rhs, a4);
            a5 = fma(vec4<f32>(left_tile[at + 40u]), rhs, a5);
            a6 = fma(vec4<f32>(left_tile[at + 48u]), rhs, a6);
            a7 = fma(vec4<f32>(left_tile[at + 56u]), rhs, a7);
        }
        workgroupBarrier();
    }

    if dims.n % block == 0u || col < dims.n / 4u {
        store_row(row, col, a0);
        store_row(row + 8u, col, a1);
        store_row(row + 16u, col, a2);
        store_row(row + 24u, col, a3);
        store_row(row + 32u, col, a4);
        store_row(row + 40u, col, a5);
        store_row(row + 48u, col, a6);
        store_row(row + 56u, col, a7);
    }
}
