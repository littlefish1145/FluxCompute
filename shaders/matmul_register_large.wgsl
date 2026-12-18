struct Dimensions { m: u32, k: u32, n: u32 }
var<push_constant> dims: Dimensions;
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;


const block = 128u;
const depth = 16u;
const columns = block / 4u;
const left_pitch = 130u;
var<workgroup> left_tile: array<f32, 2080>;
var<workgroup> right_tile: array<vec4<f32>, 512>;

fn load_tile(slot: u32, row_base: u32, col_base: u32, base: u32) {
    let a_stride = dims.k / 4u;
    let b_stride = dims.n / 4u;
    let a_row = row_base + slot / 4u;
    let a_col = base / 4u + slot % 4u;
    let b_row = base + slot / columns;
    let b_col = col_base + slot % columns;
    var av = vec4<f32>(0.0);
    var bv = vec4<f32>(0.0);
    if (dims.m % block == 0u || a_row < dims.m) && (dims.k % depth == 0u || a_col < a_stride) {
        av = a[a_row * a_stride + a_col];
    }
    if (dims.k % depth == 0u || b_row < dims.k) && (dims.n % block == 0u || b_col < b_stride) {
        bv = b[b_row * b_stride + b_col];
    }
    let a_slot = slot % 4u * 4u * left_pitch + slot / 4u;
    left_tile[a_slot] = av.x;
    left_tile[a_slot + left_pitch] = av.y;
    left_tile[a_slot + left_pitch * 2u] = av.z;
    left_tile[a_slot + left_pitch * 3u] = av.w;
    right_tile[slot] = bv;
}

fn store_values(row: u32, col: u32, lower: vec4<f32>, upper: vec4<f32>) {
    if dims.m % block == 0u || row < dims.m {
        let stride = dims.n / 4u;
        if dims.n % block == 0u || col < stride {
            output[row * stride + col] = lower;
        }
        if dims.n % block == 0u || col + 16u < stride {
            output[row * stride + col + 16u] = upper;
        }
    }
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row_base = group.y * block;
    let col_base = group.x * columns;
    let row = row_base + local.y;
    let col = col_base + local.x;
    var low0 = vec4<f32>(0.0);
    var high0 = vec4<f32>(0.0);
    var low1 = vec4<f32>(0.0);
    var high1 = vec4<f32>(0.0);
    var low2 = vec4<f32>(0.0);
    var high2 = vec4<f32>(0.0);
    var low3 = vec4<f32>(0.0);
    var high3 = vec4<f32>(0.0);
    var low4 = vec4<f32>(0.0);
    var high4 = vec4<f32>(0.0);
    var low5 = vec4<f32>(0.0);
    var high5 = vec4<f32>(0.0);
    var low6 = vec4<f32>(0.0);
    var high6 = vec4<f32>(0.0);
    var low7 = vec4<f32>(0.0);
    var high7 = vec4<f32>(0.0);

    for (var base = 0u; base < dims.k; base += depth) {
        load_tile(lane, row_base, col_base, base);
        load_tile(lane + 256u, row_base, col_base, base);
        workgroupBarrier();

        for (var j = 0u; j < depth; j += 1u) {
            let a_index = j * left_pitch + local.y;
            let b_index = j * columns + local.x;
            let b_low = right_tile[b_index];
            let b_high = right_tile[b_index + 16u];
            let lhs0 = vec4<f32>(left_tile[a_index + 0u]);
            low0 = fma(lhs0, b_low, low0);
            high0 = fma(lhs0, b_high, high0);
            let lhs1 = vec4<f32>(left_tile[a_index + 16u]);
            low1 = fma(lhs1, b_low, low1);
            high1 = fma(lhs1, b_high, high1);
            let lhs2 = vec4<f32>(left_tile[a_index + 32u]);
            low2 = fma(lhs2, b_low, low2);
            high2 = fma(lhs2, b_high, high2);
            let lhs3 = vec4<f32>(left_tile[a_index + 48u]);
            low3 = fma(lhs3, b_low, low3);
            high3 = fma(lhs3, b_high, high3);
            let lhs4 = vec4<f32>(left_tile[a_index + 64u]);
            low4 = fma(lhs4, b_low, low4);
            high4 = fma(lhs4, b_high, high4);
            let lhs5 = vec4<f32>(left_tile[a_index + 80u]);
            low5 = fma(lhs5, b_low, low5);
            high5 = fma(lhs5, b_high, high5);
            let lhs6 = vec4<f32>(left_tile[a_index + 96u]);
            low6 = fma(lhs6, b_low, low6);
            high6 = fma(lhs6, b_high, high6);
            let lhs7 = vec4<f32>(left_tile[a_index + 112u]);
            low7 = fma(lhs7, b_low, low7);
            high7 = fma(lhs7, b_high, high7);
        }
        workgroupBarrier();
    }

    store_values(row + 0u, col, low0, high0);
    store_values(row + 16u, col, low1, high1);
    store_values(row + 32u, col, low2, high2);
    store_values(row + 48u, col, low3, high3);
    store_values(row + 64u, col, low4, high4);
    store_values(row + 80u, col, low5, high5);
    store_values(row + 96u, col, low6, high6);
    store_values(row + 112u, col, low7, high7);
}
