struct Dimensions { m: u32, k: u32, n: u32, alpha: f32, beta: f32, bias_base: u32, bias_row: u32, bias_col: u32 }
var<push_constant> dims: Dimensions;
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<vec4<f32>>;

override rhs_transposed: u32 = 0u;

const block = 64u;
const depth = 16u;
const columns = block / 4u;
var<workgroup> left_tile: array<f32, 1024>;
var<workgroup> right_tile: array<f32, 1024>;


override epilogue: u32 = 0u;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
fn finish(x: f32, r: u32, c: u32) -> f32 {
    if epilogue == 0u { return x; }
    let scaled = dims.alpha * x;
    if dims.beta == 0.0 { return scaled; }
    return scaled + dims.beta * bias[dims.bias_base + r*dims.bias_row + c*dims.bias_col];
}

fn finish4(x: vec4<f32>, r: u32, c: u32) -> vec4<f32> {
    if epilogue == 0u { return x; }
    return vec4<f32>(finish(x.x,r,c), finish(x.y,r,c+1u),
                      finish(x.z,r,c+2u), finish(x.w,r,c+3u));
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let a_stride = dims.k / 4u;
    let b_stride = dims.n / 4u;
    let row_base = group.y * block;
    let a_start = group.z * dims.m * a_stride;
    let b_start = group.z * dims.k * b_stride;
    let out_start = group.z * dims.m * b_stride;
    let col = group.x * columns + local.x;
    let row = row_base + local.y;
    let a_row = row_base + lane / 4u;
    let a_col = lane % 4u;
    let b_row = local.y;
    var accum0 = vec4<f32>(0.0);
    var accum1 = vec4<f32>(0.0);
    var accum2 = vec4<f32>(0.0);
    var accum3 = vec4<f32>(0.0);

    for (var base = 0u; base < dims.k; base += depth) {
        var av = vec4<f32>(0.0);
        var bv = vec4<f32>(0.0);
        if a_row < dims.m && base / 4u + a_col < a_stride {
            av = a[a_start + a_row * a_stride + base / 4u + a_col];
        }
        if rhs_transposed != 0u {
            let r = group.x * block + lane / 4u;
            if r < dims.n && base / 4u + a_col < a_stride {
                bv = b[b_start + r * a_stride + base / 4u + a_col];
            }
        } else if base + b_row < dims.k && col < b_stride {
            bv = b[b_start + (base + b_row) * b_stride + col];
        }
        let a_slot = a_col * 4u * block + lane / 4u;
        left_tile[a_slot] = av.x;
        left_tile[a_slot + block] = av.y;
        left_tile[a_slot + block * 2u] = av.z;
        left_tile[a_slot + block * 3u] = av.w;
        let start = select(lane * 4u, a_slot, rhs_transposed != 0u);
        let step = select(1u, block, rhs_transposed != 0u);
        right_tile[start] = bv.x;
        right_tile[start + step] = bv.y;
        right_tile[start + step*2u] = bv.z;
        right_tile[start + step*3u] = bv.w;
        workgroupBarrier();

        for (var j = 0u; j < depth; j += 1u) {
            let a_index = j * block + local.y;
            let t = j * block + local.x * 4u;
            let rhs = vec4<f32>(right_tile[t], right_tile[t+1u], right_tile[t+2u], right_tile[t+3u]);
            accum0 = fma(vec4<f32>(left_tile[a_index]), rhs, accum0);
            accum1 = fma(vec4<f32>(left_tile[a_index + 16u]), rhs, accum1);
            accum2 = fma(vec4<f32>(left_tile[a_index + 32u]), rhs, accum2);
            accum3 = fma(vec4<f32>(left_tile[a_index + 48u]), rhs, accum3);
        }
        workgroupBarrier();
    }

    if col < b_stride {
        if row < dims.m { output[out_start + row * b_stride + col] = finish4(accum0, row + 0u, col * 4u); }
        if row + 16u < dims.m { output[out_start + (row + 16u) * b_stride + col] = finish4(accum1, row + 16u, col * 4u); }
        if row + 32u < dims.m { output[out_start + (row + 32u) * b_stride + col] = finish4(accum2, row + 32u, col * 4u); }
        if row + 48u < dims.m { output[out_start + (row + 48u) * b_stride + col] = finish4(accum3, row + 48u, col * 4u); }
    }
}
