struct Dimensions { m: u32, k: u32, n: u32, a_base: u32, a_batch: u32, a_row: u32, a_col_stride: u32, b_base: u32, b_batch: u32, b_row_stride: u32, b_col: u32, alpha: f32, beta: f32, bias_base: u32, bias_row: u32, bias_col: u32 }
var<push_constant> dims: Dimensions;
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
override strided: u32 = 0u;
override tile: u32;
var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<f32, 256>;


override epilogue: u32 = 0u;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
fn finish(x: f32, r: u32, c: u32) -> f32 {
    if epilogue == 0u { return x; }
    let scaled = dims.alpha * x;
    if dims.beta == 0.0 { return scaled; }
    return scaled + dims.beta * bias[dims.bias_base + r*dims.bias_row + c*dims.bias_col];
}

@compute @workgroup_size(tile, tile)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let slot = local.y * tile + local.x;
    var acc = 0.0;
    for (var base = 0u; base < dims.k; base += tile) {
        let a_col = base + local.x;
        let b_row = base + local.y;
        left_tile[slot] = 0.0;
        right_tile[slot] = 0.0;
        if id.y < dims.m && a_col < dims.k { left_tile[slot] = a[select(id.y * dims.k + a_col, dims.a_base + id.z*dims.a_batch + id.y*dims.a_row + a_col*dims.a_col_stride, strided != 0u)]; }
        if b_row < dims.k && id.x < dims.n { right_tile[slot] = b[select(b_row * dims.n + id.x, dims.b_base + id.z*dims.b_batch + b_row*dims.b_row_stride + id.x*dims.b_col, strided != 0u)]; }
        workgroupBarrier();
        for (var j = 0u; j < tile; j++) {
            acc += left_tile[local.y * tile + j] * right_tile[j * tile + local.x];
        }
        workgroupBarrier();
    }
    if id.x < dims.n && id.y < dims.m {
        output[(id.z*dims.m + id.y) * dims.n + id.x] = finish(acc, id.y, id.x);
    }
}
