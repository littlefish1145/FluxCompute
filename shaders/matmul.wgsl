@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
override strided: u32 = 0u;
override a_base: u32 = 0u;
override a_batch: u32 = 0u;
override a_row: u32 = 0u;
override a_col_stride: u32 = 0u;
override b_base: u32 = 0u;
override b_batch: u32 = 0u;
override b_row_stride: u32 = 0u;
override b_col: u32 = 0u;
override tile: u32;
override m: u32;
override k: u32;
override n: u32;
var<workgroup> left_tile: array<f32, 256>;
var<workgroup> right_tile: array<f32, 256>;

@compute @workgroup_size(tile, tile)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    let slot = local.y * tile + local.x;
    var acc = 0.0;
    for (var base = 0u; base < k; base += tile) {
        let a_col = base + local.x;
        let b_row = base + local.y;
        left_tile[slot] = 0.0;
        right_tile[slot] = 0.0;
        if id.y < m && a_col < k { left_tile[slot] = a[select(id.y * k + a_col, a_base + id.z*a_batch + id.y*a_row + a_col*a_col_stride, strided != 0u)]; }
        if b_row < k && id.x < n { right_tile[slot] = b[select(b_row * n + id.x, b_base + id.z*b_batch + b_row*b_row_stride + id.x*b_col, strided != 0u)]; }
        workgroupBarrier();
        for (var j = 0u; j < tile; j++) {
            acc += left_tile[local.y * tile + j] * right_tile[j * tile + local.x];
        }
        workgroupBarrier();
    }
    if id.x < n && id.y < m {
        output[(id.z*m + id.y) * n + id.x] = acc;
    }
}
