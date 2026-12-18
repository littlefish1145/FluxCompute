@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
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
        if id.y < m && a_col < k { left_tile[slot] = a[id.y * k + a_col]; }
        if b_row < k && id.x < n { right_tile[slot] = b[b_row * n + id.x]; }
        workgroupBarrier();
        for (var j = 0u; j < tile; j++) {
            acc += left_tile[local.y * tile + j] * right_tile[j * tile + local.x];
        }
        workgroupBarrier();
    }
    if id.x < n && id.y < m {
        output[id.y * n + id.x] = acc;
    }
}
