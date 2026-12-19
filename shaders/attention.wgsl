var<push_constant> p: array<u32, 21>;
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<f32>;
// SAVE_BINDING
fn base(slot:u32, batch:u32, head:u32) -> u32 {
    return p[slot] + batch*p[slot+1u] + head*p[slot+2u];
}
