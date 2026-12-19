@group(0) @binding(0) var<storage,read> mask:array<u32>;
@group(0) @binding(1) var<storage,read> yes:array<u32>;
@group(0) @binding(2) var<storage,read> no:array<u32>;
@group(0) @binding(3) var<storage,read_write> out:array<u32>;
var<push_constant> p:vec2<u32>;
fn compute_at(i:u32) {
    if i>=arrayLength(&out) {return;}
    let take=((mask[i/4u]>>((i%4u)*8u))&255u)!=0u;
    out[i]=select(no[i],select(yes[i],p[1],p[0]!=0u),take);
}
