var<push_constant> p:array<u32,6>;
@group(0) @binding(0) var<storage,read> grad:array<f32>;
@group(0) @binding(1) var<storage,read> labels:array<vec2<u32>>;
@group(0) @binding(2) var<storage,read> weights:array<f32>;
@group(0) @binding(3) var<storage,read_write> dst:array<f32>;
@group(0) @binding(4) var<storage,read> total:array<f32>;
fn compute_at(i:u32) {
    if i>=p[0] {return;}
    let label=labels[i];
    if all(label==vec2<u32>(p[2],p[3])) || label.y!=0u || label.x>=p[1] {return;}
    var g=-grad[select(0u,i,p[4]==0u)];
    if p[4]==1u {g/=total[0];}
    if p[5]!=0u {g*=weights[label.x];}
    dst[i*p[1]+label.x]=g;
}
