var<push_constant> p:vec4<u32>;
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> ids:array<u32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<storage,read_write> invalid:atomic<u32>;
fn compute_at(i:u32) {
    if i>=arrayLength(&y) {return;}
    let j=(i/p.x%p.z)*p.w;
    let row=ids[j];
    if row>=p.y || (p.w==2u && ids[j+1u]!=0u) {
        y[i]=0.0;
        atomicStore(&invalid,1u);
        return;
    }
    y[i]=x[((i/p.x/p.z)*p.y+row)*p.x+i%p.x];
}
