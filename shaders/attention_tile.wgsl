// Eight queries reuse each tile of 16 keys and values. D=64.
var<workgroup> qs:array<vec4<f32>,128>;
var<workgroup> ks:array<vec4<f32>,272>;
var<workgroup> vs:array<vec4<f32>,256>;
var<workgroup> scores:array<f32,128>;

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) tid:u32, @builtin(workgroup_id) group:vec3<u32>,
        @builtin(num_workgroups) grid:vec3<u32>) {
    let block = group.x+group.y*grid.x;
    let m=p[1];
    let n=p[2];
    let blocks=(m+7u)/8u;
    let bh=block/blocks;
    if bh>=arrayLength(&output)/64u/m { return; }
    let h=bh%p[0];
    let b=bh/p[0];
    let first=(block%blocks)*8u;
    let r=tid/16u;
    let lane=tid%16u;
    let i=min(first+r,m-1u);
    let limit=select(n,min(n,i+1u),p[4]!=0u);
    let end=select(n,min(n,first+8u),p[4]!=0u);
    let qi=base(6u,b,h)+i*p[9]+lane*4u;
    qs[tid]=vec4<f32>(q[qi],q[qi+1u],q[qi+2u],q[qi+3u]);
    let kb=base(11u,b,h);
    let vb=base(16u,b,h);
    var peak=bitcast<f32>(0xff800000u);
    var denom=0.0;
    var acc=vec4<f32>(0.0);
    for (var start=0u;start<end;start+=16u) {
        for(var s=r;s<16u;s+=8u) {
            let t=min(start+s,n-1u);
            let ki=kb+t*p[14]+lane*4u;
            let vi=vb+t*p[19]+lane*4u;
            ks[s*17u+lane]=vec4<f32>(k[ki],k[ki+1u],k[ki+2u],k[ki+3u]);
            vs[s*16u+lane]=vec4<f32>(v[vi],v[vi+1u],v[vi+2u],v[vi+3u]);
        }
        workgroupBarrier();
        var product=0.0;
        for(var j=0u;j<16u;j++) {
            product+=dot(qs[r*16u+j],ks[lane*17u+j]);
        }
        let score=select(bitcast<f32>(0xff800000u),product*bitcast<f32>(p[5]),start+lane<limit);
        // SAVE_SCORE
        scores[tid]=score;
        workgroupBarrier();
        var next=peak;
        for(var j=0u;j<16u;j++) { next=max(next,scores[r*16u+j]); }
        workgroupBarrier();
        scores[tid]=exp(score-next);
        workgroupBarrier();
        let adjust=exp(peak-next);
        acc*=adjust;
        denom*=adjust;
        for(var j=0u;j<16u;j++) {
            let w=scores[r*16u+j];
            denom+=w;
            acc+=w*vs[j*16u+lane];
        }
        peak=next;
        workgroupBarrier();
    }
    if first+r<m {
        // NORMALIZE
        let dst=(bh*m+i)*64u+lane*4u;
        let y=acc/denom;
        for(var j=0u;j<4u;j++) {output[dst+j]=y[j];}
    }
}
