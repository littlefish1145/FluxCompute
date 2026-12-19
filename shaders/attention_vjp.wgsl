// Recompute P from per-query max and denominator. Each workgroup owns
// either eight dQ rows or eight dK/dV rows. No global atomics.
override query_pass:u32;
var<push_constant> p:array<u32,4>; // M, N, causal, scale bits
@group(0) @binding(0) var<storage,read> q:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> k:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> v:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> y:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read> g:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read> stats:array<vec2<f32>>;
@group(0) @binding(6) var<storage,read_write> gradient:array<vec4<f32>>;
@group(0) @binding(7) var<storage,read_write> dv:array<vec4<f32>>;
var<workgroup> qs:array<vec4<f32>,136>;
var<workgroup> gs:array<vec4<f32>,136>;
var<workgroup> ks:array<vec4<f32>,136>;
var<workgroup> vs:array<vec4<f32>,136>;
var<workgroup> delta:array<f32,64>;
var<workgroup> coeff:array<vec2<f32>,64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) tid:u32, @builtin(workgroup_id) group:vec3<u32>,
        @builtin(num_workgroups) grid:vec3<u32>) {
    let dq=query_pass!=0u;
    let m=p[0];
    let n=p[1];
    let causal=p[2]!=0u;
    let scale=bitcast<f32>(p[3]);
    let rows=select(n,m,dq);
    let blocks=(rows+7u)/8u;
    let block=group.x+group.y*grid.x;
    let bh=block/blocks;
    if bh>=arrayLength(&stats)/m {return;}
    let first=(block%blocks)*8u;
    let r=tid/8u;
    let lane=tid%8u;
    let begin=select(0u,first,causal && !dq);
    let end=select(m,select(n,min(n,first+8u),causal),dq);
    var a=vec4<f32>(0.0);
    var b=a;
    var c=a;
    var e=a;
    for(var start=begin;start<end;start+=8u) {
        let qi=select(start,first,dq);
        let ki=select(first,start,dq);
        let qr=(bh*m+min(qi+r,m-1u))*16u+lane;
        let kr=(bh*n+min(ki+r,n-1u))*16u+lane;
        let offset=r*17u+lane;
        if !dq || start==begin {
            qs[offset]=q[qr];
            qs[offset+8u]=q[qr+8u];
            gs[offset]=g[qr];
            gs[offset+8u]=g[qr+8u];
            delta[tid]=dot(g[qr],y[qr])+dot(g[qr+8u],y[qr+8u]);
        }
        if dq || start==begin {
            ks[offset]=k[kr];
            ks[offset+8u]=k[kr+8u];
            vs[offset]=v[kr];
            vs[offset+8u]=v[kr+8u];
        }
        workgroupBarrier();
        let u=select(lane,r,dq);
        let t=select(r,lane,dq);
        var score=0.0;
        var dp=0.0;
        for(var j=0u;j<16u;j++) {
            score+=dot(qs[u*17u+j],ks[t*17u+j]);
            dp+=dot(gs[u*17u+j],vs[t*17u+j]);
        }
        var correction=0.0;
        for(var j=0u;j<8u;j++) {correction+=delta[u*8u+j];}
        var weight=0.0;
        if qi+u<m && ki+t<n && (!causal || ki+t<=qi+u) {
            let s=stats[bh*m+qi+u];
            weight=exp(score*scale-s.x)/s.y;
        }
        coeff[tid]=vec2<f32>(weight*(dp-correction)*scale,weight);
        workgroupBarrier();
        for(var j=0u;j<8u;j++) {
            let w=coeff[r*8u+j];
            let idx=j*17u+lane;
            if dq {
                a+=w.x*ks[idx];
                b+=w.x*ks[idx+8u];
            } else {
                a+=w.x*qs[idx];
                b+=w.x*qs[idx+8u];
                c+=w.y*gs[idx];
                e+=w.y*gs[idx+8u];
            }
        }
        workgroupBarrier();
    }
    if first+r<rows {
        let dst=(bh*rows+first+r)*16u+lane;
        gradient[dst]=a;
        gradient[dst+8u]=b;
        if !dq {
            dv[dst]=c;
            dv[dst+8u]=e;
        }
    }
}
