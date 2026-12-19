// Reduce pairs of weighted negative log likelihood and selected weight.
override width:u32;
var<push_constant> p:array<u32,6>; // rows, classes, ignore low/high, reduction, weighted
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> labels:array<vec2<u32>>;
@group(0) @binding(2) var<storage,read> weights:array<f32>;
@group(0) @binding(3) var<storage,read_write> loss:array<f32>;
@group(0) @binding(4) var<storage,read_write> total:array<f32>;
@group(0) @binding(5) var<storage,read_write> invalid:atomic<u32>;
var<workgroup> scratch:array<vec2<f32>,256>;

@compute @workgroup_size(width)
fn main(@builtin(local_invocation_index) lane:u32) {
    var pair=vec2<f32>(0.0);
    for(var i=lane;i<p[0];i+=width) {
        let label=labels[i];
        var item=vec2<f32>(0.0);
        if any(label!=vec2<u32>(p[2],p[3])) {
            if label.y!=0u || label.x>=p[1] {
                atomicStore(&invalid,1u);
            } else {
                var w=1.0;
                if p[5]!=0u { w=weights[label.x]; }
                item=vec2<f32>(-x[i*p[1]+label.x]*w,w);
            }
        }
        if p[4]==0u {loss[i]=item.x;}
        pair+=item;
    }
    if p[4]==0u {
        if lane==0u {total[0]=0.0;}
        return;
    }
    scratch[lane]=pair;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {scratch[lane]+=scratch[lane+step];}
    }
    workgroupBarrier();
    if lane==0u {
        let result=scratch[0];
        total[0]=result.y;
        loss[0]=select(result.x,result.x/result.y,p[4]==1u);
    }
}
