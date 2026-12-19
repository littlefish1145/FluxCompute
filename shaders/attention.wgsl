// One workgroup per query. The score row stays in workgroup memory.
override width: u32;
var<push_constant> p: array<u32, 21>;
@group(0) @binding(0) var<storage,read> q:array<f32>;
@group(0) @binding(1) var<storage,read> k:array<f32>;
@group(0) @binding(2) var<storage,read> v:array<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<f32>;
// SAVE_BINDING
var<workgroup> partial:array<f32,128>;
var<workgroup> weights:array<f32,128>;

fn base(slot:u32, batch:u32, head:u32) -> u32 {
    return p[slot] + batch*p[slot+1u] + head*p[slot+2u];
}

@compute @workgroup_size(width)
fn main(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>,
        @builtin(num_workgroups) grid:vec3<u32>) {
    let row = group.x + group.y*grid.x;
    let heads = p[0];
    let m = p[1];
    let n = p[2];
    let d = p[3];
    if row >= arrayLength(&output)/d { return; }
    let i = row%m;
    let h = (row/m)%heads;
    let b = row/m/heads;
    let limit = select(n, min(n, i+1u), p[4]!=0u);
    let qb = base(6u,b,h)+i*p[9];
    let kb = base(11u,b,h)+lane*p[14];
    let vb = base(16u,b,h);
    var score = bitcast<f32>(0xff800000u);
    if lane < limit {
        var dot = 0.0;
        var j=0u;
        for(;j+3u<d;j+=4u) {
            let qa = qb+j*p[10];
            let ka = kb+j*p[15];
            dot += q[qa] * k[ka];
            dot += q[qa+p[10]] * k[ka+p[15]];
            dot += q[qa+2u*p[10]] * k[ka+2u*p[15]];
            dot += q[qa+3u*p[10]] * k[ka+3u*p[15]];
        }
        for(;j<d;j++) {
            dot += q[qb+j*p[10]] * k[kb+j*p[15]];
        }
        score = dot * bitcast<f32>(p[5]);
    }
    partial[lane] = score;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {partial[lane]=max(partial[lane],partial[lane+step]);}
    }
    workgroupBarrier();
    let e = exp(score-partial[0]);
    workgroupBarrier();
    partial[lane]=e;
    for(var step=width/2u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {partial[lane]+=partial[lane+step];}
    }
    workgroupBarrier();
    weights[lane]=e/partial[0];
    workgroupBarrier();
    // SAVE_PROB
    if lane<d {
        var acc=0.0;
        for(var j=0u;j<limit;j++) {
            acc += weights[j]*v[vb+j*p[19]+lane*p[20]];
        }
        output[row*d+lane]=acc;
    }
}
