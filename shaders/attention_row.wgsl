override width:u32;
var<workgroup> partial:array<f32,128>;
var<workgroup> weights:array<f32,ROW_CAPACITY>;

fn scaled_dot(qb:u32,kb:u32,d:u32) -> f32 {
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
    return dot * bitcast<f32>(p[5]);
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
    // ROW_BODY
}
