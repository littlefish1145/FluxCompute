var<push_constant> p:array<u32,9>;
@group(0) @binding(0) var<storage,read> ids:array<u32>;
@group(0) @binding(1) var<storage,read_write> links:array<u32>;
@group(0) @binding(2) var<storage,read_write> invalid:atomic<u32>;
fn compute_at(i:u32) {
    if i>=p[4] {return;}
    let start=i*p[7];
    var pos=start+min(p[7],p[2]-start);
    while pos>start {
        pos--;
        let j=pos*p[3];
        let row=ids[j];
        if row>=p[0] || (p[3]==2u && ids[j+1u]!=0u) {
            atomicStore(&invalid,1u);
        } else if row!=p[5] {
            let head=i*p[0]+row;
            links[p[0]*p[4]+pos]=links[head];
            links[head]=pos+1u;
        }
    }
}
