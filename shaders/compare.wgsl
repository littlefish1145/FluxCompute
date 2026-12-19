// One lane produces a full word of four byte-sized boolean results.
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read_write> result:array<u32>;
var<push_constant> p:array<u32,6>; // count, dtype, predicate, scalar flag, low, high

fn compare(i:u32)->bool {
    let scalar=p[3]!=0u;
    var l=0u;
    var r=p[4];
    var eq=false;
    var lt=false;
    var unordered=false;
    if p[1]==3u {
        let shift=(i%4u)*8u;
        l=(a[i/4u]>>shift)&255u;
        if !scalar {r=(b[i/4u]>>shift)&255u;}
        eq=l==r;
        lt=l<r;
    } else if p[1]==2u {
        l=a[i*2u];
        let lh=bitcast<i32>(a[i*2u+1u]);
        var rh=bitcast<i32>(p[5]);
        if !scalar {r=b[i*2u];rh=bitcast<i32>(b[i*2u+1u]);}
        eq=lh==rh && l==r;
        lt=lh<rh || (lh==rh && l<r);
    } else {
        l=a[i];
        if !scalar {r=b[i];}
        if p[1]==0u {
            let x=bitcast<f32>(l);
            let y=bitcast<f32>(r);
            unordered=(l&0x7fffffffu)>0x7f800000u || (r&0x7fffffffu)>0x7f800000u;
            eq=x==y && !unordered;
            lt=x<y && !unordered;
        } else {
            eq=l==r;
            lt=bitcast<i32>(l)<bitcast<i32>(r);
        }
    }
    switch p[2] {
        case 0u: {return eq;}
        case 1u: {return !eq;}
        case 2u: {return lt;}
        case 3u: {return lt || eq;}
        case 4u: {return !unordered && !lt && !eq;}
        case 5u: {return !unordered && !lt;}
        case 6u: {return (l&r)!=0u;}
        case 7u: {return (l|r)!=0u;}
        default: {return (l^r)!=0u;}
    }
}
fn compute_at(i:u32) {
    if i>=arrayLength(&result) {return;}
    var bits=0u;
    for(var j=0u;j<4u;j++) {
        if i*4u+j<p[0] && compare(i*4u+j) {bits|=1u<<(j*8u);}
    }
    result[i]=bits;
}
