var<push_constant> p:array<u32,9>;
@group(0) @binding(0) var<storage,read> grad:array<f32>;
@group(0) @binding(1) var<storage,read> links:array<u32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<storage,read> ids:array<u32>;
fn compute_at(i:u32) {
    var row=i/p[1];
    if p[8]!=0u {
        if row>=p[2] {return;}
        let pos=row;
        let j=pos*p[3];
        row=ids[j];
        if row>=p[0] || row==p[5] || (p[3]==2u && ids[j+1u]!=0u) {return;}
        // Only the earliest occurrence owns the destination row.
        for(var c=0u;c<=pos/p[7];c++) {
            let first=links[c*p[0]+row];
            if first!=0u && first<pos+1u {return;}
        }
    } else if row>=p[0] {return;}
    var total=0.0;
    var freq=0u;
    for(var chunk=0u;chunk<p[4];chunk++) {
        var node=links[chunk*p[0]+row];
        while node!=0u {
            let pos=node-1u;
            total+=grad[pos*p[1]+i%p[1]];
            freq++;
            node=links[p[0]*p[4]+pos];
        }
    }
    if p[6]!=0u && freq!=0u {total/=f32(freq);}
    y[row*p[1]+i%p[1]]=total;
}
