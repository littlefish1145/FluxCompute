// Join two packed tensors by inner byte runs. Each invocation writes one
// complete output word, including unaligned runs and the final partial word.
@group(0) @binding(0) var<storage,read> a:array<u32>;
@group(0) @binding(1) var<storage,read> b:array<u32>;
@group(0) @binding(2) var<storage,read_write> out:array<u32>;
var<push_constant> p:array<u32,3>;

fn compute_at(i:u32) {
    if i>=arrayLength(&out) {return;}
    let span=p[0]+p[1];
    var result=0u;
    for(var j=0u;j<4u;j++) {
        let byte=i*4u+j;
        if byte>=p[2] {break;}
        let row=byte/span;
        let col=byte%span;
        var offset=0u;
        var word=0u;
        if col<p[0] {
            offset=row*p[0]+col;
            word=a[offset/4u];
        } else {
            offset=row*p[1]+(col-p[0]);
            word=b[offset/4u];
        }
        result|=((word>>((offset%4u)*8u))&255u)<<(j*8u);
    }
    out[i]=result;
}
