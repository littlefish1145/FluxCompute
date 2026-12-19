// Philox4x32-10. Counter words encode the output group and the reserved call ID.
fn mul_hi(a:u32, b:u32) -> u32 {
    let al = a & 65535u;
    let bl = b & 65535u;
    let ah = a >> 16u;
    let bh = b >> 16u;
    let t = ah * bl + ((al * bl) >> 16u);
    return ah * bh + (t >> 16u) + (((t & 65535u) + al * bh) >> 16u);
}

fn random4(i:u32, seed:vec2<u32>, call_id:vec2<u32>) -> vec4<u32> {
    var c = vec4<u32>(i, 0u, call_id);
    var k = seed;
    for (var r=0u; r<10u; r++) {
        let a = 0xd2511f53u;
        let b = 0xcd9e8d57u;
        c = vec4<u32>(mul_hi(b,c.z) ^ c.y ^ k.x, b*c.z,
                      mul_hi(a,c.x) ^ c.w ^ k.y, a*c.x);
        k += vec2<u32>(0x9e3779b9u, 0xbb67ae85u);
    }
    return c;
}
