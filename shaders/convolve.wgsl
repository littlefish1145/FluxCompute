@group(0) @binding(0) var<storage, read> image: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read> shape: vec4<u32>;

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    let center = vec2<i32>(i32(i % shape.x), i32(i / shape.x));
    let half_filter = vec2<i32>(shape.zw / 2u);
    var sum = 0.0;
    for (var fy = 0u; fy < shape.w; fy++) {
        let y = center.y + i32(fy) - half_filter.y;
        if y < 0 || y >= i32(shape.y) { continue; }
        for (var fx = 0u; fx < shape.z; fx++) {
            let x = center.x + i32(fx) - half_filter.x;
            if x < 0 || x >= i32(shape.x) { continue; }
            let weight = (shape.w - 1u - fy) * shape.z + shape.z - 1u - fx;
            sum += image[u32(y) * shape.x + u32(x)] * weights[weight];
        }
    }
    output[i] = sum;
}
