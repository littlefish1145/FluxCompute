@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@group(0) @binding(1) var<storage, read> params: vec2<u32>;

fn compute_at(i: u32) {
    if i >= arrayLength(&data) { return; }
    let peer = i ^ params.y;
    if i < peer {
        let a = data[i];
        let b = data[peer];
        let ascending = (i & params.x) == 0u;
        data[i] = select(max(a, b), min(a, b), ascending);
        data[peer] = select(min(a, b), max(a, b), ascending);
    }
}
