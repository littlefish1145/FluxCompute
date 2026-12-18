@group(0) @binding(0) var<storage, read_write> data: array<u32>;
var<push_constant> params: vec2<u32>;

fn compute_at(lane: u32) {
    if lane >= arrayLength(&data) / 2u { return; }
    let i = lane + (lane & ~(params.y - 1u));
    let peer = i + params.y;
    let a = data[i];
    let b = data[peer];
    let ascending = (i & params.x) == 0u;
    data[i] = select(max(a, b), min(a, b), ascending);
    data[peer] = select(min(a, b), max(a, b), ascending);
}
