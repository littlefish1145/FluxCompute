// Each invocation owns one output word, including its padding lanes.
@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> metadata: array<u32>;
@group(0) @binding(2) var<storage, read_write> destination: array<u32>;

fn compute_at(word: u32) {
    if word >= arrayLength(&destination) {
        return;
    }
    let rank = metadata[1];
    let element_bytes = metadata[2];
    let total_bytes = metadata[3];
    var value = 0u;
    for (var lane = 0u; lane < 4u; lane += 1u) {
        let byte = word * 4u + lane;
        if byte >= total_bytes {
            break;
        }
        var index = byte / element_bytes;
        var source_byte = metadata[0] + byte % element_bytes;
        for (var dimension = rank; dimension > 0u; dimension -= 1u) {
            let axis = dimension - 1u;
            let size = metadata[4u + axis];
            source_byte += (index % size) * metadata[4u + rank + axis];
            index /= size;
        }
        let octet = (source[source_byte / 4u] >> ((source_byte % 4u) * 8u)) & 0xFFu;
        value |= octet << (lane * 8u);
    }
    destination[word] = value;
}
