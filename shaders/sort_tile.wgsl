@group(0) @binding(0) var<storage,read_write> data:array<u32>;
override width:u32;
var<push_constant> span:u32;
var<workgroup> keys:array<u32,512>;

@compute @workgroup_size(width)
fn main(@builtin(workgroup_id) group:vec3<u32>,
        @builtin(num_workgroups) grid:vec3<u32>,
        @builtin(local_invocation_index) lane:u32) {
    let start = (group.x + group.y * grid.x) * (2u * width);
    if start >= arrayLength(&data) { return; }
    keys[lane] = data[start+lane];
    keys[lane+width] = data[start+lane+width];
    workgroupBarrier();
    // span=0 builds the initial bitonic tiles. Later calls complete a global merge.
    let last = select(span, 2u*width, span==0u);
    for (var size=select(span, 2u, span==0u); size<=last; size*=2u) {
        for (var step=min(width,size/2u); step>0u; step/=2u) {
            let i = lane + (lane & ~(step-1u));
            let a = keys[i];
            let b = keys[i+step];
            let ascending = ((start+i)&size)==0u;
            keys[i] = select(max(a,b), min(a,b), ascending);
            keys[i+step] = select(min(a,b), max(a,b), ascending);
            workgroupBarrier();
        }
    }
    data[start+lane] = keys[lane];
    data[start+lane+width] = keys[lane+width];
}
