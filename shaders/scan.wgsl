@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
struct Scan { step:u32, cols:u32, inner:u32 }
var<push_constant> p:Scan;

fn pair(i: u32, pos:u32) -> f32 {
    var sum = input[i];
    if pos >= p.step { sum += input[i - p.step*p.inner]; }
    return sum;
}

fn compute_at(i: u32) {
    if i >= arrayLength(&output) { return; }
    var pos=i;
    if p.cols < arrayLength(&input) { pos=(i/p.inner)%p.cols; }
    var sum = pair(i,pos);
    if pos >= p.step*2u { sum += pair(i-p.step*2u*p.inner,pos-p.step*2u); }
    output[i] = sum;
}
