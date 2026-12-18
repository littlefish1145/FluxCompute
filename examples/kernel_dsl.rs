use fluxcompute::prelude::*;

#[gpu_kernel]
fn square(x: f32) -> f32 {
    x * x
}

#[gpu_kernel]
fn activation(x: f32, bias: f32) -> f32 {
    let v = x + bias;
    if v > 0.0 { v } else { v * 0.01 }
}

#[gpu_kernel(workgroup = 256)]
fn vector_add(#[read] a: &[f32], #[read] b: &[f32], #[write] c: &mut [f32]) {
    let i = global_id().x;
    if i < c.len() {
        c[i] = a[i] + b[i];
    }
}

fn main() -> Result<()> {
    let gpu = Gpu::auto()?;
    let x = gpu.arange(0..4)?;
    let y = square.run(&x)?;
    println!("square {:?}", y.to_vec()?);
    println!("activation {:?}", activation.run(&x, 0.5)?.to_vec()?);

    let mut c = gpu.zeros::<f32>(x.len())?;
    vector_add.launch(&gpu, x.len(), (&x, &y, &mut c))?;
    println!("parallel add {:?}", c.to_vec()?);

    let sum = x.map(kernel!(|n| n * n + 1)).sum().eval()?;
    println!("map and sum {:?}", sum.to_vec()?);
    Ok(())
}
