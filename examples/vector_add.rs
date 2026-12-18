use fluxcompute::prelude::*;

fn main() -> Result<()> {
    let gpu = Gpu::auto()?;
    let a = gpu.array([1.0, 2.0, 3.0])?;
    let b = gpu.array([4.0, 5.0, 6.0])?;
    let c = (&a + &b).eval()?;
    println!("{:?}", c.to_vec()?);
    Ok(())
}
