use fluxcompute::prelude::*;

fn main() -> Result<()> {
    pollster::block_on(async {
        let gpu = Gpu::auto()?;
        let input = gpu.upload(&[1.0f32, 2.0, 3.0])?;
        let output = gpu.alloc::<f32>(input.len())?;
        let kernel = gpu.kernel(include_str!("../shaders/square.wgsl"))?;
        gpu.dispatch(&kernel)
            .bind(0, &input)
            .bind(1, &output)
            .workgroups([1, 1, 1])
            .submit()?
            .await?;
        println!("{:?}", output.read_async()?.await?);
        Ok(())
    })
}
