use bytemuck::Pod;

use crate::{Array, Dispatch, Error, Gpu, Result, limit};

pub trait Argument<T: Pod> {
    fn into_input(self) -> Input<T>;
}

impl<T: Pod> Argument<T> for T {
    fn into_input(self) -> Input<T> {
        Input::Scalar(self)
    }
}

impl<T: Pod> Argument<T> for &Array<T> {
    fn into_input(self) -> Input<T> {
        Input::Array(self.clone())
    }
}

impl<T: Pod> Argument<T> for Array<T> {
    fn into_input(self) -> Input<T> {
        Input::Array(self)
    }
}

pub enum Input<T: Pod> {
    Scalar(T),
    Array(Array<T>),
}

impl<T: Pod> Input<T> {
    pub fn buffer(&self, gpu: &Gpu) -> Result<Array<T>> {
        match self {
            Self::Scalar(value) => gpu.upload(std::slice::from_ref(value)),
            Self::Array(array) => Ok(array.clone()),
        }
    }
}

#[derive(Default)]
pub struct Invocation(Option<(Gpu, usize)>);

impl Invocation {
    pub fn register<T: Pod>(&mut self, input: &Input<T>) -> Result<()> {
        if let Input::Array(array) = input {
            if let Some((gpu, len)) = &self.0 {
                gpu.same(array.gpu(), "kernel argument")?;
                if *len != array.len() {
                    return Err(Error::Argument(
                        "kernel input arrays must have equal lengths".into(),
                    ));
                }
            } else {
                self.0 = Some((array.gpu().clone(), array.len()));
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<(Gpu, usize)> {
        self.0
            .ok_or_else(|| Error::Argument("run requires at least one GPU array".into()))
    }
}

pub fn check_device<T: Pod>(gpu: &Gpu, array: &Array<T>) -> Result<()> {
    gpu.same(array.gpu(), "kernel argument")
}

pub fn output<T: Pod>(gpu: &Gpu, len: usize) -> Result<Array<T>> {
    gpu.allocate(len)
}

pub fn bind<T: Pod>(command: Dispatch, id: u32, buffer: &Array<T>) -> Dispatch {
    command.bind_if_used(id, buffer)
}

pub fn dispatch(
    gpu: &Gpu,
    source: &str,
    width: u32,
    len: usize,
    barrier: bool,
) -> Result<Dispatch> {
    let max_width = gpu.max_linear_width();
    let width = if width == 0 {
        max_width.min(256)
    } else {
        width
    };
    limit("workgroup size", width.into(), max_width.into())?;
    let grid = gpu.grid(len.div_ceil(width as usize))?;
    let threads = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(width);
    limit("linear invocation count", threads, u64::from(u32::MAX) + 1)?;
    if barrier && threads != len as u64 {
        return Err(Error::Argument(
            "barrier kernels require a launch of complete workgroups".into(),
        ));
    }
    let kernel = gpu.kernel_with(source, "main", &[("workgroup_width", width.into())])?;
    Ok(gpu.dispatch(&kernel).workgroups(grid))
}
