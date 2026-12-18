//! Typed buffers and WGSL compute on Vulkan.

extern crate self as fluxcompute;

#[doc(hidden)]
#[path = "dsl.rs"]
pub mod __dsl;
mod array;
mod autotune;
mod buffer;
mod device;
mod dispatch;
mod fusion;
mod kernel;
mod memory;
mod ops;
mod profiler;
mod spirv_compat;
mod stream;
mod tensor;

pub use autotune::{TuneSample, Tuning};
pub use buffer::{Array, Buffer, Readback};
pub use device::{
    AdapterInfo, Backend, Capabilities, Gpu, GpuOptions, Limits, PowerPreference, Stats,
};
pub use dispatch::{Batch, Dispatch, Executable, Submission};
pub use fluxcompute_macros::{gpu_kernel, kernel};
pub use fusion::{Expr, MapKernel, ReduceExpr, Reduction, SumExpr};
pub use kernel::Kernel;
pub use memory::StorageStats;
pub use profiler::Profile;
pub use stream::{Stream, StreamArray};
pub use tensor::UpdateOp;
pub use tensor::{BinaryOp, DType, MemoryFormat, StorageHandle, TensorDesc, UnaryOp};

pub mod prelude {
    pub use crate::{
        Array, Batch, Buffer, Error, Expr, Gpu, GpuOptions, Kernel, Result, Submission, gpu_kernel,
        kernel,
    };
}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("Vulkan adapter unavailable: {0}")]
    Adapter(String),
    #[error("could not open Vulkan device: {0}")]
    Device(String),
    #[error("GPU validation failed: {0}")]
    Validation(String),
    #[error("GPU memory allocation failed: {0}")]
    DeviceMemory(String),
    #[error("Vulkan operation failed: {0:?}")]
    Vulkan(ash::vk::Result),
    #[error("completion channel closed")]
    Completion,
    #[error("{0} belongs to a different Gpu")]
    DeviceMismatch(&'static str),
    #[error("invalid argument: {0}")]
    Argument(String),
    #[error("{name} exceeds device limit ({requested} > {limit})")]
    Limit {
        name: &'static str,
        requested: u64,
        limit: u64,
    },
    #[error("could not access tuning database: {0}")]
    Io(#[from] std::io::Error),
}

impl From<ash::vk::Result> for Error {
    fn from(value: ash::vk::Result) -> Self {
        match value {
            ash::vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
            | ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY => Self::DeviceMemory(format!("{value:?}")),
            _ => Self::Vulkan(value),
        }
    }
}

pub(crate) fn limit(name: &'static str, requested: u64, limit: u64) -> Result<()> {
    if requested > limit {
        return Err(Error::Limit {
            name,
            requested,
            limit,
        });
    }
    Ok(())
}
