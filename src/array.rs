use std::ops::Range;

use bytemuck::Pod;
use num_traits::One;
use rand::{
    Rng,
    distr::{Distribution, StandardUniform},
};

use crate::{Array, Error, Gpu, Result};

impl Gpu {
    pub fn array<T: Pod>(&self, data: impl AsRef<[T]>) -> Result<Array<T>> {
        self.upload(data.as_ref())
    }

    pub fn zeros<T: Pod>(&self, len: usize) -> Result<Array<T>> {
        self.alloc(len)
    }

    pub fn ones<T: Pod + One>(&self, len: usize) -> Result<Array<T>> {
        let array = self.allocate(len)?;
        let one = T::one();
        if let Some(raw) = &array.raw {
            if let Ok(bytes) = <[u8; 4]>::try_from(bytemuck::bytes_of(&one)) {
                let mut recorder = self.recorder(0, 0)?;
                recorder.fill(raw.raw(), array.bytes, u32::from_ne_bytes(bytes));
                recorder.storage.push(raw.clone());
                self.submit_recorded(recorder, 0)?;
            } else {
                self.upload_into(&array, &vec![one; len])?;
            }
        }
        Ok(array)
    }

    /// Produce f32 values from a half-open range of i32 indices.
    pub fn arange(&self, range: Range<i32>) -> Result<Array<f32>> {
        let len = (i64::from(range.end) - i64::from(range.start)).max(0) as usize;
        self.series(len, [0, range.start as u32, 0])
    }

    /// Produce evenly spaced values including both endpoints. With one element, use start.
    pub fn linspace(&self, start: f32, end: f32, len: usize) -> Result<Array<f32>> {
        if !(start.is_finite() && end.is_finite()) {
            return Err(Error::Argument("linspace endpoints must be finite".into()));
        }
        self.series(len, [1, start.to_bits(), end.to_bits()])
    }

    /// Upload uniformly sampled values. Floating-point samples are in [0, 1).
    pub fn random<T: Pod>(&self, len: usize) -> Result<Array<T>>
    where
        StandardUniform: Distribution<T>,
    {
        let array = self.allocate(len)?;
        let values: Vec<T> = rand::rng().sample_iter(StandardUniform).take(len).collect();
        self.upload_into(&array, &values)?;
        Ok(array)
    }

    fn series(&self, len: usize, params: [u32; 3]) -> Result<Array<f32>> {
        let output = self.allocate(len)?;
        if len > 0 {
            let params = self.upload(&params)?;
            let kernel = self.linear_kernel(include_str!("../shaders/series.wgsl"))?;
            self.dispatch(&kernel)
                .bind(0, &params)
                .bind(1, &output)
                .workgroups(self.linear_grid(len)?)
                .submit()?;
        }
        Ok(output)
    }
}
