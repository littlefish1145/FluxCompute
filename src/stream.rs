use std::sync::Arc;

use crate::{Batch, Buffer, Dispatch, Error, Expr, Gpu, Result, Submission};

/// An FP32 array owned by a command stream. Resolve it before using it outside the stream.
#[derive(Clone)]
pub struct StreamArray {
    buffer: Buffer<f32>,
    stream: Arc<()>,
}

/// Records ordered work on a device's compute queue.
pub struct Stream {
    gpu: Gpu,
    id: Arc<()>,
    batch: Batch,
    submitted: Option<Submission>,
    capacity: usize,
    failed: bool,
}

impl Gpu {
    /// Start a stream that automatically flushes after 128 dispatches.
    pub fn stream(&self) -> Result<Stream> {
        self.stream_with_capacity(128)
    }

    pub fn stream_with_capacity(&self, capacity: usize) -> Result<Stream> {
        if capacity == 0 {
            return Err(Error::Argument("stream capacity must be positive".into()));
        }
        Ok(Stream {
            gpu: self.clone(),
            id: Arc::new(()),
            batch: self.batch(),
            submitted: None,
            capacity,
            failed: false,
        })
    }
}

impl Stream {
    pub fn import(&self, buffer: &Buffer<f32>) -> Result<StreamArray> {
        self.check_state()?;
        self.gpu.same(buffer.gpu(), "stream input")?;
        Ok(self.wrap(buffer.clone()))
    }

    pub fn add(&mut self, a: &StreamArray, b: &StreamArray) -> Result<StreamArray> {
        let a = self.input(a)?;
        let b = self.input(b)?;
        let (out, dispatch) = self.gpu.prepare_expression(&(a + b), None)?;
        self.publish(out, dispatch)
    }

    pub fn relu(&mut self, input: &StreamArray) -> Result<StreamArray> {
        let input = self.input(input)?;
        let (out, dispatch) = self
            .gpu
            .prepare_expression(&Expr::from(input).relu(), None)?;
        self.publish(out, dispatch)
    }

    pub fn matmul(
        &mut self,
        a: &StreamArray,
        b: &StreamArray,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<StreamArray> {
        let (out, dispatch) = self
            .gpu
            .prepare_matmul(self.input(a)?, self.input(b)?, m, k, n)?;
        self.publish(out, dispatch)
    }

    /// Apply a numerically stable one-dimensional softmax to finite FP32 input.
    pub fn softmax(&mut self, input: &StreamArray) -> Result<StreamArray> {
        let input = self.input(input)?;
        let out = self.gpu.allocate(input.len())?;
        let dispatch = if input.is_empty() {
            None
        } else {
            let width = 1u32 << self.gpu.max_linear_width().min(256).ilog2();
            let kernel = self.gpu.kernel_with(
                include_str!("../shaders/softmax.wgsl"),
                "main",
                &[("width", f64::from(width))],
            )?;
            Some(self.gpu.dispatch(&kernel).bind(0, input).bind(1, &out))
        };
        self.publish(out, dispatch)
    }

    /// Queue a custom dispatch whose resources are already available on the device.
    pub fn enqueue(&mut self, dispatch: Dispatch) -> Result<()> {
        self.check_state()?;
        self.batch.enqueue(dispatch);
        if self.batch.len() >= self.capacity {
            self.flush()?;
        }
        Ok(())
    }

    /// Submit queued work without waiting for the GPU.
    pub fn flush(&mut self) -> Result<()> {
        self.check_state()?;
        if self.batch.len() != 0 {
            let batch = std::mem::replace(&mut self.batch, self.gpu.batch());
            self.failed = true;
            self.submitted = Some(batch.submit()?);
            self.failed = false;
        }
        Ok(())
    }

    /// Flush and wait for the latest submission. Earlier work uses the same queue.
    pub fn synchronize(&mut self) -> Result<()> {
        self.flush()?;
        if let Some(submission) = self.submitted.take() {
            self.failed = true;
            submission.wait()?;
            self.failed = false;
        }
        Ok(())
    }

    /// Flush the producer and make its buffer available to subsequent submissions.
    pub fn resolve(&mut self, array: &StreamArray) -> Result<Buffer<f32>> {
        let buffer = self.input(array)?.clone();
        self.flush()?;
        Ok(buffer)
    }

    pub fn read(&mut self, array: &StreamArray) -> Result<Vec<f32>> {
        self.resolve(array)?.read()
    }

    fn input<'a>(&self, array: &'a StreamArray) -> Result<&'a Buffer<f32>> {
        self.check_state()?;
        if !Arc::ptr_eq(&self.id, &array.stream) {
            return Err(Error::Argument(
                "array belongs to a different stream".into(),
            ));
        }
        Ok(&array.buffer)
    }

    fn check_state(&self) -> Result<()> {
        if self.failed {
            return Err(Error::Argument(
                "stream stopped after a submission failure".into(),
            ));
        }
        Ok(())
    }

    fn wrap(&self, buffer: Buffer<f32>) -> StreamArray {
        StreamArray {
            buffer,
            stream: self.id.clone(),
        }
    }

    fn publish(&mut self, buffer: Buffer<f32>, dispatch: Option<Dispatch>) -> Result<StreamArray> {
        if let Some(dispatch) = dispatch {
            self.enqueue(dispatch)?;
        }
        Ok(self.wrap(buffer))
    }
}
