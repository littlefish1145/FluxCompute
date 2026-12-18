use std::{
    ffi::{CStr, c_char, c_void},
    ptr::{self, null_mut},
    time::{Duration, Instant},
};

use super::{BenchResult, Measurements, WARMUP, WIDTH};

type Handle = *mut c_void;

macro_rules! driver_api {
    ($($field:ident = $symbol:literal ($($arg:ty),*);)+) => {
        struct Driver {
            _library: libloading::Library,
            $($field: unsafe extern "system" fn($($arg),*) -> i32,)+
        }

        impl Driver {
            fn load() -> BenchResult<Self> {
                let name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
                // Signatures match the CUDA Driver API; the library outlives all symbols.
                let library = unsafe { libloading::Library::new(name)? };
                $(let $field = unsafe { *library.get(concat!($symbol, "\0").as_bytes())? };)+
                Ok(Self { _library: library, $($field,)+ })
            }
        }
    }
}

driver_api! {
    init = "cuInit" (u32);
    count = "cuDeviceGetCount" (*mut i32);
    device = "cuDeviceGet" (*mut i32, i32);
    name = "cuDeviceGetName" (*mut c_char, i32, i32);
    retain = "cuDevicePrimaryCtxRetain" (*mut Handle, i32);
    release = "cuDevicePrimaryCtxRelease_v2" (i32);
    push = "cuCtxPushCurrent_v2" (Handle);
    pop = "cuCtxPopCurrent_v2" (*mut Handle);
    allocate = "cuMemAlloc_v2" (*mut u64, usize);
    free = "cuMemFree_v2" (u64);
    upload = "cuMemcpyHtoD_v2" (u64, *const c_void, usize);
    download = "cuMemcpyDtoH_v2" (*mut c_void, u64, usize);
    load_module = "cuModuleLoadData" (*mut Handle, *const c_void);
    unload_module = "cuModuleUnload" (Handle);
    get_function = "cuModuleGetFunction" (*mut Handle, Handle, *const c_char);
    launch = "cuLaunchKernel" (Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut Handle, *mut Handle);
    event_create = "cuEventCreate" (*mut Handle, u32);
    event_destroy = "cuEventDestroy_v2" (Handle);
    event_record = "cuEventRecord" (Handle, Handle);
    event_sync = "cuEventSynchronize" (Handle);
    elapsed = "cuEventElapsedTime" (*mut f32, Handle, Handle);
}

struct Context<'a> {
    driver: &'a Driver,
    device: i32,
    current: bool,
    module: Handle,
    buffers: Vec<u64>,
    events: Vec<Handle>,
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        let driver = self.driver;
        // Every recorded resource was created in this context on the current thread.
        unsafe {
            for &event in &self.events {
                (driver.event_destroy)(event);
            }
            for &buffer in &self.buffers {
                (driver.free)(buffer);
            }
            if !self.module.is_null() {
                (driver.unload_module)(self.module);
            }
            if self.current {
                (driver.pop)(&mut null_mut());
            }
            (driver.release)(self.device);
        }
    }
}

macro_rules! call {
    ($driver:ident.$field:ident($($arg:expr),* $(,)?)) => {{
        let status = unsafe { ($driver.$field)($($arg),*) };
        if status != 0 {
            return Err(format!("CUDA {} failed with status {status}", stringify!($field)).into());
        }
    }};
}

pub(super) fn measure(
    adapter_name: &str,
    grid: [u32; 3],
    input_a: &[f32],
    input_b: &[f32],
    runs: usize,
    launches_per_sample: u32,
) -> BenchResult<Measurements> {
    let driver = Driver::load()?;
    // All input/output pointers below refer to live storage of the driver-specified size.
    call!(driver.init(0));
    let mut count = 0;
    call!(driver.count(&mut count));
    let mut devices = Vec::new();
    for index in 0..count {
        let mut device = 0;
        let mut name = [0; 256];
        call!(driver.device(&mut device, index));
        call!(driver.name(name.as_mut_ptr(), name.len() as i32, device));
        let name = unsafe { CStr::from_ptr(name.as_ptr()) };
        if name.to_string_lossy() == adapter_name {
            devices.push(device);
        }
    }
    let [device] = devices.as_slice() else {
        return Err(format!(
            "expected one CUDA device named {adapter_name}, found {}",
            devices.len()
        )
        .into());
    };
    let mut handle = null_mut();
    call!(driver.retain(&mut handle, *device));
    let mut ctx = Context {
        driver: &driver,
        device: *device,
        current: false,
        module: null_mut(),
        buffers: Vec::new(),
        events: Vec::new(),
    };
    call!(driver.push(handle));
    ctx.current = true;
    let ptx = concat!(include_str!("vector_add.ptx"), "\0");
    call!(driver.load_module(&mut ctx.module, ptx.as_ptr().cast()));
    let mut function = null_mut();
    call!(driver.get_function(&mut function, ctx.module, c"vector_add".as_ptr()));
    let bytes = std::mem::size_of_val(input_a);
    for _ in 0..3 {
        let mut address = 0;
        call!(driver.allocate(&mut address, bytes));
        ctx.buffers.push(address);
    }
    let mut a = ctx.buffers[0];
    let mut b = ctx.buffers[1];
    let mut c = ctx.buffers[2];
    call!(driver.upload(a, input_a.as_ptr().cast(), bytes));
    call!(driver.upload(b, input_b.as_ptr().cast(), bytes));
    for _ in 0..2 {
        let mut event = null_mut();
        call!(driver.event_create(&mut event, 0));
        ctx.events.push(event);
    }
    let start = ctx.events[0];
    let end = ctx.events[1];
    let mut len = u32::try_from(input_a.len())?;
    let mut params = [
        ptr::from_mut(&mut a).cast(),
        ptr::from_mut(&mut b).cast(),
        ptr::from_mut(&mut c).cast(),
        ptr::from_mut(&mut len).cast(),
    ];
    let mut measured = Measurements::default();
    for i in 0..WARMUP + runs {
        let wall = Instant::now();
        call!(driver.event_record(start, null_mut()));
        let cpu = Instant::now();
        for _ in 0..launches_per_sample {
            call!(driver.launch(
                function,
                grid[0],
                grid[1],
                grid[2],
                WIDTH,
                1,
                1,
                0,
                null_mut(),
                params.as_mut_ptr(),
                null_mut()
            ));
        }
        let cpu = cpu.elapsed() / launches_per_sample;
        call!(driver.event_record(end, null_mut()));
        call!(driver.event_sync(end));
        let mut ms = 0.0;
        call!(driver.elapsed(&mut ms, start, end));
        if i >= WARMUP {
            measured.push(
                Some(Duration::from_secs_f64(f64::from(ms) * 1e-3) / launches_per_sample),
                cpu,
                wall.elapsed() / launches_per_sample,
            );
        }
    }
    let mut output = vec![0.0f32; input_a.len()];
    call!(driver.download(output.as_mut_ptr().cast(), c, bytes));
    assert!(output.iter().all(|&value| value == 3.75));
    Ok(measured)
}
