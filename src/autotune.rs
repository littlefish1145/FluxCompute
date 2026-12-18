use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::Write,
    path::PathBuf,
    time::Duration,
};

use crate::{Capabilities, Error, Expr, Gpu, Result, fusion::Program};

const CANDIDATES: [u32; 4] = [32, 64, 128, 256];
const PASSES: usize = 7;

#[derive(Debug, Clone)]
pub struct TuneSample {
    pub workgroup: u32,
    pub elapsed: Duration,
    pub gpu_timestamp: bool,
}

#[derive(Debug, Clone)]
pub struct Tuning {
    pub workgroup: u32,
    pub cached: bool,
    pub samples: Vec<TuneSample>,
}

pub(crate) struct Tuner {
    path: Option<PathBuf>,
    device: u64,
    entries: HashMap<u64, u32>,
}

impl Tuner {
    pub fn new(caps: &Capabilities, path: Option<PathBuf>) -> Result<Self> {
        let mut entries = HashMap::new();
        if let Some(path) = &path {
            match fs::read_to_string(path) {
                Ok(contents) => {
                    for (key, width) in contents.lines().filter_map(|line| line.split_once('\t')) {
                        if let (Ok(key), Ok(width)) = (u64::from_str_radix(key, 16), width.parse())
                        {
                            entries.insert(key, width);
                        }
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
        let adapter = &caps.adapter;
        let device = hash(
            format!(
                "fluxcompute-v1:{:?}:{}:{}:{}:{}:{}:{:?}",
                adapter.backend,
                adapter.vendor,
                adapter.device,
                adapter.name,
                adapter.driver,
                adapter.driver_info,
                caps.limits
            )
            .as_bytes(),
        );
        Ok(Self {
            path,
            entries,
            device,
        })
    }

    fn key(&self, program: &Program) -> u64 {
        hash(
            format!(
                "{:016x}:{}:{}",
                self.device,
                program.len.next_power_of_two(),
                program.source
            )
            .as_bytes(),
        )
    }

    fn set(&mut self, key: u64, width: u32) -> Result<()> {
        if let Some(path) = &self.path {
            let mut file = OpenOptions::new().create(true).append(true).open(path)?;
            file.write_all(format!("{key:016x}\t{width}\n").as_bytes())?;
        }
        self.entries.insert(key, width);
        Ok(())
    }
}

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |state, &byte| {
        (state ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

impl Gpu {
    pub(crate) fn max_linear_width(&self) -> u32 {
        let limits = &self.capabilities().limits;
        limits
            .max_compute_invocations_per_workgroup
            .min(limits.max_compute_workgroup_size_x)
    }

    pub(crate) fn tuned_width(&self, program: &Program) -> u32 {
        let tuner = self.0.tuner.lock().unwrap();
        tuner
            .entries
            .get(&tuner.key(program))
            .copied()
            .filter(|width| CANDIDATES.contains(width) && *width <= self.max_linear_width())
            .unwrap_or_else(|| self.max_linear_width().min(256))
    }

    /// Measure supported workgroup sizes and use the fastest for later evaluations.
    pub fn autotune(&self, expr: &Expr) -> Result<Tuning> {
        let program = self.lower(expr, None)?;
        if program.len == 0 {
            return Err(Error::Argument("cannot tune an empty expression".into()));
        }
        let (key, cached) = {
            let tuner = self.0.tuner.lock().unwrap();
            let key = tuner.key(&program);
            (key, tuner.entries.get(&key).copied())
        };
        let max_width = self.max_linear_width();
        if let Some(workgroup) =
            cached.filter(|width| CANDIDATES.contains(width) && *width <= max_width)
        {
            return Ok(Tuning {
                workgroup,
                cached: true,
                samples: Vec::new(),
            });
        }
        let out = self.allocate(program.len)?;
        let mut samples = Vec::new();
        for workgroup in CANDIDATES.into_iter().filter(|&width| width <= max_width) {
            if self
                .grid(program.len.div_ceil(workgroup as usize * program.lanes))
                .is_err()
            {
                continue;
            }
            self.expr_dispatch(&program, &out, workgroup)?
                .submit()?
                .wait()?;
            let mut batch = self.batch();
            for _ in 0..PASSES {
                batch = batch.push(self.expr_dispatch(&program, &out, workgroup)?);
            }
            let profile = batch.profile()?;
            let (elapsed, gpu_timestamp) = if let Some(mut passes) = profile.gpu_passes {
                passes.sort_unstable();
                (passes[passes.len() / 2], true)
            } else {
                (profile.wall / PASSES as u32, false)
            };
            samples.push(TuneSample {
                workgroup,
                elapsed,
                gpu_timestamp,
            });
        }
        let workgroup = samples
            .iter()
            .min_by_key(|sample| sample.elapsed)
            .map(|sample| sample.workgroup)
            .ok_or_else(|| Error::Argument("no supported workgroup candidate".into()))?;
        self.0.tuner.lock().unwrap().set(key, workgroup)?;
        Ok(Tuning {
            workgroup,
            cached: false,
            samples,
        })
    }
}
