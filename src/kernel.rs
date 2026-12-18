use std::{collections::HashMap, ffi::CString, sync::Arc};

use crate::{Error, Gpu, Result, device::Core, limit};
use ash::vk;
use naga::{
    AddressSpace, ShaderStage,
    back::{pipeline_constants::process_overrides, spv},
    valid,
};

#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    native: bool,
    source: String,
    entry: String,
    constants: Vec<(String, u64)>,
    explicit_bounds: bool,
}

pub(crate) struct Pipeline {
    pub core: Arc<Core>,
    pub raw: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub descriptors: vk::DescriptorSetLayout,
    pub push_bytes: u32,
    pub bindings: Vec<(u32, u64)>,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            self.core.device.destroy_pipeline(self.raw, None);
            self.core.device.destroy_pipeline_layout(self.layout, None);
            self.core
                .device
                .destroy_descriptor_set_layout(self.descriptors, None);
        }
    }
}

#[derive(Clone)]
pub struct Kernel {
    pub(crate) gpu: Gpu,
    pub(crate) pipeline: Arc<Pipeline>,
}

pub(crate) struct Cache {
    entries: HashMap<Key, (Arc<Pipeline>, u64)>,
    capacity: usize,
    hits: u64,
    misses: u64,
}

impl Cache {
    pub fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            capacity,
            hits: 0,
            misses: 0,
        }
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
}

impl Gpu {
    pub fn kernel(&self, source: &str) -> Result<Kernel> {
        self.kernel_with(source, "main", &[])
    }

    pub fn kernel_with(
        &self,
        source: &str,
        entry: &str,
        constants: &[(&str, f64)],
    ) -> Result<Kernel> {
        self.kernel_with_bounds(source, entry, constants, false)
    }

    /// Compile a checked, bundled GEMM whose dispatch and buffer sizes are validated by its caller.
    pub(crate) fn gemm_kernel(
        &self,
        source: &'static str,
        constants: &[(&str, f64)],
    ) -> Result<Kernel> {
        self.kernel_with_bounds(source, "main", constants, true)
    }

    fn kernel_with_bounds(
        &self,
        source: &str,
        entry: &str,
        constants: &[(&str, f64)],
        explicit_bounds: bool,
    ) -> Result<Kernel> {
        let mut overrides: Vec<_> = constants
            .iter()
            .map(|(name, value)| ((*name).to_owned(), value.to_bits()))
            .collect();
        overrides.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if overrides.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::Argument("duplicate WGSL override".into()));
        }
        let key = Key {
            native: false,
            source: source.to_owned(),
            entry: entry.to_owned(),
            constants: overrides,
            explicit_bounds,
        };
        self.cached_kernel(key, || {
            self.compile(source, entry, constants, explicit_bounds)
        })
    }

    // Only embed validated modules with known descriptor and push layouts.
    pub(crate) fn half_kernel(&self, block: usize) -> Result<Kernel> {
        let cooperative = block != 8;
        let (name, bytes): (&str, &[u8]) = if block == 32 {
            (
                "half_blocked",
                include_bytes!("../shaders/half_gemm_blocked.spv"),
            )
        } else if cooperative {
            (
                "half_coop",
                include_bytes!("../shaders/half_gemm_cooperative.spv"),
            )
        } else {
            (
                "half_generic",
                include_bytes!("../shaders/half_gemm_generic.spv"),
            )
        };
        let key = Key {
            native: true,
            source: name.into(),
            entry: "main".into(),
            constants: Vec::new(),
            explicit_bounds: true,
        };
        self.cached_kernel(key, || {
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes))
                .map_err(|e| Error::Validation(e.to_string()))?;
            create_pipeline(
                &self.0.core,
                c"main",
                &words,
                vec![(0, 2), (1, 2), (2, 2), (3, 2)],
                36,
                cooperative,
            )
        })
    }

    fn cached_kernel(
        &self,
        key: Key,
        compile: impl FnOnce() -> Result<Pipeline>,
    ) -> Result<Kernel> {
        let mut cache = self.0.cache.lock().unwrap();
        let accesses = cache.hits + cache.misses + 1;
        if let Some((pipeline, age)) = cache.entries.get_mut(&key) {
            let pipeline = pipeline.clone();
            *age = accesses;
            cache.hits += 1;
            return Ok(Kernel {
                gpu: self.clone(),
                pipeline,
            });
        }
        cache.misses += 1;
        let pipeline = Arc::new(compile()?);
        if cache.capacity != 0 {
            if cache.entries.len() == cache.capacity {
                let oldest = cache
                    .entries
                    .iter()
                    .min_by_key(|(_, (_, age))| *age)
                    .map(|(key, _)| key.clone())
                    .unwrap();
                cache.entries.remove(&oldest);
            }
            cache.entries.insert(key, (pipeline.clone(), accesses));
        }
        Ok(Kernel {
            gpu: self.clone(),
            pipeline,
        })
    }

    fn compile(
        &self,
        source: &str,
        entry: &str,
        constants: &[(&str, f64)],
        explicit_bounds: bool,
    ) -> Result<Pipeline> {
        let module = naga::front::wgsl::parse_str(source)
            .map_err(|error| Error::Validation(error.emit_to_string(source)))?;
        let caps = self.capabilities();
        let core = &self.0.core;
        let mut naga_caps = valid::Capabilities::default();
        naga_caps.insert(
            valid::Capabilities::PUSH_CONSTANT | valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        naga_caps.set(valid::Capabilities::SHADER_FLOAT16, caps.fp16);
        naga_caps.set(valid::Capabilities::SUBGROUP, caps.subgroups);
        let info = valid::Validator::new(valid::ValidationFlags::all(), naga_caps)
            .validate(&module)
            .map_err(|error| Error::Validation(error.emit_to_string(source)))?;
        let overrides = constants
            .iter()
            .map(|(name, value)| ((*name).to_owned(), *value))
            .collect();
        let (module, info) = process_overrides(
            &module,
            &info,
            Some((ShaderStage::Compute, entry)),
            &overrides,
        )
        .map_err(|error| Error::Validation(error.to_string()))?;
        let index = module
            .entry_points
            .iter()
            .position(|ep| ep.name == entry && ep.stage == ShaderStage::Compute)
            .ok_or_else(|| Error::Validation(format!("compute entry point {entry:?} not found")))?;
        let size = module.entry_points[index].workgroup_size;
        for (&count, max) in size.iter().zip(core.group_limits) {
            limit("workgroup size per dimension", count.into(), max.into())?;
        }
        limit(
            "workgroup invocations",
            size.into_iter().map(u64::from).product(),
            caps.limits.max_compute_invocations_per_workgroup.into(),
        )?;
        let mut bindings = Vec::new();
        let mut binding_map = spv::BindingMap::default();
        let mut push_bytes = 0;
        let mut shared_bytes = 0u64;
        for (handle, item) in module.global_variables.iter() {
            if info.get_entry_point(index)[handle].is_empty() {
                continue;
            }
            let bytes = u64::from(module.types[item.ty].inner.size(module.to_ctx()));
            if item.space == AddressSpace::PushConstant {
                if push_bytes != 0 || bytes == 0 || bytes > 128 || bytes % 4 != 0 {
                    return Err(Error::Validation(
                        "expected one push block of 1..32 words".into(),
                    ));
                }
                push_bytes = bytes as u32;
            }
            if item.space == AddressSpace::WorkGroup {
                // Vulkan may pad each workgroup variable to its alignment.
                shared_bytes += bytes.next_multiple_of(16);
            }
            if let Some(binding) = item.binding {
                if binding.group != 0
                    || !matches!(item.space, AddressSpace::Storage { .. })
                    || matches!(
                        module.types[item.ty].inner,
                        naga::TypeInner::BindingArray { .. }
                    )
                {
                    return Err(Error::Validation(
                        "expected a storage buffer in bind group 0".into(),
                    ));
                }
                binding_map.insert(
                    binding,
                    spv::BindingInfo {
                        descriptor_set: 0,
                        binding: binding.binding,
                        binding_array_size: None,
                    },
                );
                bindings.push((binding.binding, bytes));
            }
        }
        limit(
            "workgroup storage bytes",
            shared_bytes,
            core.shared_memory.into(),
        )?;
        let count = bindings.len() as u64;
        limit(
            "storage buffers per compute stage",
            count,
            caps.limits.max_storage_buffers_per_shader_stage.into(),
        )?;
        limit(
            "storage buffers per descriptor set",
            count,
            caps.limits.max_bindings_per_bind_group.into(),
        )?;
        bindings.sort_unstable();
        let mut capabilities = naga::FastHashSet::default();
        capabilities.insert(spv::Capability::Shader);
        if caps.fp16 {
            capabilities.insert(spv::Capability::Float16);
        }
        if core.storage16 {
            capabilities.insert(spv::Capability::StorageBuffer16BitAccess);
        }
        for (feature, capability) in [
            (
                vk::SubgroupFeatureFlags::BASIC,
                spv::Capability::GroupNonUniform,
            ),
            (
                vk::SubgroupFeatureFlags::VOTE,
                spv::Capability::GroupNonUniformVote,
            ),
            (
                vk::SubgroupFeatureFlags::ARITHMETIC,
                spv::Capability::GroupNonUniformArithmetic,
            ),
            (
                vk::SubgroupFeatureFlags::BALLOT,
                spv::Capability::GroupNonUniformBallot,
            ),
            (
                vk::SubgroupFeatureFlags::SHUFFLE,
                spv::Capability::GroupNonUniformShuffle,
            ),
            (
                vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
                spv::Capability::GroupNonUniformShuffleRelative,
            ),
            (
                vk::SubgroupFeatureFlags::QUAD,
                spv::Capability::GroupNonUniformQuad,
            ),
        ] {
            if core.subgroup_ops.contains(feature) {
                capabilities.insert(capability);
            }
        }
        let policy = if explicit_bounds {
            naga::proc::BoundsCheckPolicy::Unchecked
        } else {
            naga::proc::BoundsCheckPolicy::Restrict
        };
        let bounds = naga::proc::BoundsCheckPolicies {
            index: policy,
            buffer: policy,
            ..Default::default()
        };
        let mut options = spv::Options {
            lang_version: (1, 5),
            fake_missing_bindings: false,
            binding_map,
            capabilities: Some(capabilities),
            bounds_check_policies: bounds,
            ..Default::default()
        };
        if explicit_bounds {
            // Both tiled kernels write every shared element they read before each barrier.
            options.zero_initialize_workgroup_memory = spv::ZeroInitializeWorkgroupMemoryMode::None;
            options.force_loop_bounding = false;
        }
        let mut words = spv::write_vec(
            &module,
            &info,
            &options,
            Some(&spv::PipelineOptions {
                shader_stage: ShaderStage::Compute,
                entry_point: entry.into(),
            }),
        )
        .map_err(|error| Error::Validation(error.to_string()))?;
        if explicit_bounds {
            crate::spirv_compat::unroll_gemm_inner_loop(&mut words);
        }
        crate::spirv_compat::fix_workgroup_layout(&mut words)?;
        crate::spirv_compat::fix_atomic_ordering(&mut words);
        let name =
            CString::new(entry).map_err(|_| Error::Validation("invalid entry point".into()))?;
        create_pipeline(core, name.as_c_str(), &words, bindings, push_bytes, false)
    }
}

fn create_pipeline(
    core: &Arc<Core>,
    entry: &std::ffi::CStr,
    words: &[u32],
    bindings: Vec<(u32, u64)>,
    push_bytes: u32,
    full_subgroups: bool,
) -> Result<Pipeline> {
    let device = &core.device;
    let descriptors: Vec<_> = bindings
        .iter()
        .map(|&(id, _)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(id)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let mut pipeline = Pipeline {
        core: core.clone(),
        raw: vk::Pipeline::null(),
        layout: vk::PipelineLayout::null(),
        descriptors: vk::DescriptorSetLayout::null(),
        bindings,
        push_bytes,
    };
    pipeline.descriptors = unsafe {
        device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&descriptors),
            None,
        )
    }?;
    let layouts = [pipeline.descriptors];
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(push_bytes)];
    pipeline.layout = unsafe {
        device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&layouts)
                .push_constant_ranges(&ranges[..usize::from(push_bytes != 0)]),
            None,
        )
    }?;
    let shader = unsafe {
        device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
    }?;
    let flags = if full_subgroups {
        vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
    } else {
        vk::PipelineShaderStageCreateFlags::empty()
    };
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .flags(flags)
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(entry);
    let spec = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline.layout);
    let result =
        unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[spec], None) };
    unsafe { device.destroy_shader_module(shader, None) };
    pipeline.raw = match result {
        Ok(pipelines) => pipelines[0],
        Err((pipelines, error)) => {
            for partial in pipelines {
                unsafe { device.destroy_pipeline(partial, None) };
            }
            return Err(error.into());
        }
    };
    Ok(pipeline)
}
