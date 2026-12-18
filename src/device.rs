use std::{
    ffi::CStr,
    path::PathBuf,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
        mpsc,
    },
};

use crate::{
    Error, Result, StorageStats, autotune::Tuner, dispatch::QueueState, kernel::Cache, memory::Pool,
};
use ash::{Entry, Instance, vk};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PowerPreference {
    #[default]
    HighPerformance,
    LowPower,
}

#[derive(Clone, Debug)]
pub struct GpuOptions {
    /// Maximum idle size-class bytes. Zero disables retention. AUTO_POOL_BUDGET
    /// selects one eighth of the largest device-local heap, capped at 1 GiB.
    pub pool_budget: u64,
    pub pipeline_capacity: usize,
    pub tuning_path: Option<PathBuf>,
    pub power_preference: PowerPreference,
}

impl GpuOptions {
    pub const AUTO_POOL_BUDGET: u64 = u64::MAX;

    fn idle_budget(&self, local_heap: u64, storage_limit: Option<u64>) -> u64 {
        let budget = if self.pool_budget == Self::AUTO_POOL_BUDGET {
            (local_heap / 8).min(1 << 30)
        } else {
            self.pool_budget
        };
        budget.min(storage_limit.unwrap_or(u64::MAX))
    }
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self {
            pool_budget: Self::AUTO_POOL_BUDGET,
            pipeline_capacity: 128,
            tuning_path: None,
            power_preference: PowerPreference::HighPerformance,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AdapterInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub backend: Backend,
    pub driver: String,
    pub driver_info: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Vulkan,
}

#[derive(Clone, Debug)]
pub struct Limits {
    pub max_buffer_size: u64,
    pub max_storage_buffer_binding_size: u32,
    pub max_storage_buffers_per_shader_stage: u32,
    pub max_bindings_per_bind_group: u32,
    pub max_compute_workgroups_per_dimension: u32,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_workgroup_size_y: u32,
    pub max_compute_invocations_per_workgroup: u32,
}

#[derive(Clone, Debug)]
pub struct Capabilities {
    pub adapter: AdapterInfo,
    pub limits: Limits,
    pub timestamps: bool,
    pub fp16: bool,
    pub storage16: bool,
    /// Device supports the 16x16x16 FP16-input FP32-accumulator subgroup variant.
    pub cooperative_f16: bool,
    pub subgroups: bool,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Stats {
    pub pool_hits: u64,
    pub pool_misses: u64,
    pub pool_idle_bytes: u64,
    pub pipeline_hits: u64,
    pub pipeline_misses: u64,
    pub submissions: u64,
    pub dispatches: u64,
}

struct VulkanInstance {
    raw: Instance,
    _entry: Entry,
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        unsafe { self.raw.destroy_instance(None) };
    }
}

pub(crate) struct Core {
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub family: u32,
    pub memory: vk::PhysicalDeviceMemoryProperties,
    pub timestamp_bits: u32,
    pub timestamp_period: f32,
    pub grid_limits: [u32; 3],
    pub group_limits: [u32; 3],
    pub subgroup_ops: vk::SubgroupFeatureFlags,
    pub storage16: bool,
    pub shared_memory: u32,
    _instance: VulkanInstance,
}

impl Drop for Core {
    fn drop(&mut self) {
        // Every child resource owns an Arc to this device.
        unsafe { self.device.destroy_device(None) };
    }
}

#[derive(Clone)]
pub struct Gpu(pub(crate) Arc<Inner>);

type PollJob = Box<dyn FnOnce() + Send>;

pub(crate) struct Inner {
    pub core: Arc<Core>,
    pub queue: Mutex<QueueState>,
    pub caps: Capabilities,
    pub pool: Arc<Pool>,
    pub cache: Mutex<Cache>,
    pub tuner: Mutex<Tuner>,
    pub submissions: AtomicU64,
    pub dispatches: AtomicU64,
    worker: OnceLock<mpsc::Sender<PollJob>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let _ = unsafe { self.core.device.queue_wait_idle(self.core.queue) };
    }
}

impl Gpu {
    /// Check for a Vulkan 1.2 compute adapter without opening a logical device.
    pub fn probe() -> Result<()> {
        let instance = open_instance()?;
        select_device(&instance.raw, PowerPreference::default()).map(|_| ())
    }

    pub fn auto() -> Result<Self> {
        Self::new(GpuOptions::default())
    }

    pub fn new(options: GpuOptions) -> Result<Self> {
        Self::with_storage_budget(options, None)
    }

    /// Create a device with a hard budget for pooled storage, including cached allocations.
    /// Temporary host-visible staging allocations are accounted for separately by Vulkan.
    pub fn new_with_storage_budget(options: GpuOptions, bytes: u64) -> Result<Self> {
        Self::with_storage_budget(options, Some(bytes))
    }

    fn with_storage_budget(options: GpuOptions, budget: Option<u64>) -> Result<Self> {
        let (core, caps) = open_vulkan(options.power_preference)?;
        let local_heap = core.memory.memory_heaps[..core.memory.memory_heap_count as usize]
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max()
            .unwrap_or(0);
        let idle_budget = options.idle_budget(local_heap, budget);
        let tuner = Tuner::new(&caps, options.tuning_path)?;
        Ok(Self(Arc::new(Inner {
            core: Arc::new(core),
            queue: Mutex::new(QueueState::default()),
            caps,
            pool: Arc::new(Pool::new(idle_budget, budget)),
            cache: Mutex::new(Cache::new(options.pipeline_capacity)),
            tuner: Mutex::new(tuner),
            submissions: 0.into(),
            dispatches: 0.into(),
            worker: OnceLock::new(),
        })))
    }

    pub async fn new_async(options: GpuOptions) -> Result<Self> {
        Self::new(options)
    }

    pub fn capabilities(&self) -> &Capabilities {
        &self.0.caps
    }

    /// Effective idle-buffer budget after device selection. This does not reserve memory.
    pub fn pool_budget(&self) -> u64 {
        self.0.pool.budget
    }

    pub fn storage_stats(&self) -> StorageStats {
        self.0.pool.storage_stats()
    }

    /// Release cached storage and return the number of Vulkan allocation bytes released.
    pub fn trim_storage_cache(&self) -> u64 {
        self.0.pool.trim()
    }

    pub fn stats(&self) -> Stats {
        let (pool_hits, pool_misses, pool_idle_bytes) = self.0.pool.stats();
        let (pipeline_hits, pipeline_misses) = self.0.cache.lock().unwrap().stats();
        Stats {
            pool_hits,
            pool_misses,
            pool_idle_bytes,
            pipeline_hits,
            pipeline_misses,
            submissions: self.0.submissions.load(Relaxed),
            dispatches: self.0.dispatches.load(Relaxed),
        }
    }

    pub fn poll(&self) -> Result<()> {
        self.0.queue.lock().unwrap().reap()
    }

    pub(crate) fn same(&self, other: &Self, resource: &'static str) -> Result<()> {
        if !Arc::ptr_eq(&self.0, &other.0) {
            return Err(Error::DeviceMismatch(resource));
        }
        Ok(())
    }

    pub(crate) fn enqueue_poll(&self, job: PollJob) -> Result<()> {
        self.0
            .worker
            .get_or_init(|| {
                let (send, receive) = mpsc::channel::<PollJob>();
                std::thread::spawn(move || {
                    for job in receive {
                        job();
                    }
                });
                send
            })
            .send(job)
            .map_err(|_| Error::Completion)
    }
}

fn open_instance() -> Result<VulkanInstance> {
    let entry = unsafe { Entry::load() }.map_err(|error| Error::Adapter(error.to_string()))?;
    let extensions = unsafe { entry.enumerate_instance_extension_properties(None) }?;
    let portability = extensions.iter().any(|extension| {
        (unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) })
            == ash::khr::portability_enumeration::NAME
    });
    let names = if portability {
        vec![ash::khr::portability_enumeration::NAME.as_ptr()]
    } else {
        vec![]
    };
    let flags = if portability {
        vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR
    } else {
        vk::InstanceCreateFlags::empty()
    };
    let validation = std::env::var_os("FLUXCOMPUTE_VK_VALIDATION").is_some();
    let layers = if validation {
        vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
    } else {
        vec![]
    };
    let app = vk::ApplicationInfo::default()
        .application_name(c"FluxCompute")
        .api_version(vk::API_VERSION_1_2);
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_extension_names(&names)
                .enabled_layer_names(&layers)
                .flags(flags),
            None,
        )
    }
    .map_err(|error| Error::Adapter(format!("{error:?}")))?;
    Ok(VulkanInstance {
        raw: instance,
        _entry: entry,
    })
}

fn select_device(
    instance: &Instance,
    preference: PowerPreference,
) -> Result<(vk::PhysicalDevice, u32, u32, vk::PhysicalDeviceProperties)> {
    let devices = unsafe { instance.enumerate_physical_devices() }?;
    devices
        .into_iter()
        .filter_map(|physical| {
            let props = unsafe { instance.get_physical_device_properties(physical) };
            if props.api_version < vk::API_VERSION_1_2 {
                return None;
            }
            let families =
                unsafe { instance.get_physical_device_queue_family_properties(physical) };
            let (family, queue) = families
                .iter()
                .enumerate()
                .filter(|(_, family)| {
                    family.queue_count > 0 && family.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
                .max_by_key(|(_, family)| !family.queue_flags.contains(vk::QueueFlags::GRAPHICS))?;
            Some((physical, family as u32, queue.timestamp_valid_bits, props))
        })
        .max_by_key(|(_, _, _, props)| match (preference, props.device_type) {
            (PowerPreference::HighPerformance, vk::PhysicalDeviceType::DISCRETE_GPU)
            | (PowerPreference::LowPower, vk::PhysicalDeviceType::INTEGRATED_GPU) => 3,
            (_, vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU) => 2,
            (_, vk::PhysicalDeviceType::CPU) => 0,
            _ => 1,
        })
        .ok_or_else(|| Error::Adapter("requires a Vulkan 1.2 compute queue".into()))
}

fn open_vulkan(preference: PowerPreference) -> Result<(Core, Capabilities)> {
    let owner = open_instance()?;
    let instance = &owner.raw;
    let (physical, family, timestamp_bits, props) = select_device(instance, preference)?;
    let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut features11)
        .push_next(&mut features12);
    unsafe { instance.get_physical_device_features2(physical, &mut features) };
    let core_features = vk::PhysicalDeviceFeatures::default()
        .robust_buffer_access(features.features.robust_buffer_access != 0);
    let fp16 = features12.shader_float16 != 0;
    let storage16 = features11.storage_buffer16_bit_access != 0;
    let mut enabled11 =
        vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(storage16);
    let mut enabled12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(fp16);
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut maintenance = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    unsafe {
        instance.get_physical_device_properties2(
            physical,
            &mut vk::PhysicalDeviceProperties2::default()
                .push_next(&mut subgroup)
                .push_next(&mut maintenance)
                .push_next(&mut driver),
        );
    }
    let subgroup_ops = if subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
    {
        subgroup.supported_operations
    } else {
        vk::SubgroupFeatureFlags::empty()
    };
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&[1.0])];
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }?;
    let mut names: Vec<_> = extensions
        .iter()
        .filter(|extension| {
            (unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) })
                == ash::khr::portability_subset::NAME
        })
        .map(|_| ash::khr::portability_subset::NAME.as_ptr())
        .collect();
    let has_extension = |name: &CStr| {
        extensions
            .iter()
            .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) == name })
    };
    let mut cooperative_f16 = false;
    if storage16
        && fp16
        && features12.vulkan_memory_model != 0
        && features12.vulkan_memory_model_device_scope != 0
        && subgroup.subgroup_size == 32
        && has_extension(ash::khr::cooperative_matrix::NAME)
        && has_extension(ash::ext::subgroup_size_control::NAME)
    {
        let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        let mut full = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut stages = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
        unsafe {
            instance.get_physical_device_features2(
                physical,
                &mut vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut coop)
                    .push_next(&mut full),
            );
            instance.get_physical_device_properties2(
                physical,
                &mut vk::PhysicalDeviceProperties2::default().push_next(&mut stages),
            );
        }
        let ext = ash::khr::cooperative_matrix::Instance::new(&owner._entry, instance);
        let matrix_types =
            unsafe { ext.get_physical_device_cooperative_matrix_properties(physical) };
        cooperative_f16 = coop.cooperative_matrix != 0
            && full.compute_full_subgroups != 0
            && stages
                .cooperative_matrix_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
            && matrix_types.is_ok_and(|list| {
                list.iter().any(|v| {
                    v.scope == vk::ScopeKHR::SUBGROUP
                        && (v.m_size, v.n_size, v.k_size) == (16, 16, 16)
                        && v.a_type == vk::ComponentTypeKHR::FLOAT16
                        && v.b_type == vk::ComponentTypeKHR::FLOAT16
                        && v.c_type == vk::ComponentTypeKHR::FLOAT32
                        && v.result_type == vk::ComponentTypeKHR::FLOAT32
                        && v.saturating_accumulation == 0
                })
            });
    }
    if cooperative_f16 {
        names.push(ash::khr::cooperative_matrix::NAME.as_ptr());
        names.push(ash::ext::subgroup_size_control::NAME.as_ptr());
        enabled12.vulkan_memory_model = vk::TRUE;
        // Existing WGSL atomics use Device scope even for non-cooperative shaders.
        enabled12.vulkan_memory_model_device_scope = vk::TRUE;
    }
    let mut full_enabled =
        vk::PhysicalDeviceSubgroupSizeControlFeatures::default().compute_full_subgroups(true);
    let mut coop_enabled =
        vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .enabled_extension_names(&names)
        .enabled_features(&core_features)
        .push_next(&mut enabled11)
        .push_next(&mut enabled12);
    if cooperative_f16 {
        info = info
            .push_next(&mut coop_enabled)
            .push_next(&mut full_enabled);
    }
    let device = unsafe { instance.create_device(physical, &info, None) }
        .map_err(|error| Error::Device(format!("{error:?}")))?;
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let name = |value: &[std::ffi::c_char]| {
        unsafe { CStr::from_ptr(value.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    };
    let limits = props.limits;
    let caps = Capabilities {
        adapter: AdapterInfo {
            name: name(&props.device_name),
            vendor: props.vendor_id,
            device: props.device_id,
            backend: Backend::Vulkan,
            driver: name(&driver.driver_name),
            driver_info: name(&driver.driver_info),
        },
        limits: Limits {
            max_buffer_size: maintenance.max_memory_allocation_size,
            max_storage_buffer_binding_size: limits.max_storage_buffer_range,
            max_storage_buffers_per_shader_stage: limits.max_per_stage_descriptor_storage_buffers,
            max_bindings_per_bind_group: limits.max_descriptor_set_storage_buffers,
            max_compute_workgroups_per_dimension: *limits
                .max_compute_work_group_count
                .iter()
                .min()
                .unwrap(),
            max_compute_workgroup_size_x: limits.max_compute_work_group_size[0],
            max_compute_workgroup_size_y: limits.max_compute_work_group_size[1],
            max_compute_invocations_per_workgroup: limits.max_compute_work_group_invocations,
        },
        timestamps: timestamp_bits != 0,
        fp16,
        storage16,
        cooperative_f16,
        subgroups: subgroup_ops.contains(vk::SubgroupFeatureFlags::BASIC),
    };
    let core = Core {
        device,
        queue,
        family,
        memory,
        timestamp_bits,
        timestamp_period: limits.timestamp_period,
        grid_limits: limits.max_compute_work_group_count,
        group_limits: limits.max_compute_work_group_size,
        subgroup_ops,
        storage16,
        shared_memory: limits.max_compute_shared_memory_size,
        _instance: owner,
    };
    Ok((core, caps))
}

#[cfg(test)]
mod budget_tests {
    use super::GpuOptions;

    #[test]
    fn resolve_idle_budget() {
        let mut opts = GpuOptions::default();
        assert_eq!(opts.idle_budget(512 << 20, None), 64 << 20);
        assert_eq!(opts.idle_budget(4 << 30, None), 512 << 20);
        assert_eq!(opts.idle_budget(24 << 30, None), 1 << 30);
        assert_eq!(opts.idle_budget(8 << 30, Some(32 << 20)), 32 << 20);
        opts.pool_budget = 0;
        assert_eq!(opts.idle_budget(8 << 30, None), 0);
        opts.pool_budget = 12345;
        assert_eq!(opts.idle_budget(8 << 30, None), 12345);
    }
}
