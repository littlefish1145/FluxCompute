use std::{
    collections::HashMap,
    ptr,
    sync::{Arc, Mutex, Weak},
};

use crate::{Error, Result, device::Core};
use ash::vk;

pub(crate) struct RawBuffer {
    pub core: Arc<Core>,
    pub raw: vk::Buffer,
    memory: vk::DeviceMemory,
    allocation_bytes: u64,
    coherent: bool,
}

impl RawBuffer {
    pub fn new(
        core: &Arc<Core>,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
    ) -> Result<Self> {
        Self::with_budget(core, size, usage, host, None)
    }

    fn with_budget(
        core: &Arc<Core>,
        size: u64,
        usage: vk::BufferUsageFlags,
        host: bool,
        remaining: Option<u64>,
    ) -> Result<Self> {
        let device = &core.device;
        let raw = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(size)
                    .usage(usage)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }?;
        let requirements = unsafe { device.get_buffer_memory_requirements(raw) };
        if let Some(remaining) = remaining
            && requirements.size > remaining
        {
            unsafe { device.destroy_buffer(raw, None) };
            return Err(Error::Limit {
                name: "available storage memory budget",
                requested: requirements.size,
                limit: remaining,
            });
        }
        let required = if host {
            vk::MemoryPropertyFlags::HOST_VISIBLE
        } else {
            vk::MemoryPropertyFlags::empty()
        };
        let preferred = if host {
            vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let types = &core.memory.memory_types[..core.memory.memory_type_count as usize];
        let Some((index, memory_type)) = types
            .iter()
            .enumerate()
            .filter(|(i, memory)| {
                (requirements.memory_type_bits & (1 << i)) != 0
                    && memory.property_flags.contains(required)
            })
            .max_by_key(|(_, memory)| (memory.property_flags & preferred).as_raw().count_ones())
        else {
            unsafe { device.destroy_buffer(raw, None) };
            return Err(Error::DeviceMemory("no suitable Vulkan memory type".into()));
        };
        let allocation = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index as u32);
        let memory = match unsafe { device.allocate_memory(&allocation, None) } {
            Ok(memory) => memory,
            Err(error) => {
                unsafe { device.destroy_buffer(raw, None) };
                return Err(error.into());
            }
        };
        let buffer = Self {
            core: core.clone(),
            raw,
            memory,
            allocation_bytes: requirements.size,
            coherent: memory_type
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
        };
        unsafe { device.bind_buffer_memory(raw, memory, 0) }?;
        Ok(buffer)
    }

    pub fn write(&self, bytes: &[u8]) -> Result<()> {
        let device = &self.core.device;
        let dst = unsafe {
            device.map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }?;
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast(), bytes.len()) };
        let result = if self.coherent {
            Ok(())
        } else {
            unsafe { device.flush_mapped_memory_ranges(&[self.mapped_range()]) }
        };
        unsafe { device.unmap_memory(self.memory) };
        Ok(result?)
    }

    pub fn read(&self, bytes: &mut [u8]) -> Result<()> {
        let device = &self.core.device;
        let src = unsafe {
            device.map_memory(self.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }?;
        let result = if self.coherent {
            Ok(())
        } else {
            unsafe { device.invalidate_mapped_memory_ranges(&[self.mapped_range()]) }
        };
        if result.is_ok() {
            unsafe { ptr::copy_nonoverlapping(src.cast(), bytes.as_mut_ptr(), bytes.len()) };
        }
        unsafe { device.unmap_memory(self.memory) };
        Ok(result?)
    }

    fn mapped_range(&self) -> vk::MappedMemoryRange<'static> {
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
    }
}

impl Drop for RawBuffer {
    fn drop(&mut self) {
        unsafe {
            self.core.device.destroy_buffer(self.raw, None);
            self.core.device.free_memory(self.memory, None);
        }
    }
}

struct Free {
    bins: HashMap<u64, Vec<RawBuffer>>,
    bytes: u64,
    hits: u64,
    misses: u64,
    allocation: StorageStats,
}

impl Free {
    fn trim(&mut self) -> u64 {
        let bytes = self.allocation.cached_bytes;
        self.bins.clear();
        self.bytes = 0;
        self.allocation.cached_bytes = 0;
        self.allocation.reserved_bytes -= bytes;
        bytes
    }
}

/// Vulkan device-memory accounting for the storage pool, excluding transfer staging.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StorageStats {
    /// Logical bytes of live buffers, including those retained by in-flight commands.
    pub allocated_bytes: u64,
    /// Driver allocation sizes of live and cached buffers.
    pub reserved_bytes: u64,
    pub peak_allocated_bytes: u64,
    pub peak_reserved_bytes: u64,
    /// Driver allocation sizes of idle buffers available for reuse.
    pub cached_bytes: u64,
    /// Live memory reserved for size-class padding and Vulkan alignment.
    pub internal_fragmentation_bytes: u64,
}

pub(crate) struct Pool {
    pub(crate) budget: u64,
    storage_budget: Option<u64>,
    free: Mutex<Free>,
}

pub(crate) struct Allocation {
    buffer: Option<RawBuffer>,
    capacity: u64,
    size: u64,
    pool: Weak<Pool>,
}

impl Pool {
    pub fn new(budget: u64, storage_budget: Option<u64>) -> Self {
        Self {
            budget,
            storage_budget,
            free: Mutex::new(Free {
                bins: HashMap::new(),
                bytes: 0,
                hits: 0,
                misses: 0,
                allocation: StorageStats::default(),
            }),
        }
    }

    pub fn take(
        self: &Arc<Self>,
        core: &Arc<Core>,
        size: u64,
        max: u64,
    ) -> Result<Arc<Allocation>> {
        let padded = size
            .checked_next_multiple_of(4)
            .ok_or_else(|| Error::Argument("buffer size overflow".into()))?;
        let capacity = padded
            .checked_next_power_of_two()
            .filter(|&size| size <= max)
            .unwrap_or(padded);
        let mut free = self.free.lock().unwrap();
        let raw = free.bins.get_mut(&capacity).and_then(Vec::pop);
        let buffer = match raw {
            Some(raw) => {
                free.bytes -= capacity;
                free.hits += 1;
                free.allocation.cached_bytes -= raw.allocation_bytes;
                raw
            }
            None => {
                free.misses += 1;
                let allocate = |reserved| {
                    RawBuffer::with_budget(
                        core,
                        capacity,
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                        false,
                        self.storage_budget.map(|budget| budget - reserved),
                    )
                };
                let buffer = match allocate(free.allocation.reserved_bytes) {
                    Err(Error::DeviceMemory(_)) if free.allocation.cached_bytes != 0 => {
                        // A larger idle cache must not starve a differently sized allocation.
                        free.trim();
                        allocate(free.allocation.reserved_bytes)?
                    }
                    Err(Error::Limit { requested, .. })
                        if free.allocation.cached_bytes != 0
                            && self.storage_budget.is_some_and(|budget| {
                                let live =
                                    free.allocation.reserved_bytes - free.allocation.cached_bytes;
                                requested <= budget - live
                            }) =>
                    {
                        free.trim();
                        allocate(free.allocation.reserved_bytes)?
                    }
                    result => result?,
                };
                free.allocation.reserved_bytes += buffer.allocation_bytes;
                buffer
            }
        };
        let stats = &mut free.allocation;
        stats.allocated_bytes += size;
        stats.internal_fragmentation_bytes += buffer.allocation_bytes - size;
        stats.peak_allocated_bytes = stats.peak_allocated_bytes.max(stats.allocated_bytes);
        stats.peak_reserved_bytes = stats.peak_reserved_bytes.max(stats.reserved_bytes);
        Ok(Arc::new(Allocation {
            buffer: Some(buffer),
            capacity,
            size,
            pool: Arc::downgrade(self),
        }))
    }

    pub fn storage_stats(&self) -> StorageStats {
        self.free.lock().unwrap().allocation
    }

    pub fn trim(&self) -> u64 {
        self.free.lock().unwrap().trim()
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        let free = self.free.lock().unwrap();
        (free.hits, free.misses, free.bytes)
    }
}

impl Allocation {
    pub fn raw(&self) -> vk::Buffer {
        self.buffer.as_ref().unwrap().raw
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.upgrade() {
            let mut free = pool.free.lock().unwrap();
            let bytes = self.buffer.as_ref().unwrap().allocation_bytes;
            free.allocation.allocated_bytes -= self.size;
            free.allocation.internal_fragmentation_bytes -= bytes - self.size;
            if self.capacity <= pool.budget - free.bytes {
                free.bytes += self.capacity;
                free.allocation.cached_bytes += bytes;
                free.bins
                    .entry(self.capacity)
                    .or_default()
                    .push(self.buffer.take().unwrap());
            } else {
                // Release the Vulkan memory before another thread can reserve this budget.
                drop(self.buffer.take());
                free.allocation.reserved_bytes -= bytes;
            }
        }
    }
}
