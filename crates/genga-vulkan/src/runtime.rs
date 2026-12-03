use std::io::Cursor;
use std::mem::ManuallyDrop;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;
use vk::{
    AccessFlags as Access, BufferUsageFlags as Usage, MemoryPropertyFlags as Memory,
    PipelineStageFlags as Stage,
};

use crate::{Error, Layout, Plane, Result};

struct Instance {
    raw: ash::Instance,
    _entry: ash::Entry,
}

impl Instance {
    fn new() -> Result<Self> {
        let entry = load_entry()?;
        let extensions = unsafe { entry.enumerate_instance_extension_properties(None)? };
        let portability = extensions.iter().any(|extension| {
            extension.extension_name_as_c_str() == Ok(ash::khr::portability_enumeration::NAME)
        });
        let app = vk::ApplicationInfo::default()
            .application_name(c"genga-panel")
            .api_version(vk::API_VERSION_1_1);
        let names = [ash::khr::portability_enumeration::NAME.as_ptr()];
        let mut info = vk::InstanceCreateInfo::default().application_info(&app);
        if portability {
            info = info
                .enabled_extension_names(&names)
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        // SAFETY: the extensions were queried and the creation inputs live through the call.
        let raw = unsafe { entry.create_instance(&info, None)? };
        Ok(Self { raw, _entry: entry })
    }
}

fn load_entry() -> Result<ash::Entry> {
    // SAFETY: use the system loader and retain it for the instance lifetime.
    let error = match unsafe { ash::Entry::load() } {
        Ok(entry) => return Ok(entry),
        Err(error) => error,
    };
    #[cfg(target_os = "macos")]
    {
        use std::path::PathBuf;

        // Python's loader search can omit the Vulkan SDK's install directory.
        let sdk = std::env::var_os("VULKAN_SDK")
            .map(|path| PathBuf::from(path).join("lib/libvulkan.1.dylib"));
        let installed = [
            "/usr/local/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
        ]
        .map(PathBuf::from);
        for path in sdk.into_iter().chain(installed) {
            // SAFETY: these paths refer to the SDK or system Vulkan loader.
            if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
                return Ok(entry);
            }
        }
    }
    Err(error.into())
}

impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: all owned devices have been destroyed first.
        unsafe { self.raw.destroy_instance(None) };
    }
}

pub(super) struct Core {
    raw: ash::Device,
    queue: vk::Queue,
    family: u32,
    memory: vk::PhysicalDeviceMemoryProperties,
    prefer_shared_memory: bool,
    pub(super) max_storage_size: u32,
    pub(super) name: String,
    instance: ManuallyDrop<Instance>,
    abandoned: AtomicBool,
}

impl Core {
    fn new(index: usize) -> Result<Arc<Self>> {
        let instance = Instance::new()?;
        // SAFETY: enumeration and property queries are on physical devices of this instance.
        let devices = unsafe { instance.raw.enumerate_physical_devices()? };
        let (physical, properties, family) = devices
            .into_iter()
            .filter_map(|physical| {
                let properties = unsafe { instance.raw.get_physical_device_properties(physical) };
                if properties.api_version < vk::API_VERSION_1_1 {
                    return None;
                }
                let families = unsafe {
                    instance
                        .raw
                        .get_physical_device_queue_family_properties(physical)
                };
                let family = families.iter().position(|family| {
                    family.queue_count > 0 && family.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })?;
                Some((physical, properties, family as u32))
            })
            .nth(index)
            .ok_or(Error::NoDevice(index))?;
        let extensions = unsafe {
            instance
                .raw
                .enumerate_device_extension_properties(physical)?
        };
        let names = [ash::khr::portability_subset::NAME.as_ptr()];
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        if extensions.iter().any(|extension| {
            extension.extension_name_as_c_str() == Ok(ash::khr::portability_subset::NAME)
        }) {
            info = info.enabled_extension_names(&names);
        }
        // SAFETY: the selected family supports compute and supplied one queue.
        let raw = unsafe { instance.raw.create_device(physical, &info, None)? };
        let queue = unsafe { raw.get_device_queue(family, 0) };
        let memory = unsafe { instance.raw.get_physical_device_memory_properties(physical) };
        let name = properties.device_name_as_c_str().map_or_else(
            |_| "Unknown Vulkan device".into(),
            |name| name.to_string_lossy().into_owned(),
        );
        Ok(Arc::new(Self {
            raw,
            queue,
            family,
            memory,
            // On a discrete GPU, host-visible device-local heaps can be small
            // and host access can be slower than a dedicated staging copy.
            prefer_shared_memory: matches!(
                properties.device_type,
                vk::PhysicalDeviceType::INTEGRATED_GPU | vk::PhysicalDeviceType::CPU
            ),
            name,
            max_storage_size: properties.limits.max_storage_buffer_range,
            instance: ManuallyDrop::new(instance),
            abandoned: AtomicBool::new(false),
        }))
    }

    fn can_destroy(&self) -> bool {
        !self.abandoned.load(Ordering::Acquire)
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        if self.can_destroy() {
            // SAFETY: all resources own an Arc. Destroy the device before unmapping
            // the Vulkan loader, and only after submissions have completed.
            unsafe {
                self.raw.destroy_device(None);
                ManuallyDrop::drop(&mut self.instance);
            }
        }
    }
}

pub(super) struct Buffer {
    pub(super) core: Arc<Core>,
    raw: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    direct: bool,
    mapping: Mutex<()>,
}

const HOST_COHERENT: Memory =
    Memory::from_raw(Memory::HOST_VISIBLE.as_raw() | Memory::HOST_COHERENT.as_raw());
const CACHED_COHERENT: Memory =
    Memory::from_raw(HOST_COHERENT.as_raw() | Memory::HOST_CACHED.as_raw());

impl Buffer {
    pub(super) fn plane(core: &Arc<Core>, size: u64) -> Result<Self> {
        let preferred = if core.prefer_shared_memory {
            CACHED_COHERENT
        } else {
            Memory::empty()
        };
        Self::new(
            core,
            size,
            Usage::STORAGE_BUFFER | Usage::TRANSFER_SRC | Usage::TRANSFER_DST,
            Memory::DEVICE_LOCAL,
            preferred,
        )
    }

    pub(super) fn scratch(core: &Arc<Core>, size: u64) -> Result<Self> {
        if size > u64::from(core.max_storage_size) {
            return Err(Error::PlaneLimit);
        }
        Self::new(
            core,
            size,
            Usage::STORAGE_BUFFER | Usage::TRANSFER_SRC | Usage::TRANSFER_DST,
            Memory::DEVICE_LOCAL,
            Memory::empty(),
        )
    }

    pub(super) fn words(
        core: &Arc<Core>,
        words: impl ExactSizeIterator<Item = u32>,
    ) -> Result<Self> {
        let mut buffer = Self::new(
            core,
            (words.len() * 4) as u64,
            Usage::STORAGE_BUFFER,
            HOST_COHERENT,
            Memory::empty(),
        )?;
        buffer.write_words(words)?;
        Ok(buffer)
    }

    fn write_words(&mut self, words: impl ExactSizeIterator<Item = u32>) -> Result<()> {
        debug_assert_eq!(self.size, words.len() as u64 * 4);
        self.write(|target| {
            for (slot, word) in target.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *slot = word.to_le_bytes();
            }
        })
    }

    pub(super) fn staging(core: &Arc<Core>, size: u64, readback: bool) -> Result<Self> {
        Self::new(
            core,
            size,
            Usage::TRANSFER_SRC | Usage::TRANSFER_DST,
            HOST_COHERENT,
            if readback {
                Memory::HOST_CACHED
            } else {
                Memory::empty()
            },
        )
    }

    fn new(
        core: &Arc<Core>,
        size: u64,
        usage: Usage,
        required: Memory,
        preferred: Memory,
    ) -> Result<Self> {
        if !core.can_destroy() {
            return Err(Error::CommandPool);
        }
        let mut buffer = Self {
            core: Arc::clone(core),
            raw: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
            direct: false,
            mapping: Mutex::new(()),
        };
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: allocation and bind use the requirements of this buffer.
        unsafe {
            buffer.raw = core.raw.create_buffer(&info, None)?;
            let requirements = core.raw.get_buffer_memory_requirements(buffer.raw);
            let find = |flags| {
                (0..core.memory.memory_type_count).find(|&index| {
                    requirements.memory_type_bits & (1 << index) != 0
                        && core.memory.memory_types[index as usize]
                            .property_flags
                            .contains(flags)
                })
            };
            let memory_type = find(required | preferred)
                .or_else(|| find(required))
                .ok_or(Error::MemoryType(required))?;
            buffer.direct = core.prefer_shared_memory
                && required == Memory::DEVICE_LOCAL
                && core.memory.memory_types[memory_type as usize]
                    .property_flags
                    .contains(CACHED_COHERENT);
            let allocation = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(memory_type);
            buffer.memory = core.raw.allocate_memory(&allocation, None)?;
            core.raw.bind_buffer_memory(buffer.raw, buffer.memory, 0)?;
        }
        Ok(buffer)
    }

    pub(super) fn is_direct(&self) -> bool {
        self.direct
    }

    pub(super) fn write(&mut self, fill: impl FnOnce(&mut [u8])) -> Result<()> {
        let size = self.size as usize;
        let mapping = self.map()?;
        // SAFETY: only coherent host buffers are mapped, before any device reads them.
        // Initialize the bytes before constructing the mutable slice.
        unsafe {
            mapping.ptr.write_bytes(0, size);
            fill(slice::from_raw_parts_mut(mapping.ptr, size));
        }
        Ok(())
    }

    pub(super) fn write_rows(&mut self, source: &[u8], layout: Layout) -> Result<()> {
        if source.len() != layout.packed_size() || self.size != layout.size {
            return Err(Error::InvalidPlane);
        }
        let mapping = self.map()?;
        let pitch = layout.pitch as usize;
        let row_bytes = layout.row_bytes as usize;
        // SAFETY: the mapped buffer holds every row at its padded pitch and
        // cannot overlap the source. No slice is made over uninitialized bytes.
        unsafe {
            if pitch == row_bytes {
                source
                    .as_ptr()
                    .copy_to_nonoverlapping(mapping.ptr, source.len());
            } else {
                for (index, row) in source.chunks_exact(row_bytes).enumerate() {
                    let target = mapping.ptr.add(index * pitch);
                    row.as_ptr().copy_to_nonoverlapping(target, row_bytes);
                    target.add(row_bytes).write_bytes(0, pitch - row_bytes);
                }
            }
        }
        Ok(())
    }

    pub(super) fn read<T>(&self, read: impl FnOnce(&[u8]) -> T) -> Result<T> {
        let size = self.size as usize;
        let mapping = self.map()?;
        // SAFETY: the caller has finished writing this coherent buffer. A
        // published plane is immutable and shader writes are visible to the host.
        Ok(read(unsafe { slice::from_raw_parts(mapping.ptr, size) }))
    }

    fn map(&self) -> Result<Mapping<'_>> {
        if !self.core.can_destroy() {
            return Err(Error::CommandPool);
        }
        let lock = self.mapping.lock().map_err(|_| Error::Mapping)?;
        // SAFETY: callers map coherent allocations. The guard serializes maps
        // and its borrow of the buffer prevents destruction while mapped.
        let ptr = unsafe {
            self.core
                .raw
                .map_memory(self.memory, 0, self.size, vk::MemoryMapFlags::empty())?
        };
        Ok(Mapping {
            buffer: self,
            ptr: ptr.cast(),
            _lock: lock,
        })
    }

    fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo::default()
            .buffer(self.raw)
            .range(self.size)
    }
}

pub(super) struct Readback {
    pub(super) target: Buffer,
    staging: Option<Buffer>,
}

impl Readback {
    pub(super) fn new(core: &Arc<Core>, bytes: u64) -> Result<Self> {
        let target = Buffer::plane(core, bytes)?;
        let staging = if target.is_direct() {
            None
        } else {
            Some(Buffer::staging(core, bytes, true)?)
        };
        Ok(Self { target, staging })
    }

    pub(super) fn finish(&self, batch: &Batch<'_>) {
        if let Some(staging) = &self.staging {
            let device = &batch.pool.core.raw;
            barrier(
                device,
                batch.command,
                Stage::COMPUTE_SHADER | Stage::TRANSFER,
                Access::SHADER_WRITE | Access::TRANSFER_WRITE,
                Stage::TRANSFER,
                Access::TRANSFER_READ,
            );
            copy_buffer(device, batch.command, &self.target, staging);
        }
        batch.host_barrier();
    }

    pub(super) fn read<T>(&self, read: impl FnOnce(&[u8]) -> T) -> Result<T> {
        self.staging.as_ref().unwrap_or(&self.target).read(read)
    }

    pub(super) fn read_words<T>(&self, read: impl FnOnce(&[u32]) -> T) -> Result<T> {
        self.read(|bytes| {
            // SAFETY: readback bytes are initialized and all u32 bit patterns
            // are valid. align_to checks the mapped pointer's alignment.
            let (prefix, words, suffix) = unsafe { bytes.align_to::<u32>() };
            if cfg!(target_endian = "little") && prefix.is_empty() && suffix.is_empty() {
                read(words)
            } else {
                let words = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&word| u32::from_le_bytes(word))
                    .collect::<Vec<_>>();
                read(&words)
            }
        })
    }
}

struct Mapping<'a> {
    buffer: &'a Buffer,
    ptr: *mut u8,
    _lock: MutexGuard<'a, ()>,
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        // SAFETY: each successful map has one matching unmap.
        unsafe { self.buffer.core.raw.unmap_memory(self.buffer.memory) };
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.core.can_destroy() {
            return;
        }
        // SAFETY: submissions using these buffers complete before their borrows end.
        unsafe {
            self.core.raw.destroy_buffer(self.raw, None);
            self.core.raw.free_memory(self.memory, None);
        }
    }
}

struct Commands {
    core: Arc<Core>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    failed: bool,
}

impl Commands {
    fn new(core: &Arc<Core>) -> Result<Self> {
        let mut commands = Self {
            core: Arc::clone(core),
            pool: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            failed: false,
        };
        // SAFETY: the pool belongs to the queue family selected at device creation.
        unsafe {
            commands.pool = core.raw.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(core.family),
                None,
            )?;
            commands.command = core.raw.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(commands.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?[0];
            commands.fence = core
                .raw
                .create_fence(&vk::FenceCreateInfo::default(), None)?;
        }
        Ok(commands)
    }

    fn run(&mut self, record: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<()> {
        if self.failed {
            return Err(Error::CommandPool);
        }
        let device = &self.core.raw;
        // SAFETY: the runtime mutex serializes the queue and command pool. The
        // previous submission completed before resetting, and all resources
        // borrowed by the caller are alive until this wait completes.
        unsafe {
            device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            device.begin_command_buffer(
                self.command,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            record(self.command)?;
            device.end_command_buffer(self.command)?;
            device.reset_fences(&[self.fence])?;
            let commands = [self.command];
            let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
            let completion = match device.queue_submit(self.core.queue, &submit, self.fence) {
                Ok(()) => device.wait_for_fences(&[self.fence], true, u64::MAX),
                Err(error @ vk::Result::ERROR_DEVICE_LOST) => Err(error),
                Err(error) => return Err(error.into()),
            };
            if let Err(error) = completion {
                self.failed = true;
                // A failed host wait may leave work pending. Reap it before
                // the caller can free the submission's buffers.
                match device.queue_wait_idle(self.core.queue) {
                    Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => {}
                    // Completion is unknown. Retain the Vulkan handles rather
                    // than destroying buffers a submission may still read.
                    Err(_) => self.core.abandoned.store(true, Ordering::Release),
                }
                return Err(error.into());
            }
        }
        Ok(())
    }
}

impl Drop for Commands {
    fn drop(&mut self) {
        if !self.core.can_destroy() {
            return;
        }
        // SAFETY: run either finishes the submission or marks a lost device.
        unsafe {
            self.core.raw.destroy_fence(self.fence, None);
            self.core.raw.destroy_command_pool(self.pool, None);
        }
    }
}

pub(super) struct Pipeline {
    core: Arc<Core>,
    descriptors: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    shader: vk::ShaderModule,
    pipeline: vk::Pipeline,
}

impl Pipeline {
    pub(super) fn new(
        core: &Arc<Core>,
        shader: &[u8],
        bindings: u32,
        push_words: u32,
    ) -> Result<Self> {
        let mut map = Self {
            core: Arc::clone(core),
            descriptors: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            shader: vk::ShaderModule::null(),
            pipeline: vk::Pipeline::null(),
        };
        let code = ash::util::read_spv(&mut Cursor::new(shader)).map_err(Error::Shader)?;
        let bindings: Vec<_> = (0..bindings)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push_words * 4)];
        // SAFETY: the caller specifies the interface of the embedded compute shader.
        unsafe {
            map.descriptors = core.raw.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )?;
            map.layout = core.raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[map.descriptors])
                    .push_constant_ranges(&push),
                None,
            )?;
            map.shader = core
                .raw
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(map.shader)
                .name(c"main");
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(map.layout)];
            map.pipeline =
                match core
                    .raw
                    .create_compute_pipelines(vk::PipelineCache::null(), &info, None)
                {
                    Ok(pipelines) => pipelines[0],
                    Err((pipelines, error)) => {
                        for pipeline in pipelines {
                            core.raw.destroy_pipeline(pipeline, None);
                        }
                        return Err(error.into());
                    }
                };
        }
        Ok(map)
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        if !self.core.can_destroy() {
            return;
        }
        // SAFETY: pipeline resources are released after their submissions complete.
        unsafe {
            self.core.raw.destroy_pipeline(self.pipeline, None);
            self.core.raw.destroy_shader_module(self.shader, None);
            self.core.raw.destroy_pipeline_layout(self.layout, None);
            self.core
                .raw
                .destroy_descriptor_set_layout(self.descriptors, None);
        }
    }
}

struct DescriptorPool<'a> {
    core: &'a Core,
    pool: vk::DescriptorPool,
}

impl<'a> DescriptorPool<'a> {
    fn new(core: &'a Core, count: u32) -> Result<Self> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(count * 4)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count)
            .pool_sizes(&sizes);
        // SAFETY: Vulkan copies the pool configuration before this call returns.
        let pool = unsafe { core.raw.create_descriptor_pool(&info, None)? };
        Ok(Self { core, pool })
    }
}

impl Drop for DescriptorPool<'_> {
    fn drop(&mut self) {
        // SAFETY: descriptor sets stay alive through the synchronous submission.
        if self.core.can_destroy() {
            unsafe { self.core.raw.destroy_descriptor_pool(self.pool, None) };
        }
    }
}

pub(super) struct Runtime {
    pub(super) core: Arc<Core>,
    commands: Mutex<Commands>,
    map: Pipeline,
    pub(super) histogram: Pipeline,
    pub(super) deblur: crate::deblur::Pipelines,
    pub(super) color: crate::color::Cache,
}

impl Runtime {
    pub(super) fn new(index: usize) -> Result<Self> {
        let core = Core::new(index)?;
        let commands = Mutex::new(Commands::new(&core)?);
        let map = Pipeline::new(&core, include_bytes!("../shaders/map.spv"), 3, 8)?;
        let histogram = Pipeline::new(&core, include_bytes!("../shaders/histogram.spv"), 2, 10)?;
        let deblur = crate::deblur::Pipelines::new(&core)?;
        Ok(Self {
            core,
            commands,
            map,
            histogram,
            deblur,
            color: crate::color::Cache::default(),
        })
    }

    fn run(&self, record: impl FnOnce(vk::CommandBuffer) -> Result<()>) -> Result<()> {
        self.commands
            .lock()
            .map_err(|_| Error::CommandPool)?
            .run(record)
    }

    pub(super) fn compute(
        &self,
        count: u32,
        record: impl FnOnce(&Batch<'_>) -> Result<()>,
    ) -> Result<()> {
        let pool = DescriptorPool::new(&self.core, count)?;
        self.run(|command| {
            record(&Batch {
                pool: &pool,
                command,
            })
        })
    }

    pub(super) fn copy(&self, input: &Buffer, output: &Buffer, readback: bool) -> Result<()> {
        self.run(|command| {
            let device = &self.core.raw;
            if readback {
                barrier(
                    device,
                    command,
                    Stage::COMPUTE_SHADER | Stage::TRANSFER,
                    Access::SHADER_WRITE | Access::TRANSFER_WRITE,
                    Stage::TRANSFER,
                    Access::TRANSFER_READ,
                );
            }
            copy_buffer(device, command, input, output);
            if readback {
                barrier(
                    device,
                    command,
                    Stage::TRANSFER,
                    Access::TRANSFER_WRITE,
                    Stage::HOST,
                    Access::HOST_READ,
                );
            }
            Ok(())
        })
    }

    /// Initialize an immutable lookup in device-local memory.
    pub(super) fn resident_words(
        &self,
        words: impl ExactSizeIterator<Item = u32>,
    ) -> Result<Buffer> {
        let size = words.len() as u64 * 4;
        let mut buffer = Buffer::plane(&self.core, size)?;
        if buffer.is_direct() {
            buffer.write_words(words)?;
        } else {
            let mut staging = Buffer::staging(&self.core, size, false)?;
            staging.write_words(words)?;
            self.copy(&staging, &buffer, false)?;
        }
        Ok(buffer)
    }

    pub(super) fn map(&self, inputs: &[&Plane], table: &[u32]) -> Result<Vec<Plane>> {
        let lookup = Buffer::words(&self.core, table.iter().copied())?;
        let outputs = inputs
            .iter()
            .map(|input| self.output(input))
            .collect::<Result<Vec<_>>>()?;
        let count = u32::try_from(inputs.len())
            .ok()
            .filter(|&count| count <= u32::MAX / 4)
            .ok_or(Error::InvalidPlane)?;
        self.compute(count, |batch| {
            batch.compute_barrier();
            for (input, output) in inputs.iter().zip(&outputs) {
                let layout = input.layout;
                let grid = Grid::new(layout.width.div_ceil(4) * layout.height);
                batch.dispatch(
                    &self.map,
                    grid,
                    [&input.buffer, &lookup, &output.buffer],
                    [
                        grid.units,
                        grid.stride,
                        layout.width.div_ceil(4),
                        layout.width,
                        layout.pitch,
                        layout.pitch,
                        table.len() as u32,
                        layout.sample_bytes,
                    ],
                )?;
            }
            if outputs.iter().any(|plane| plane.buffer.is_direct()) {
                batch.host_barrier();
            }
            Ok(())
        })?;
        Ok(outputs)
    }

    pub(super) fn output(&self, input: &Plane) -> Result<Plane> {
        Ok(Plane {
            buffer: Buffer::plane(&self.core, input.layout.size)?,
            layout: input.layout,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Grid {
    pub(super) units: u32,
    pub(super) stride: u32,
    groups: u32,
}

impl Grid {
    pub(super) fn new(units: u32) -> Self {
        Self::with_local_size(units, 64)
    }

    pub(super) fn with_local_size(units: u32, local_size: u32) -> Self {
        let groups = units.div_ceil(local_size).min(65_535);
        Self {
            units,
            stride: groups * local_size,
            groups,
        }
    }
}

pub(super) struct Batch<'a> {
    pool: &'a DescriptorPool<'a>,
    command: vk::CommandBuffer,
}

impl Batch<'_> {
    pub(super) fn dispatch<const B: usize, const P: usize>(
        &self,
        pipeline: &Pipeline,
        grid: Grid,
        buffers: [&Buffer; B],
        push: [u32; P],
    ) -> Result<()> {
        let device = &self.pool.core.raw;
        let layouts = [pipeline.descriptors];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.pool.pool)
            .set_layouts(&layouts);
        // SAFETY: the batch owns the pool. Every set is private to one
        // dispatch, and the buffers and pipeline live through the submit.
        unsafe {
            let [set] = device.allocate_descriptor_sets(&info)?[..] else {
                unreachable!("one descriptor set was requested")
            };
            let buffers = buffers.map(Buffer::descriptor);
            let writes = std::array::from_fn::<_, B, _>(|i| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(slice::from_ref(&buffers[i]))
            });
            device.update_descriptor_sets(&writes, &[]);
            let cmd = self.command;
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline.layout,
                0,
                &[set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                pipeline.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push.map(u32::to_le_bytes).as_flattened(),
            );
            device.cmd_dispatch(cmd, grid.groups, 1, 1);
        }
        Ok(())
    }

    pub(super) fn clear(&self, buffer: &Buffer) {
        self.clear_prefix(buffer, buffer.size);
    }

    pub(super) fn clear_prefix(&self, buffer: &Buffer, bytes: u64) {
        debug_assert!(bytes <= buffer.size && bytes.is_multiple_of(4));
        // SAFETY: the buffer belongs to the batch's device and has transfer
        // usage, and the buffer size is a whole number of words.
        unsafe {
            self.pool
                .core
                .raw
                .cmd_fill_buffer(self.command, buffer.raw, 0, bytes, 0);
        }
    }

    pub(super) fn compute_barrier(&self) {
        barrier(
            &self.pool.core.raw,
            self.command,
            Stage::TRANSFER | Stage::COMPUTE_SHADER,
            Access::TRANSFER_WRITE | Access::SHADER_WRITE,
            Stage::COMPUTE_SHADER,
            Access::SHADER_READ | Access::SHADER_WRITE,
        );
    }

    pub(super) fn host_barrier(&self) {
        barrier(
            &self.pool.core.raw,
            self.command,
            Stage::COMPUTE_SHADER | Stage::TRANSFER,
            Access::SHADER_WRITE | Access::TRANSFER_WRITE,
            Stage::HOST,
            Access::HOST_READ,
        );
    }
}

fn barrier(
    device: &ash::Device,
    command: vk::CommandBuffer,
    source: Stage,
    writes: Access,
    destination: Stage,
    access: Access,
) {
    let memory = [vk::MemoryBarrier::default()
        .src_access_mask(writes)
        .dst_access_mask(access)];
    // SAFETY: the caller supplies compatible access masks for a live command buffer.
    unsafe {
        device.cmd_pipeline_barrier(
            command,
            source,
            destination,
            vk::DependencyFlags::empty(),
            &memory,
            &[],
            &[],
        );
    }
}

fn copy_buffer(device: &ash::Device, command: vk::CommandBuffer, input: &Buffer, output: &Buffer) {
    let copy = [vk::BufferCopy::default().size(input.size)];
    // SAFETY: the buffers have equal sizes and the required transfer usage.
    unsafe { device.cmd_copy_buffer(command, input.raw, output.raw, &copy) };
}
