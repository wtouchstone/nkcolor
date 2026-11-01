use std::borrow::Cow;
use std::slice;
use std::sync::{Mutex, OnceLock, mpsc};

const OK: i32 = 0;
const INVALID_POINTER: i32 = 1;
const INVALID_ARGUMENT: i32 = 2;
const GPU_UNAVAILABLE: i32 = 4;
const WORKGROUP_SIZE: usize = 256;
const MAX_WORKGROUPS_X: usize = 65_535;

const LUT_SHADER: &str = r#"
struct Params {
    words: u32,
    table_entries: u32,
    row_words: u32,
    _padding: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> tables: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(3) var<uniform> params: Params;

fn source16(index: u32) -> u32 {
    let packed = source[index >> 1u];
    return (packed >> ((index & 1u) * 16u)) & 0xffffu;
}

fn table16(index: u32) -> u32 {
    let packed = tables[index >> 1u];
    return (packed >> ((index & 1u) * 16u)) & 0xffffu;
}

fn lookup_value(index: u32) -> u32 {
    let code = source16(index);
    let channel = index % 3u;
    return table16(channel * params.table_entries + code);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let packed_index = id.y * params.row_words + id.x;
    let first = packed_index * 2u;
    if (first >= params.words) {
        return;
    }
    let low = lookup_value(first);
    var high = 0u;
    if (first + 1u < params.words) {
        high = lookup_value(first + 1u);
    }
    output_words[packed_index] = low | (high << 16u);
}
"#;

const DISPLAY_SHADER: &str = r#"
struct Params {
    words: u32,
    _unused: u32,
    row_words: u32,
    _padding: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> output_words: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;

fn source16(index: u32) -> u32 {
    let packed = source[index >> 1u];
    return (packed >> ((index & 1u) * 16u)) & 0xffffu;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let packed_index = id.y * params.row_words + id.x;
    let first = packed_index * 4u;
    if (first >= params.words) {
        return;
    }
    var packed = 0u;
    for (var offset = 0u; offset < 4u; offset++) {
        if (first + offset < params.words) {
            let value = (source16(first + offset) + 128u) / 257u;
            packed = packed | (value << (offset * 8u));
        }
    }
    output_words[packed_index] = packed;
}
"#;

struct GpuCore {
    device: wgpu::Device,
    queue: wgpu::Queue,
    lut_pipeline: wgpu::ComputePipeline,
    display_pipeline: wgpu::ComputePipeline,
}

static GPU: OnceLock<Result<Mutex<GpuCore>, String>> = OnceLock::new();
static GPU_NAME: OnceLock<String> = OnceLock::new();

fn initialize() -> Result<Mutex<GpuCore>, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|error| error.to_string())?;
    let info = adapter.get_info();
    let name = format!("{} ({:?})", info.name, info.backend);
    let _ = GPU_NAME.set(name.clone());
    let capabilities = adapter.get_downlevel_capabilities();
    if !capabilities
        .flags
        .contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
    {
        return Err(format!("{name} does not support compute shaders"));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("nkcolor compute device"),
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .map_err(|error| error.to_string())?;
    let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nkcolor RGB lookup shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(LUT_SHADER)),
    });
    let lut_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("nkcolor RGB lookup pipeline"),
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let display_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("nkcolor display conversion shader"),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(DISPLAY_SHADER)),
    });
    let display_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("nkcolor display conversion pipeline"),
        layout: None,
        module: &display_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = pollster::block_on(validation_scope.pop()) {
        return Err(format!("{name} rejected the compute shaders: {error}"));
    }
    Ok(Mutex::new(GpuCore {
        device,
        queue,
        lut_pipeline,
        display_pipeline,
    }))
}

fn gpu() -> Result<&'static Mutex<GpuCore>, ()> {
    let initialized = GPU.get_or_init(|| {
        std::panic::catch_unwind(initialize)
            .map_err(|_| "GPU initialization panicked".to_string())?
    });
    initialized.as_ref().map_err(|_| ())
}

fn pack_u16(values: &[u16]) -> Vec<u32> {
    values
        .chunks(2)
        .map(|pair| pair[0] as u32 | (pair.get(1).copied().unwrap_or(0) as u32) << 16)
        .collect()
}

fn bytes_of_u32(values: &[u32]) -> &[u8] {
    unsafe { slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

fn buffer_with_data(
    device: &wgpu::Device,
    label: &'static str,
    data: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: data.len().max(4) as u64,
        usage,
        mapped_at_creation: true,
    });
    {
        let mut mapped = buffer
            .slice(..)
            .get_mapped_range_mut()
            .expect("mapped buffer");
        mapped.slice(..data.len()).copy_from_slice(data);
    }
    buffer.unmap();
    buffer
}

impl GpuCore {
    fn rgb16_lut(
        &mut self,
        source: &[u16],
        output: &mut [u16],
        tables: &[u16],
        table_entries: usize,
    ) -> Result<(), ()> {
        let source_words = pack_u16(source);
        let table_words = pack_u16(tables);
        let packed_output_words = source.len().div_ceil(2);
        let workgroups = packed_output_words.div_ceil(WORKGROUP_SIZE);
        let workgroups_x = workgroups.min(MAX_WORKGROUPS_X);
        let workgroups_y = workgroups.div_ceil(workgroups_x);
        let params = [
            source.len() as u32,
            table_entries as u32,
            (workgroups_x * WORKGROUP_SIZE) as u32,
            0,
        ];

        let source_buffer = buffer_with_data(
            &self.device,
            "nkcolor GPU source",
            bytes_of_u32(&source_words),
            wgpu::BufferUsages::STORAGE,
        );
        let table_buffer = buffer_with_data(
            &self.device,
            "nkcolor GPU tables",
            bytes_of_u32(&table_words),
            wgpu::BufferUsages::STORAGE,
        );
        let parameter_buffer = buffer_with_data(
            &self.device,
            "nkcolor GPU parameters",
            bytes_of_u32(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let output_bytes = (packed_output_words * 4) as u64;
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nkcolor GPU output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nkcolor GPU readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let layout = self.lut_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nkcolor GPU lookup bindings"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: parameter_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nkcolor GPU lookup encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nkcolor GPU lookup pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.lut_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x as u32, workgroups_y as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &read_buffer, 0, output_bytes);
        let submission = self.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = mpsc::channel();
        read_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|_| ())?;
        receiver.recv().map_err(|_| ())?.map_err(|_| ())?;
        {
            let mapped = read_buffer.slice(..).get_mapped_range().map_err(|_| ())?;
            for (index, result) in output.iter_mut().enumerate() {
                let offset = (index / 2) * 4;
                let packed = u32::from_ne_bytes([
                    mapped[offset],
                    mapped[offset + 1],
                    mapped[offset + 2],
                    mapped[offset + 3],
                ]);
                *result = ((packed >> ((index & 1) * 16)) & 0xffff) as u16;
            }
        }
        read_buffer.unmap();
        Ok(())
    }

    fn rgb16_to_rgb8(&mut self, source: &[u16], output: &mut [u8]) -> Result<(), ()> {
        let source_words = pack_u16(source);
        let packed_output_words = source.len().div_ceil(4);
        let workgroups = packed_output_words.div_ceil(WORKGROUP_SIZE);
        let workgroups_x = workgroups.min(MAX_WORKGROUPS_X);
        let workgroups_y = workgroups.div_ceil(workgroups_x);
        let params = [
            source.len() as u32,
            0,
            (workgroups_x * WORKGROUP_SIZE) as u32,
            0,
        ];
        let source_buffer = buffer_with_data(
            &self.device,
            "nkcolor GPU display source",
            bytes_of_u32(&source_words),
            wgpu::BufferUsages::STORAGE,
        );
        let parameter_buffer = buffer_with_data(
            &self.device,
            "nkcolor GPU display parameters",
            bytes_of_u32(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let output_bytes = (packed_output_words * 4) as u64;
        let output_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nkcolor GPU display output"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nkcolor GPU display readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let layout = self.display_pipeline.get_bind_group_layout(0);
        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nkcolor GPU display bindings"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: source_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: output_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: parameter_buffer.as_entire_binding(),
                },
            ],
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("nkcolor GPU display encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("nkcolor GPU display pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.display_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(workgroups_x as u32, workgroups_y as u32, 1);
        }
        encoder.copy_buffer_to_buffer(&output_buffer, 0, &read_buffer, 0, output_bytes);
        let submission = self.queue.submit(Some(encoder.finish()));
        let (sender, receiver) = mpsc::channel();
        read_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|_| ())?;
        receiver.recv().map_err(|_| ())?.map_err(|_| ())?;
        {
            let mapped = read_buffer.slice(..).get_mapped_range().map_err(|_| ())?;
            output.copy_from_slice(&mapped[..source.len()]);
        }
        read_buffer.unmap();
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nkcolor_gpu_available() -> i32 {
    i32::from(gpu().is_ok())
}

/// Copy the selected GPU name into a UTF-8 byte buffer.
///
/// # Safety
///
/// A non-null `output` must address at least `capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_gpu_name(output: *mut u8, capacity: usize) -> usize {
    let _ = gpu();
    let Some(name) = GPU_NAME.get() else {
        return 0;
    };
    let bytes = name.as_bytes();
    if output.is_null() || capacity == 0 {
        return bytes.len();
    }
    let count = bytes.len().min(capacity.saturating_sub(1));
    let destination = unsafe { slice::from_raw_parts_mut(output, capacity) };
    destination[..count].copy_from_slice(&bytes[..count]);
    destination[count] = 0;
    count
}

/// Apply three RGB16 lookup tables with the selected compute adapter.
///
/// # Safety
///
/// The image pointers must each address `pixels * 3` words. `tables` must
/// address `table_entries * 3` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_gpu_rgb16_lut(
    source: *const u16,
    output: *mut u16,
    pixels: usize,
    tables: *const u16,
    table_entries: usize,
) -> i32 {
    if source.is_null() || output.is_null() || tables.is_null() {
        return INVALID_POINTER;
    }
    if pixels == 0 || table_entries == 0 || table_entries > 65_536 {
        return INVALID_ARGUMENT;
    }
    let Some(words) = pixels.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let Some(table_words) = table_entries.checked_mul(3) else {
        return INVALID_ARGUMENT;
    };
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let tables = unsafe { slice::from_raw_parts(tables, table_words) };
    if source.iter().any(|code| *code as usize >= table_entries) {
        return INVALID_ARGUMENT;
    }
    let Ok(gpu) = gpu() else {
        return GPU_UNAVAILABLE;
    };
    let Ok(mut gpu) = gpu.lock() else {
        return GPU_UNAVAILABLE;
    };
    match gpu.rgb16_lut(source, output, tables, table_entries) {
        Ok(()) => OK,
        Err(()) => GPU_UNAVAILABLE,
    }
}

/// Convert RGB16 display values to RGB8 with the selected compute adapter.
///
/// # Safety
///
/// `source` and `output` must each address at least `words` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nkcolor_gpu_rgb16_to_rgb8(
    source: *const u16,
    output: *mut u8,
    words: usize,
) -> i32 {
    if source.is_null() || output.is_null() {
        return INVALID_POINTER;
    }
    if words == 0 {
        return INVALID_ARGUMENT;
    }
    let source = unsafe { slice::from_raw_parts(source, words) };
    let output = unsafe { slice::from_raw_parts_mut(output, words) };
    let Ok(gpu) = gpu() else {
        return GPU_UNAVAILABLE;
    };
    let Ok(mut gpu) = gpu.lock() else {
        return GPU_UNAVAILABLE;
    };
    match gpu.rgb16_to_rgb8(source, output) {
        Ok(()) => OK,
        Err(()) => GPU_UNAVAILABLE,
    }
}
