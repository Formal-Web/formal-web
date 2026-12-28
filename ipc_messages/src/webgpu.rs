//! WebGPU messages between the content process (front end) and the graphics
//! process (backend).

use crate::content::EventLoopId;
use ipc::{IpcSender, SharedBytes};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wgpu_types::{BufferUsages, Features, Limits};

/// <https://www.w3.org/TR/webgpu/#gpu-interface>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClientId {
    pub event_loop: EventLoopId,
    pub uuid: Uuid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObjectId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RequestId(pub usize);

/// <https://www.w3.org/TR/webgpu/#enumdef-gpupowerpreference>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PowerPreference {
    LowPower,
    HighPerformance,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurequestadapteroptions>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterOptions {
    pub feature_level: String,
    pub power_preference: Option<PowerPreference>,
    pub force_fallback_adapter: bool,
    pub xr_compatible: bool,
}

/// <https://www.w3.org/TR/webgpu/#gpuadapterinfo>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterInfoData {
    pub vendor: String,
    pub architecture: String,
    pub device: String,
    pub description: String,
    pub subgroup_min_size: u32,
    pub subgroup_max_size: u32,
    pub is_fallback_adapter: bool,
}

/// <https://www.w3.org/TR/webgpu/#gpuadapter>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterReply {
    pub features: Features,
    pub limits: Limits,
    pub info: AdapterInfoData,
    pub is_fallback_adapter: bool,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpudevicedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceDescriptor {
    pub label: String,
    pub required_features: Features,
    pub required_limits: Limits,
    pub invalid_required_limits: bool,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubufferdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferDescriptor {
    pub label: String,
    pub size: u64,
    pub usage: BufferUsages,
    pub mapped_at_creation: bool,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpushadermoduledescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderModuleDescriptor {
    pub label: String,
    pub code: String,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpucomputepipelinedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputePipelineDescriptor {
    pub label: String,
    pub layout: Option<ObjectId>,
    pub module: ObjectId,
    pub entry_point: Option<String>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgroupentry>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupEntryDescriptor {
    pub binding: u32,
    pub buffer: ObjectId,
    pub offset: u64,
    pub size: Option<u64>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgroupdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupDescriptor {
    pub label: String,
    pub layout: ObjectId,
    pub entries: Vec<BindGroupEntryDescriptor>,
}

/// <https://www.w3.org/TR/webgpu/#enumdef-gpubuffermapmode>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BufferMapMode {
    Read,
    Write,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ComputeOp {
    SetPipeline(ObjectId),
    SetBindGroup {
        index: u32,
        group: Option<ObjectId>,
        offsets: Vec<u32>,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        buffer: ObjectId,
        offset: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EncoderOp {
    ComputePass(Vec<ComputeOp>),
    CopyBufferToBuffer {
        source: ObjectId,
        source_offset: u64,
        destination: ObjectId,
        destination_offset: u64,
        size: u64,
    },
}

/// <https://www.w3.org/TR/webgpu/#enumdef-gpuerrorfilter>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorFilter {
    Validation,
    OutOfMemory,
    Internal,
}

/// <https://www.w3.org/TR/webgpu/#gpuvalidationerror>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuErrorKind {
    Validation,
    OutOfMemory,
    Internal,
}

/// <https://www.w3.org/TR/webgpu/#gpu-error>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuErrorData {
    pub kind: GpuErrorKind,
    pub message: String,
}

/// <https://www.w3.org/TR/webgpu/#enumdef-gpudevice-lost-reason>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceLostReason {
    Unknown,
    Destroyed,
}

/// <https://www.w3.org/TR/webgpu/#gpucompilationinfo>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilationMessageData {
    pub message: String,
    pub kind: CompilationMessageKind,
    pub line_num: u64,
    pub line_pos: u64,
    pub offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompilationMessageKind {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Call {
    RequestAdapter {
        request: RequestId,
        adapter: ObjectId,
        options: AdapterOptions,
    },
    RequestDevice {
        request: RequestId,
        adapter: ObjectId,
        device: ObjectId,
        queue: ObjectId,
        descriptor: Box<DeviceDescriptor>,
    },
    CreateBuffer {
        device: ObjectId,
        buffer: ObjectId,
        descriptor: BufferDescriptor,
    },
    DestroyBuffer {
        buffer: ObjectId,
    },
    MapAsync {
        buffer: ObjectId,
        request: RequestId,
        mode_flags: u32,
        offset: u64,
        size: u64,
    },
    Unmap {
        buffer: ObjectId,
        data_shmem_key: Option<usize>,
        data_len: usize,
    },
    WriteBuffer {
        queue: ObjectId,
        buffer: ObjectId,
        offset: u64,
        data_shmem_key: usize,
        data_len: usize,
    },
    CreateShaderModule {
        device: ObjectId,
        module: ObjectId,
        descriptor: ShaderModuleDescriptor,
    },
    GetCompilationInfo {
        module: ObjectId,
        request: RequestId,
    },
    CreateComputePipeline {
        device: ObjectId,
        pipeline: ObjectId,
        descriptor: ComputePipelineDescriptor,
    },
    CreateComputePipelineAsync {
        device: ObjectId,
        pipeline: ObjectId,
        request: RequestId,
        descriptor: ComputePipelineDescriptor,
    },
    GetBindGroupLayout {
        device: ObjectId,
        pipeline: ObjectId,
        layout: ObjectId,
        index: u32,
    },
    CreateBindGroup {
        device: ObjectId,
        group: ObjectId,
        descriptor: BindGroupDescriptor,
    },
    Finish {
        device: ObjectId,
        command_buffer: ObjectId,
        operations: Vec<EncoderOp>,
    },
    Submit {
        queue: ObjectId,
        command_buffers: Vec<ObjectId>,
    },
    OnSubmittedWorkDone {
        queue: ObjectId,
        request: RequestId,
    },
    PushErrorScope {
        device: ObjectId,
        filter: ErrorFilter,
    },
    PopErrorScope {
        device: ObjectId,
        request: RequestId,
    },
    DestroyDevice {
        device: ObjectId,
    },
    ReportValidationError {
        device: ObjectId,
        message: String,
    },
    Flush,
    FlushQueue {
        queue: ObjectId,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WebGpuCommand {
    RegisterClient {
        client: ClientId,
        reply: IpcSender<WebGpuReply>,
    },
    ReleaseClient {
        client: ClientId,
    },
    ReleaseObjects {
        client: ClientId,
        objects: Vec<ObjectId>,
    },
    Call {
        client: ClientId,
        call: Call,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MapResult {
    Mapped { bytes: Option<SharedBytes> },
    Failed { aborted: bool },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ErrorScopeResult {
    Error(Option<GpuErrorData>),
    OperationError,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DeviceRequestError {
    TypeError(String),
    OperationError(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ComputePipelineResult {
    Created,
    ValidationError(GpuErrorData),
    Lost,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WebGpuReplyBody {
    Adapter {
        request: RequestId,
        adapter: Option<Box<AdapterReply>>,
    },
    Device {
        request: RequestId,
        device: ObjectId,
        queue: ObjectId,
        result: Result<(), DeviceRequestError>,
    },
    DeviceLost {
        device: ObjectId,
        reason: DeviceLostReason,
        message: String,
    },
    Map {
        request: RequestId,
        result: MapResult,
    },
    WorkDone {
        request: RequestId,
    },
    ErrorScope {
        request: RequestId,
        result: ErrorScopeResult,
    },
    UncapturedError {
        device: ObjectId,
        error: GpuErrorData,
    },
    CompilationInfo {
        request: RequestId,
        messages: Vec<CompilationMessageData>,
    },
    ComputePipeline {
        request: RequestId,
        result: ComputePipelineResult,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebGpuReply {
    pub client: ClientId,
    pub body: WebGpuReplyBody,
}

/// Map a WebGPU feature name to the wgpu feature bit.
pub fn feature_by_name(name: &str) -> Option<Features> {
    Some(match name {
        "depth-clip-control" => Features::DEPTH_CLIP_CONTROL,
        "depth32float-stencil8" => Features::DEPTH32FLOAT_STENCIL8,
        "texture-compression-bc" => Features::TEXTURE_COMPRESSION_BC,
        "texture-compression-bc-sliced-3d" => Features::TEXTURE_COMPRESSION_BC_SLICED_3D,
        "texture-compression-etc2" => Features::TEXTURE_COMPRESSION_ETC2,
        "texture-compression-astc" => Features::TEXTURE_COMPRESSION_ASTC,
        "texture-compression-astc-sliced-3d" => Features::TEXTURE_COMPRESSION_ASTC_SLICED_3D,
        "timestamp-query" => Features::TIMESTAMP_QUERY,
        "indirect-first-instance" => Features::INDIRECT_FIRST_INSTANCE,
        "shader-f16" => Features::SHADER_F16,
        "rg11b10ufloat-renderable" => Features::RG11B10UFLOAT_RENDERABLE,
        "bgra8unorm-storage" => Features::BGRA8UNORM_STORAGE,
        "float32-filterable" => Features::FLOAT32_FILTERABLE,
        "float32-blendable" => Features::FLOAT32_BLENDABLE,
        "dual-source-blending" => Features::DUAL_SOURCE_BLENDING,
        "clip-distances" => Features::CLIP_DISTANCES,
        "primitive-index" => Features::PRIMITIVE_INDEX,
        "subgroups" => Features::SUBGROUP,
        _ => return None,
    })
}

/// The WebGPU feature names whose bit is set in `features`.
pub fn feature_names(features: Features) -> Vec<String> {
    const NAMES: &[&str] = &[
        "depth-clip-control",
        "depth32float-stencil8",
        "texture-compression-bc",
        "texture-compression-bc-sliced-3d",
        "texture-compression-etc2",
        "texture-compression-astc",
        "texture-compression-astc-sliced-3d",
        "timestamp-query",
        "indirect-first-instance",
        "shader-f16",
        "rg11b10ufloat-renderable",
        "bgra8unorm-storage",
        "float32-filterable",
        "float32-blendable",
        "dual-source-blending",
        "clip-distances",
        "primitive-index",
        "subgroups",
    ];
    NAMES
        .iter()
        .filter(|name| feature_by_name(name).is_some_and(|bit| features.contains(bit)))
        .map(|name| (*name).to_owned())
        .collect()
}

/// The WebGPU-defined limit names and their values in `limits`.
pub fn limit_values(limits: &Limits) -> Vec<(&'static str, u64)> {
    vec![
        (
            "maxTextureDimension1D",
            limits.max_texture_dimension_1d as u64,
        ),
        (
            "maxTextureDimension2D",
            limits.max_texture_dimension_2d as u64,
        ),
        (
            "maxTextureDimension3D",
            limits.max_texture_dimension_3d as u64,
        ),
        (
            "maxTextureArrayLayers",
            limits.max_texture_array_layers as u64,
        ),
        ("maxBindGroups", limits.max_bind_groups as u64),
        (
            "maxBindGroupsPlusVertexBuffers",
            limits.max_bind_groups_plus_vertex_buffers as u64,
        ),
        (
            "maxBindingsPerBindGroup",
            limits.max_bindings_per_bind_group as u64,
        ),
        (
            "maxDynamicUniformBuffersPerPipelineLayout",
            limits.max_dynamic_uniform_buffers_per_pipeline_layout as u64,
        ),
        (
            "maxDynamicStorageBuffersPerPipelineLayout",
            limits.max_dynamic_storage_buffers_per_pipeline_layout as u64,
        ),
        (
            "maxSampledTexturesPerShaderStage",
            limits.max_sampled_textures_per_shader_stage as u64,
        ),
        (
            "maxSamplersPerShaderStage",
            limits.max_samplers_per_shader_stage as u64,
        ),
        (
            "maxStorageBuffersPerShaderStage",
            limits.max_storage_buffers_per_shader_stage as u64,
        ),
        (
            "maxStorageTexturesPerShaderStage",
            limits.max_storage_textures_per_shader_stage as u64,
        ),
        (
            "maxUniformBuffersPerShaderStage",
            limits.max_uniform_buffers_per_shader_stage as u64,
        ),
        (
            "maxUniformBufferBindingSize",
            limits.max_uniform_buffer_binding_size,
        ),
        (
            "maxStorageBufferBindingSize",
            limits.max_storage_buffer_binding_size,
        ),
        (
            "minUniformBufferOffsetAlignment",
            limits.min_uniform_buffer_offset_alignment as u64,
        ),
        (
            "minStorageBufferOffsetAlignment",
            limits.min_storage_buffer_offset_alignment as u64,
        ),
        ("maxVertexBuffers", limits.max_vertex_buffers as u64),
        ("maxBufferSize", limits.max_buffer_size),
        ("maxVertexAttributes", limits.max_vertex_attributes as u64),
        (
            "maxVertexBufferArrayStride",
            limits.max_vertex_buffer_array_stride as u64,
        ),
        (
            "maxInterStageShaderVariables",
            limits.max_inter_stage_shader_variables as u64,
        ),
        ("maxColorAttachments", limits.max_color_attachments as u64),
        (
            "maxColorAttachmentBytesPerSample",
            limits.max_color_attachment_bytes_per_sample as u64,
        ),
        (
            "maxComputeWorkgroupStorageSize",
            limits.max_compute_workgroup_storage_size as u64,
        ),
        (
            "maxComputeInvocationsPerWorkgroup",
            limits.max_compute_invocations_per_workgroup as u64,
        ),
        (
            "maxComputeWorkgroupSizeX",
            limits.max_compute_workgroup_size_x as u64,
        ),
        (
            "maxComputeWorkgroupSizeY",
            limits.max_compute_workgroup_size_y as u64,
        ),
        (
            "maxComputeWorkgroupSizeZ",
            limits.max_compute_workgroup_size_z as u64,
        ),
        (
            "maxComputeWorkgroupsPerDimension",
            limits.max_compute_workgroups_per_dimension as u64,
        ),
    ]
}

/// Read one WebGPU-defined limit value by name.
pub fn get_limit(limits: &Limits, name: &str) -> Option<u64> {
    limit_values(limits)
        .into_iter()
        .find(|(candidate, _)| *candidate == name)
        .map(|(_, value)| value)
}

/// Set one WebGPU-defined limit value by name; returns false for an unknown
/// name.
pub fn set_limit(limits: &mut Limits, name: &str, value: u64) -> bool {
    match name {
        "maxTextureDimension1D" => limits.max_texture_dimension_1d = value as u32,
        "maxTextureDimension2D" => limits.max_texture_dimension_2d = value as u32,
        "maxTextureDimension3D" => limits.max_texture_dimension_3d = value as u32,
        "maxTextureArrayLayers" => limits.max_texture_array_layers = value as u32,
        "maxBindGroups" => limits.max_bind_groups = value as u32,
        "maxBindGroupsPlusVertexBuffers" => {
            limits.max_bind_groups_plus_vertex_buffers = value as u32
        }
        "maxBindingsPerBindGroup" => limits.max_bindings_per_bind_group = value as u32,
        "maxDynamicUniformBuffersPerPipelineLayout" => {
            limits.max_dynamic_uniform_buffers_per_pipeline_layout = value as u32
        }
        "maxDynamicStorageBuffersPerPipelineLayout" => {
            limits.max_dynamic_storage_buffers_per_pipeline_layout = value as u32
        }
        "maxSampledTexturesPerShaderStage" => {
            limits.max_sampled_textures_per_shader_stage = value as u32
        }
        "maxSamplersPerShaderStage" => limits.max_samplers_per_shader_stage = value as u32,
        "maxStorageBuffersPerShaderStage" => {
            limits.max_storage_buffers_per_shader_stage = value as u32
        }
        "maxStorageTexturesPerShaderStage" => {
            limits.max_storage_textures_per_shader_stage = value as u32
        }
        "maxUniformBuffersPerShaderStage" => {
            limits.max_uniform_buffers_per_shader_stage = value as u32
        }
        "maxUniformBufferBindingSize" => limits.max_uniform_buffer_binding_size = value,
        "maxStorageBufferBindingSize" => limits.max_storage_buffer_binding_size = value,
        "minUniformBufferOffsetAlignment" => {
            limits.min_uniform_buffer_offset_alignment = value as u32
        }
        "minStorageBufferOffsetAlignment" => {
            limits.min_storage_buffer_offset_alignment = value as u32
        }
        "maxVertexBuffers" => limits.max_vertex_buffers = value as u32,
        "maxBufferSize" => limits.max_buffer_size = value,
        "maxVertexAttributes" => limits.max_vertex_attributes = value as u32,
        "maxVertexBufferArrayStride" => limits.max_vertex_buffer_array_stride = value as u32,
        "maxInterStageShaderVariables" => limits.max_inter_stage_shader_variables = value as u32,
        "maxColorAttachments" => limits.max_color_attachments = value as u32,
        "maxColorAttachmentBytesPerSample" => {
            limits.max_color_attachment_bytes_per_sample = value as u32
        }
        "maxComputeWorkgroupStorageSize" => {
            limits.max_compute_workgroup_storage_size = value as u32
        }
        "maxComputeInvocationsPerWorkgroup" => {
            limits.max_compute_invocations_per_workgroup = value as u32
        }
        "maxComputeWorkgroupSizeX" => limits.max_compute_workgroup_size_x = value as u32,
        "maxComputeWorkgroupSizeY" => limits.max_compute_workgroup_size_y = value as u32,
        "maxComputeWorkgroupSizeZ" => limits.max_compute_workgroup_size_z = value as u32,
        "maxComputeWorkgroupsPerDimension" => {
            limits.max_compute_workgroups_per_dimension = value as u32
        }
        _ => return false,
    }
    true
}
