//! WebGPU messages between the content process (front end) and the graphics
//! process (backend).

use crate::content::EventLoopId;
use ipc::{IpcSender, SharedBytes};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wgpu_types::{
    AddressMode, BindGroupLayoutEntry, BufferUsages, ColorTargetState, CompareFunction,
    DepthStencilState, Extent3d, Features, FilterMode, IndexFormat, Limits, MipmapFilterMode,
    MultisampleState, PrimitiveState, SamplerBorderColor, TextureAspect, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDimension, VertexAttribute, VertexStepMode,
};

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
    pub limits: SupportedLimits,
    pub info: AdapterInfoData,
    pub is_fallback_adapter: bool,
}

/// <https://www.w3.org/TR/webgpu/#supported-limits>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SupportedLimits {
    pub limits: Limits,
    pub max_storage_buffers_in_vertex_stage: u32,
    pub max_storage_buffers_in_fragment_stage: u32,
    pub max_storage_textures_in_vertex_stage: u32,
    pub max_storage_textures_in_fragment_stage: u32,
}

impl SupportedLimits {
    pub fn defaults() -> Self {
        let limits = Limits::defaults();
        Self {
            max_storage_buffers_in_vertex_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_buffers_in_fragment_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_textures_in_vertex_stage: limits.max_storage_textures_per_shader_stage,
            max_storage_textures_in_fragment_stage: limits.max_storage_textures_per_shader_stage,
            limits,
        }
    }

    pub fn from_adapter_limits(limits: Limits) -> Self {
        Self {
            max_storage_buffers_in_vertex_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_buffers_in_fragment_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_textures_in_vertex_stage: limits.max_storage_textures_per_shader_stage,
            max_storage_textures_in_fragment_stage: limits.max_storage_textures_per_shader_stage,
            limits,
        }
    }

    pub fn is_alignment_limit(name: &str) -> bool {
        matches!(
            name,
            "minUniformBufferOffsetAlignment" | "minStorageBufferOffsetAlignment"
        )
    }

    pub fn value(&self, name: &str) -> Option<u64> {
        let value = match name {
            "maxTextureDimension1D" => self.limits.max_texture_dimension_1d as u64,
            "maxTextureDimension2D" => self.limits.max_texture_dimension_2d as u64,
            "maxTextureDimension3D" => self.limits.max_texture_dimension_3d as u64,
            "maxTextureArrayLayers" => self.limits.max_texture_array_layers as u64,
            "maxBindGroups" => self.limits.max_bind_groups as u64,
            "maxBindGroupsPlusVertexBuffers" => {
                self.limits.max_bind_groups_plus_vertex_buffers as u64
            }
            "maxBindingsPerBindGroup" => self.limits.max_bindings_per_bind_group as u64,
            "maxDynamicUniformBuffersPerPipelineLayout" => {
                self.limits.max_dynamic_uniform_buffers_per_pipeline_layout as u64
            }
            "maxDynamicStorageBuffersPerPipelineLayout" => {
                self.limits.max_dynamic_storage_buffers_per_pipeline_layout as u64
            }
            "maxSampledTexturesPerShaderStage" => {
                self.limits.max_sampled_textures_per_shader_stage as u64
            }
            "maxSamplersPerShaderStage" => self.limits.max_samplers_per_shader_stage as u64,
            "maxStorageBuffersPerShaderStage" => {
                self.limits.max_storage_buffers_per_shader_stage as u64
            }
            "maxStorageBuffersInVertexStage" => self.max_storage_buffers_in_vertex_stage as u64,
            "maxStorageBuffersInFragmentStage" => self.max_storage_buffers_in_fragment_stage as u64,
            "maxStorageTexturesPerShaderStage" => {
                self.limits.max_storage_textures_per_shader_stage as u64
            }
            "maxStorageTexturesInVertexStage" => self.max_storage_textures_in_vertex_stage as u64,
            "maxStorageTexturesInFragmentStage" => {
                self.max_storage_textures_in_fragment_stage as u64
            }
            "maxUniformBuffersPerShaderStage" => {
                self.limits.max_uniform_buffers_per_shader_stage as u64
            }
            "maxUniformBufferBindingSize" => self.limits.max_uniform_buffer_binding_size,
            "maxStorageBufferBindingSize" => self.limits.max_storage_buffer_binding_size,
            "minUniformBufferOffsetAlignment" => {
                self.limits.min_uniform_buffer_offset_alignment as u64
            }
            "minStorageBufferOffsetAlignment" => {
                self.limits.min_storage_buffer_offset_alignment as u64
            }
            "maxVertexBuffers" => self.limits.max_vertex_buffers as u64,
            "maxBufferSize" => self.limits.max_buffer_size,
            "maxVertexAttributes" => self.limits.max_vertex_attributes as u64,
            "maxVertexBufferArrayStride" => self.limits.max_vertex_buffer_array_stride as u64,
            "maxInterStageShaderVariables" => self.limits.max_inter_stage_shader_variables as u64,
            "maxColorAttachments" => self.limits.max_color_attachments as u64,
            "maxColorAttachmentBytesPerSample" => {
                self.limits.max_color_attachment_bytes_per_sample as u64
            }
            "maxComputeWorkgroupStorageSize" => {
                self.limits.max_compute_workgroup_storage_size as u64
            }
            "maxComputeInvocationsPerWorkgroup" => {
                self.limits.max_compute_invocations_per_workgroup as u64
            }
            "maxComputeWorkgroupSizeX" => self.limits.max_compute_workgroup_size_x as u64,
            "maxComputeWorkgroupSizeY" => self.limits.max_compute_workgroup_size_y as u64,
            "maxComputeWorkgroupSizeZ" => self.limits.max_compute_workgroup_size_z as u64,
            "maxComputeWorkgroupsPerDimension" => {
                self.limits.max_compute_workgroups_per_dimension as u64
            }
            _ => return None,
        };
        Some(value)
    }

    pub fn set_value(&mut self, name: &str, value: u64) -> bool {
        match name {
            "maxTextureDimension1D" => self.limits.max_texture_dimension_1d = value as u32,
            "maxTextureDimension2D" => self.limits.max_texture_dimension_2d = value as u32,
            "maxTextureDimension3D" => self.limits.max_texture_dimension_3d = value as u32,
            "maxTextureArrayLayers" => self.limits.max_texture_array_layers = value as u32,
            "maxBindGroups" => self.limits.max_bind_groups = value as u32,
            "maxBindGroupsPlusVertexBuffers" => {
                self.limits.max_bind_groups_plus_vertex_buffers = value as u32
            }
            "maxBindingsPerBindGroup" => self.limits.max_bindings_per_bind_group = value as u32,
            "maxDynamicUniformBuffersPerPipelineLayout" => {
                self.limits.max_dynamic_uniform_buffers_per_pipeline_layout = value as u32
            }
            "maxDynamicStorageBuffersPerPipelineLayout" => {
                self.limits.max_dynamic_storage_buffers_per_pipeline_layout = value as u32
            }
            "maxSampledTexturesPerShaderStage" => {
                self.limits.max_sampled_textures_per_shader_stage = value as u32
            }
            "maxSamplersPerShaderStage" => self.limits.max_samplers_per_shader_stage = value as u32,
            "maxStorageBuffersPerShaderStage" => {
                self.limits.max_storage_buffers_per_shader_stage = value as u32
            }
            "maxStorageBuffersInVertexStage" => {
                self.max_storage_buffers_in_vertex_stage = value as u32
            }
            "maxStorageBuffersInFragmentStage" => {
                self.max_storage_buffers_in_fragment_stage = value as u32
            }
            "maxStorageTexturesPerShaderStage" => {
                self.limits.max_storage_textures_per_shader_stage = value as u32
            }
            "maxStorageTexturesInVertexStage" => {
                self.max_storage_textures_in_vertex_stage = value as u32
            }
            "maxStorageTexturesInFragmentStage" => {
                self.max_storage_textures_in_fragment_stage = value as u32
            }
            "maxUniformBuffersPerShaderStage" => {
                self.limits.max_uniform_buffers_per_shader_stage = value as u32
            }
            "maxUniformBufferBindingSize" => self.limits.max_uniform_buffer_binding_size = value,
            "maxStorageBufferBindingSize" => self.limits.max_storage_buffer_binding_size = value,
            "minUniformBufferOffsetAlignment" => {
                self.limits.min_uniform_buffer_offset_alignment = value as u32
            }
            "minStorageBufferOffsetAlignment" => {
                self.limits.min_storage_buffer_offset_alignment = value as u32
            }
            "maxVertexBuffers" => self.limits.max_vertex_buffers = value as u32,
            "maxBufferSize" => self.limits.max_buffer_size = value,
            "maxVertexAttributes" => self.limits.max_vertex_attributes = value as u32,
            "maxVertexBufferArrayStride" => {
                self.limits.max_vertex_buffer_array_stride = value as u32
            }
            "maxInterStageShaderVariables" => {
                self.limits.max_inter_stage_shader_variables = value as u32
            }
            "maxColorAttachments" => self.limits.max_color_attachments = value as u32,
            "maxColorAttachmentBytesPerSample" => {
                self.limits.max_color_attachment_bytes_per_sample = value as u32
            }
            "maxComputeWorkgroupStorageSize" => {
                self.limits.max_compute_workgroup_storage_size = value as u32
            }
            "maxComputeInvocationsPerWorkgroup" => {
                self.limits.max_compute_invocations_per_workgroup = value as u32
            }
            "maxComputeWorkgroupSizeX" => self.limits.max_compute_workgroup_size_x = value as u32,
            "maxComputeWorkgroupSizeY" => self.limits.max_compute_workgroup_size_y = value as u32,
            "maxComputeWorkgroupSizeZ" => self.limits.max_compute_workgroup_size_z = value as u32,
            "maxComputeWorkgroupsPerDimension" => {
                self.limits.max_compute_workgroups_per_dimension = value as u32
            }
            _ => return false,
        }
        true
    }

    pub fn apply_requested_limit(&mut self, name: &str, value: u64) -> bool {
        let Some(current) = self.value(name) else {
            return false;
        };
        let better = if Self::is_alignment_limit(name) {
            value < current
        } else {
            value > current
        };
        if better && !self.set_value(name, value) {
            return false;
        }
        true
    }

    pub fn normalize_stage_limits(&mut self, core_features: bool) {
        self.limits.max_storage_buffers_per_shader_stage = self
            .limits
            .max_storage_buffers_per_shader_stage
            .max(self.max_storage_buffers_in_vertex_stage)
            .max(self.max_storage_buffers_in_fragment_stage);
        self.limits.max_storage_textures_per_shader_stage = self
            .limits
            .max_storage_textures_per_shader_stage
            .max(self.max_storage_textures_in_vertex_stage)
            .max(self.max_storage_textures_in_fragment_stage);
        if core_features {
            self.max_storage_buffers_in_vertex_stage =
                self.limits.max_storage_buffers_per_shader_stage;
            self.max_storage_buffers_in_fragment_stage =
                self.limits.max_storage_buffers_per_shader_stage;
            self.max_storage_textures_in_vertex_stage =
                self.limits.max_storage_textures_per_shader_stage;
            self.max_storage_textures_in_fragment_stage =
                self.limits.max_storage_textures_per_shader_stage;
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestedLimit {
    pub name: String,
    pub value: u64,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpudevicedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceDescriptor {
    pub label: String,
    pub required_features: Features,
    pub required_limits: Vec<RequestedLimit>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubufferdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferDescriptor {
    pub label: String,
    pub size: u64,
    pub usage: BufferUsages,
    pub mapped_at_creation: bool,
    pub invalid_usage: bool,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gputexturedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextureDescriptorData {
    pub label: String,
    pub size: Extent3d,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: TextureDimension,
    pub format: TextureFormat,
    pub usage: TextureUsages,
    pub view_formats: Vec<TextureFormat>,
    pub invalid_usage: bool,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gputextureviewdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextureViewDescriptorData {
    pub label: String,
    pub format: Option<TextureFormat>,
    pub dimension: Option<TextureViewDimension>,
    pub usage: Option<TextureUsages>,
    pub aspect: TextureAspect,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpusamplerdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplerDescriptorData {
    pub label: String,
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub mag_filter: FilterMode,
    pub min_filter: FilterMode,
    pub mipmap_filter: MipmapFilterMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub compare: Option<CompareFunction>,
    pub max_anisotropy: u16,
    pub border_color: Option<SamplerBorderColor>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgrouplayoutdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupLayoutDescriptor {
    pub label: String,
    pub entries: Vec<BindGroupLayoutEntry>,
    pub validation_error: Option<String>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpupipelinelayoutdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineLayoutDescriptor {
    pub label: String,
    pub bind_group_layouts: Vec<Option<ObjectId>>,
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
    pub constants: Vec<(String, f64)>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpuvertexbufferlayout>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VertexBufferLayoutData {
    pub array_stride: u64,
    pub step_mode: VertexStepMode,
    pub attributes: Vec<VertexAttribute>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpuvertexstate>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VertexStateData {
    pub module: ObjectId,
    pub entry_point: Option<String>,
    pub constants: Vec<(String, f64)>,
    pub buffers: Vec<VertexBufferLayoutData>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpufragmentstate>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FragmentStateData {
    pub module: ObjectId,
    pub entry_point: Option<String>,
    pub constants: Vec<(String, f64)>,
    pub targets: Vec<Option<ColorTargetState>>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpipelinedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderPipelineDescriptor {
    pub label: String,
    pub layout: Option<ObjectId>,
    pub vertex: VertexStateData,
    pub fragment: Option<FragmentStateData>,
    pub primitive: PrimitiveState,
    pub depth_stencil: Option<DepthStencilState>,
    pub multisample: MultisampleState,
    pub multiview: Option<u32>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgroupentry>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BindGroupResourceDescriptor {
    Buffer {
        buffer: ObjectId,
        offset: u64,
        size: Option<u64>,
    },
    Sampler(ObjectId),
    Texture(ObjectId),
    TextureView(ObjectId),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupEntryDescriptor {
    pub binding: u32,
    pub resource: BindGroupResourceDescriptor,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderLoadOp {
    Load,
    Clear,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RenderStoreOp {
    Store,
    Discard,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpasscolorattachment>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorAttachmentData {
    pub view: ObjectId,
    pub resolve_target: Option<ObjectId>,
    pub depth_slice: Option<u32>,
    pub clear_value: [f64; 4],
    pub load_op: RenderLoadOp,
    pub store_op: RenderStoreOp,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpassdepthstencilattachment>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthStencilAttachmentData {
    pub view: ObjectId,
    pub depth_clear_value: f32,
    pub depth_load_op: Option<RenderLoadOp>,
    pub depth_store_op: Option<RenderStoreOp>,
    pub stencil_clear_value: u32,
    pub stencil_load_op: Option<RenderLoadOp>,
    pub stencil_store_op: Option<RenderStoreOp>,
    pub depth_read_only: bool,
    pub stencil_read_only: bool,
}

/// <https://www.w3.org/TR/webgpu/#enumdef-gpuquerytype>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QueryType {
    Occlusion,
    Timestamp,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpuquerysetdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuerySetDescriptorData {
    pub label: String,
    pub ty: QueryType,
    pub count: u32,
}

/// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-timestampwrites>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderPassTimestampWritesData {
    pub query_set: ObjectId,
    pub beginning_of_pass_write_index: Option<u32>,
    pub end_of_pass_write_index: Option<u32>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpassdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderPassDescriptorData {
    pub label: String,
    pub color_attachments: Vec<Option<ColorAttachmentData>>,
    pub depth_stencil_attachment: Option<DepthStencilAttachmentData>,
    pub occlusion_query_set: Option<ObjectId>,
    pub timestamp_writes: Option<RenderPassTimestampWritesData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RenderOp {
    SetPipeline(ObjectId),
    SetBindGroup {
        index: u32,
        group: Option<ObjectId>,
        offsets: Vec<u32>,
    },
    SetVertexBuffer {
        slot: u32,
        buffer: Option<ObjectId>,
        offset: u64,
        size: Option<u64>,
    },
    SetIndexBuffer {
        buffer: ObjectId,
        format: IndexFormat,
        offset: u64,
        size: Option<u64>,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: ObjectId,
        offset: u64,
    },
    DrawIndexedIndirect {
        buffer: ObjectId,
        offset: u64,
    },
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    },
    SetScissorRect {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    SetBlendConstant([f64; 4]),
    SetStencilReference(u32),
    BeginOcclusionQuery(u32),
    EndOcclusionQuery,
    ExecuteBundle(ObjectId),
}

/// <https://www.w3.org/TR/webgpu/#gpuimagecopybuffer>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexelCopyBufferInfoData {
    pub buffer: ObjectId,
    pub layout: wgpu_types::TexelCopyBufferLayout,
}

/// <https://www.w3.org/TR/webgpu/#gpuimagecopytexture>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TexelCopyTextureInfoData {
    pub texture: ObjectId,
    pub mip_level: u32,
    pub origin: wgpu_types::Origin3d,
    pub aspect: TextureAspect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EncoderOp {
    ComputePass(Vec<ComputeOp>),
    RenderPass {
        descriptor: RenderPassDescriptorData,
        operations: Vec<RenderOp>,
    },
    CopyBufferToBuffer {
        source: ObjectId,
        source_offset: u64,
        destination: ObjectId,
        destination_offset: u64,
        size: u64,
    },
    CopyBufferToTexture {
        source: TexelCopyBufferInfoData,
        destination: TexelCopyTextureInfoData,
        copy_size: Extent3d,
    },
    CopyTextureToBuffer {
        source: TexelCopyTextureInfoData,
        destination: TexelCopyBufferInfoData,
        copy_size: Extent3d,
    },
    CopyTextureToTexture {
        source: TexelCopyTextureInfoData,
        destination: TexelCopyTextureInfoData,
        copy_size: Extent3d,
    },
    ClearBuffer {
        buffer: ObjectId,
        offset: u64,
        size: Option<u64>,
    },
    ResolveQuerySet {
        query_set: ObjectId,
        first_query: u32,
        query_count: u32,
        destination: ObjectId,
        destination_offset: u64,
    },
}

/// <https://www.w3.org/TR/webgpu/#gpucanvasalphamode>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CanvasAlphaMode {
    Opaque,
    Premultiplied,
    Unpremultiplied,
}

/// One canvas presentation in the ``Present`` command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasPresentationData {
    pub canvas_id: crate::content::CanvasId,
    pub texture: ObjectId,
    pub presentation: u64,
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
    CreateTexture {
        device: ObjectId,
        texture: ObjectId,
        descriptor: TextureDescriptorData,
    },
    DestroyTexture {
        texture: ObjectId,
    },
    CreateTextureView {
        device: ObjectId,
        texture: ObjectId,
        view: ObjectId,
        descriptor: TextureViewDescriptorData,
    },
    CreateSampler {
        device: ObjectId,
        sampler: ObjectId,
        descriptor: SamplerDescriptorData,
    },
    CreateBindGroupLayout {
        device: ObjectId,
        layout: ObjectId,
        descriptor: BindGroupLayoutDescriptor,
    },
    CreatePipelineLayout {
        device: ObjectId,
        layout: ObjectId,
        descriptor: PipelineLayoutDescriptor,
    },
    CreateRenderPipeline {
        device: ObjectId,
        pipeline: ObjectId,
        descriptor: Box<RenderPipelineDescriptor>,
    },
    CreateRenderPipelineAsync {
        device: ObjectId,
        pipeline: ObjectId,
        request: RequestId,
        descriptor: Box<RenderPipelineDescriptor>,
    },
    WriteTexture {
        queue: ObjectId,
        destination: TexelCopyTextureInfoData,
        data_shmem_key: usize,
        data_len: usize,
        layout: wgpu_types::TexelCopyBufferLayout,
        size: Extent3d,
    },
    CreateCanvasTexture {
        device: ObjectId,
        texture: ObjectId,
        canvas_id: crate::content::CanvasId,
        descriptor: TextureDescriptorData,
        alpha_mode: CanvasAlphaMode,
    },
    Present {
        presentations: Vec<CanvasPresentationData>,
    },
    CreateQuerySet {
        device: ObjectId,
        query_set: ObjectId,
        descriptor: QuerySetDescriptorData,
    },
    DestroyQuerySet {
        query_set: ObjectId,
    },
    CreateRenderBundle {
        device: ObjectId,
        bundle: ObjectId,
        operations: Vec<RenderOp>,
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
    ReleaseCanvas {
        canvas_id: crate::content::CanvasId,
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

pub type RenderPipelineResult = ComputePipelineResult;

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
        result: Result<Box<SupportedLimits>, DeviceRequestError>,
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
    RenderPipeline {
        request: RequestId,
        result: RenderPipelineResult,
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

/// Parse a WebGPU `GPUTextureFormat` spelling.
pub fn texture_format_by_name(name: &str) -> Option<TextureFormat> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUVertexFormat` spelling.
pub fn vertex_format_by_name(name: &str) -> Option<wgpu_types::VertexFormat> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUCompareFunction` spelling.
pub fn compare_function_by_name(name: &str) -> Option<CompareFunction> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUBlendFactor` spelling.
pub fn blend_factor_by_name(name: &str) -> Option<wgpu_types::BlendFactor> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUBlendOperation` spelling.
pub fn blend_operation_by_name(name: &str) -> Option<wgpu_types::BlendOperation> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUAddressMode` spelling.
pub fn address_mode_by_name(name: &str) -> Option<AddressMode> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUFilterMode` spelling.
pub fn filter_mode_by_name(name: &str) -> Option<FilterMode> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUMipmapFilterMode` spelling.
pub fn mipmap_filter_mode_by_name(name: &str) -> Option<MipmapFilterMode> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUSamplerBorderColor` spelling.
pub fn sampler_border_color_by_name(name: &str) -> Option<SamplerBorderColor> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}
