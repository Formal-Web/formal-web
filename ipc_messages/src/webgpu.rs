//! WebGPU messages between the content process (front end) and the graphics
//! process (backend).

use crate::content::EventLoopId;
use ipc::{IpcSender, SharedBytes};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wgpu_types::{
    AdapterInfo, AddressMode, BindGroupLayoutEntry, BlendFactor, BlendOperation, BufferDescriptor,
    Color, ColorTargetState, CompareFunction, DepthStencilState, DeviceLostReason, Extent3d,
    FeatureLevel, Features, FilterMode, IndexFormat, Limits, LoadOp, MipmapFilterMode,
    MultisampleState, PowerPreference, PrimitiveState, QuerySetDescriptor, SamplerDescriptor,
    StoreOp, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureDescriptor,
    TextureFormat, TextureViewDescriptor, VertexAttribute, VertexFormat, VertexStepMode,
};

/// <https://www.w3.org/TR/webgpu/#gpu-interface>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ClientId {
    /// Identifies the event loop that owns the WebGPU client.
    pub event_loop: EventLoopId,
    /// Distinguishes multiple clients created on the same event loop.
    pub uuid: Uuid,
}

/// Identifies a WebGPU object in the graphics process's object table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ObjectId(pub usize);

/// Identifies an asynchronous WebGPU request awaiting a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RequestId(pub usize);

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurequestadapteroptions>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterOptions {
    /// <https://www.w3.org/TR/webgpu/#dom-gpurequestadapteroptions-featurelevel>
    pub feature_level: Option<FeatureLevel>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurequestadapteroptions-powerpreference>
    pub power_preference: Option<PowerPreference>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurequestadapteroptions-forcefallbackadapter>
    pub force_fallback_adapter: bool,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurequestadapteroptions-xrcompatible>
    pub xr_compatible: bool,
}

/// <https://www.w3.org/TR/webgpu/#gpuadapterinfo>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdapterReply {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-features>
    pub features: Features,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-limits>
    pub limits: Limits,
    /// Information about the adapter backing `GPUAdapter.info` and
    /// `GPUDevice.adapterInfo`.
    pub info: AdapterInfo,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-isfallbackadapter>
    pub is_fallback_adapter: bool,
}
/// One converted GPUBindGroupLayoutEntry together with how many of the
/// optional binding-type members were present in the script descriptor.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupLayoutEntryData {
    /// The converted entry.
    pub entry: BindGroupLayoutEntry,
    /// The number of provided binding-type members.
    pub binding_type_count: u8,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgrouplayoutdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupLayoutDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgrouplayoutdescriptor-entries>
    pub entries: Vec<BindGroupLayoutEntryData>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpupipelinelayoutdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineLayoutDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinelayoutdescriptor-bindgrouplayouts>
    pub bind_group_layouts: Vec<Option<ObjectId>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinelayoutdescriptor-immediatesize>
    pub immediate_size: u32,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpushadermoduledescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderModuleDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpushadermoduledescriptor-code>
    pub code: String,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpucomputepipelinedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputePipelineDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinedescriptorbase-layout>
    pub layout: Option<ObjectId>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-module>
    pub module: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-entrypoint>
    pub entry_point: Option<String>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-constants>
    pub constants: Vec<(String, f64)>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpuvertexbufferlayout>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VertexBufferLayoutData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuvertexbufferlayout-arraystride>
    pub array_stride: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuvertexbufferlayout-stepmode>
    pub step_mode: VertexStepMode,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuvertexbufferlayout-attributes>
    pub attributes: Vec<VertexAttribute>,
    /// The shader locations whose WebGPU format is `snorm10-10-10-2`, which
    /// has no corresponding `wgpu_types::VertexFormat` variant.
    pub snorm_10_10_10_2_locations: Vec<u32>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpuvertexstate>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VertexStateData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-module>
    pub module: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-entrypoint>
    pub entry_point: Option<String>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-constants>
    pub constants: Vec<(String, f64)>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuvertexstate-buffers>
    pub buffers: Vec<Option<VertexBufferLayoutData>>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpufragmentstate>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FragmentStateData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-module>
    pub module: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-entrypoint>
    pub entry_point: Option<String>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuprogrammablestage-constants>
    pub constants: Vec<(String, f64)>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpufragmentstate-targets>
    pub targets: Vec<Option<ColorTargetState>>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpipelinedescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderPipelineDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinedescriptorbase-layout>
    pub layout: Option<ObjectId>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpipelinedescriptor-vertex>
    pub vertex: VertexStateData,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpipelinedescriptor-fragment>
    pub fragment: Option<FragmentStateData>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpipelinedescriptor-primitive>
    pub primitive: PrimitiveState,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpipelinedescriptor-depthstencil>
    pub depth_stencil: Option<DepthStencilState>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpipelinedescriptor-multisample>
    pub multisample: MultisampleState,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgroupentry>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BindGroupResourceDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupentry-resource>
    Buffer {
        /// <https://www.w3.org/TR/webgpu/#dom-gpubufferbinding-buffer>
        buffer: ObjectId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpubufferbinding-offset>
        offset: u64,
        /// <https://www.w3.org/TR/webgpu/#dom-gpubufferbinding-size>
        size: Option<u64>,
    },
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupentry-resource>
    Sampler(ObjectId),
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupentry-resource>
    Texture(ObjectId),
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupentry-resource>
    TextureView(ObjectId),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupEntryDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupentry-binding>
    pub binding: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupentry-resource>
    pub resource: BindGroupResourceDescriptor,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgroupdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupdescriptor-layout>
    pub layout: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgroupdescriptor-entries>
    pub entries: Vec<BindGroupEntryDescriptor>,
}

/// A compute pass command in the wire command batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ComputeOp {
    SetPipeline(ObjectId),
    SetBindGroup {
        /// The bind group index.
        index: u32,
        /// The backend bind group object id.
        group: Option<ObjectId>,
        /// The dynamic byte offsets for the bind group buffer bindings.
        offsets: Vec<u32>,
    },
    Dispatch {
        /// The X component.
        x: u32,
        /// The Y component.
        y: u32,
        /// The Z component.
        z: u32,
    },
    DispatchIndirect {
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The byte offset within the buffer.
        offset: u64,
    },
    SetImmediates {
        /// The byte offset within the immediate data range.
        offset: u32,
        /// The bytes to write.
        data: Vec<u8>,
    },
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpasscolorattachment>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorAttachmentData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-view>
    pub view: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-resolvetarget>
    pub resolve_target: Option<ObjectId>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-depthslice>
    pub depth_slice: Option<u32>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-clearvalue>
    pub clear_value: Color,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-loadop>
    pub load_op: LoadOp<()>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-storeop>
    pub store_op: StoreOp,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpassdepthstencilattachment>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthStencilAttachmentData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-view>
    pub view: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthclearvalue>
    pub depth_clear_value: f32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthloadop>
    pub depth_load_op: Option<LoadOp<()>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthstoreop>
    pub depth_store_op: Option<StoreOp>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilclearvalue>
    pub stencil_clear_value: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilloadop>
    pub stencil_load_op: Option<LoadOp<()>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilstoreop>
    pub stencil_store_op: Option<StoreOp>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthreadonly>
    pub depth_read_only: bool,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilreadonly>
    pub stencil_read_only: bool,
}
/// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-timestampwrites>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderPassTimestampWritesData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasstimestampwrites-queryset>
    pub query_set: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasstimestampwrites-beginningofpasswriteindex>
    pub beginning_of_pass_write_index: Option<u32>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasstimestampwrites-endofpasswriteindex>
    pub end_of_pass_write_index: Option<u32>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpassdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderPassDescriptorData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-colorattachments>
    pub color_attachments: Vec<Option<ColorAttachmentData>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-depthstencilattachment>
    pub depth_stencil_attachment: Option<DepthStencilAttachmentData>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-occlusionqueryset>
    pub occlusion_query_set: Option<ObjectId>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-timestampwrites>
    pub timestamp_writes: Option<RenderPassTimestampWritesData>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdescriptor-maxdrawcount>
    pub max_draw_count: u64,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderbundleencoderdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RenderBundleEncoderDescriptorData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasslayout-colorformats>
    pub color_formats: Vec<Option<TextureFormat>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasslayout-depthstencilformat>
    pub depth_stencil_format: Option<TextureFormat>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasslayout-samplecount>
    pub sample_count: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderbundleencoderdescriptor-depthreadonly>
    pub depth_read_only: bool,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderbundleencoderdescriptor-stencilreadonly>
    pub stencil_read_only: bool,
}

/// A debug-group command on an encoder or pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DebugGroupAction {
    Push,
    Pop,
    Insert,
}

/// A device-timeline action on a GPUCommandEncoder or one of its pass
/// encoders.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CommandEncoderAction {
    BeginComputePass {
        /// The pass encoder's backend object id.
        pass: ObjectId,
        /// The timestamp writes for the pass.
        timestamp_writes: Option<RenderPassTimestampWritesData>,
    },
    EndComputePass {
        /// The pass encoder's backend object id.
        pass: ObjectId,
    },
    ComputeOp {
        /// The pass encoder's backend object id.
        pass: ObjectId,
        /// The compute command.
        op: ComputeOp,
    },
    BeginRenderPass {
        /// The pass encoder's backend object id.
        pass: ObjectId,
        /// The render pass descriptor.
        descriptor: Box<RenderPassDescriptorData>,
    },
    EndRenderPass {
        /// The pass encoder's backend object id.
        pass: ObjectId,
    },
    RenderOp {
        /// The pass encoder's backend object id.
        pass: ObjectId,
        /// The render command.
        op: RenderOp,
    },
    RecordOp(EncoderOp),
    PushDebugGroup,
    PopDebugGroup,
    InsertDebugMarker,
    PassDebugGroup {
        /// The pass encoder's backend object id.
        pass: ObjectId,
        /// The debug-group action.
        action: DebugGroupAction,
    },
}

/// A device-timeline action on a GPURenderBundleEncoder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RenderBundleEncoderAction {
    Record(RenderOp),
    DebugGroup(DebugGroupAction),
}

/// A render pass command in the wire command batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RenderOp {
    SetPipeline(ObjectId),
    SetBindGroup {
        /// The bind group index.
        index: u32,
        /// The backend bind group object id.
        group: Option<ObjectId>,
        /// The dynamic byte offsets for the bind group buffer bindings.
        offsets: Vec<u32>,
    },
    SetVertexBuffer {
        /// The vertex buffer slot.
        slot: u32,
        /// The backend buffer object id.
        buffer: Option<ObjectId>,
        /// The byte offset within the buffer.
        offset: u64,
        /// The byte length of the range.
        size: Option<u64>,
    },
    SetIndexBuffer {
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The index format.
        format: IndexFormat,
        /// The byte offset within the buffer.
        offset: u64,
        /// The byte length of the range.
        size: Option<u64>,
    },
    Draw {
        /// The vertex count.
        vertex_count: u32,
        /// The instance count.
        instance_count: u32,
        /// The first vertex index.
        first_vertex: u32,
        /// The first instance index.
        first_instance: u32,
    },
    DrawIndexed {
        /// The index count.
        index_count: u32,
        /// The instance count.
        instance_count: u32,
        /// The first index.
        first_index: u32,
        /// The base vertex added to each index.
        base_vertex: i32,
        /// The first instance index.
        first_instance: u32,
    },
    DrawIndirect {
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The byte offset within the buffer.
        offset: u64,
    },
    DrawIndexedIndirect {
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The byte offset within the buffer.
        offset: u64,
    },
    SetViewport {
        /// The X component.
        x: f32,
        /// The Y component.
        y: f32,
        /// The width in pixels.
        width: f32,
        /// The height in pixels.
        height: f32,
        /// The minimum depth value.
        min_depth: f32,
        /// The maximum depth value.
        max_depth: f32,
    },
    SetScissorRect {
        /// The X component.
        x: u32,
        /// The Y component.
        y: u32,
        /// The width in pixels.
        width: u32,
        /// The height in pixels.
        height: u32,
    },
    SetBlendConstant([f64; 4]),
    SetStencilReference(u32),
    BeginOcclusionQuery(u32),
    EndOcclusionQuery,
    ExecuteBundle(ObjectId),
    SetImmediates {
        /// The byte offset within the immediate data range.
        offset: u32,
        /// The bytes to write.
        data: Vec<u8>,
    },
}
/// A command-encoder operation in the wire command batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EncoderOp {
    ComputePass {
        /// The compute pass operations.
        operations: Vec<ComputeOp>,
        /// The timestamp query set written by the pass, if any.
        timestamp_query_set: Option<ObjectId>,
    },
    RenderPass {
        /// The descriptor carried by the operation.
        descriptor: RenderPassDescriptorData,
        /// The operations recorded in the pass.
        operations: Vec<RenderOp>,
    },
    CopyBufferToBuffer {
        /// The source object id.
        source: ObjectId,
        /// The source byte offset.
        source_offset: u64,
        /// The destination object id.
        destination: ObjectId,
        /// The destination byte offset.
        destination_offset: u64,
        /// The byte length of the range, or `None` when omitted.
        size: Option<u64>,
    },
    CopyBufferToTexture {
        /// The source object id.
        source: TexelCopyBufferInfo<ObjectId>,
        /// The destination object id.
        destination: TexelCopyTextureInfo<ObjectId>,
        /// The copy extent.
        copy_size: Extent3d,
    },
    CopyTextureToBuffer {
        /// The source object id.
        source: TexelCopyTextureInfo<ObjectId>,
        /// The destination object id.
        destination: TexelCopyBufferInfo<ObjectId>,
        /// The copy extent.
        copy_size: Extent3d,
    },
    CopyTextureToTexture {
        /// The source object id.
        source: TexelCopyTextureInfo<ObjectId>,
        /// The destination object id.
        destination: TexelCopyTextureInfo<ObjectId>,
        /// The copy extent.
        copy_size: Extent3d,
    },
    ClearBuffer {
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The byte offset within the buffer.
        offset: u64,
        /// The byte length of the range.
        size: Option<u64>,
    },
    ResolveQuerySet {
        /// The backend query set object id.
        query_set: ObjectId,
        /// The first query index to resolve.
        first_query: u32,
        /// The number of queries to resolve.
        query_count: u32,
        /// The destination object id.
        destination: ObjectId,
        /// The destination byte offset.
        destination_offset: u64,
    },
}

/// <https://www.w3.org/TR/webgpu/#gpucanvasalphamode>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CanvasAlphaMode {
    /// The canvas alpha mode `opaque`.
    Opaque,
    /// The canvas alpha mode `premultiplied`.
    Premultiplied,
    /// The canvas alpha mode `unpremultiplied`.
    Unpremultiplied,
}

/// One canvas presentation in the `Present` command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CanvasPresentationData {
    /// The canvas whose texture is presented.
    pub canvas_id: crate::content::CanvasId,
    /// The backend canvas texture object id.
    pub texture: ObjectId,
    /// The presentation sequence number identifying this texture.
    pub presentation: u64,
}

/// <https://www.w3.org/TR/webgpu/#enumdef-gpuerrorfilter>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorFilter {
    Validation,
    OutOfMemory,
    Internal,
}

/// Wire classification of the GPUError subtype a backend error becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuErrorKind {
    Validation,
    OutOfMemory,
    Internal,
}

/// <https://www.w3.org/TR/webgpu/#gpuerror>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuErrorData {
    /// The `GPUError` subtype this error becomes.
    pub kind: GpuErrorKind,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuerror-message>
    pub message: String,
}

/// <https://www.w3.org/TR/webgpu/#gpucompilationinfo>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilationMessageData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-message>
    pub message: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-type>
    pub kind: CompilationMessageKind,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-linenum>
    pub line_num: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-linepos>
    pub line_pos: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-offset>
    pub offset: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-length>
    pub length: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompilationMessageKind {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessagetype-error>
    Error,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessagetype-warning>
    Warning,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessagetype-info>
    Info,
}

/// Steps issued to the Device timeline by the content timeline.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DeviceTimeline {
    RequestAdapterInitialisationSteps {
        /// The request id this message answers.
        request: RequestId,
        /// The backend adapter object id.
        adapter: ObjectId,
        /// The `options` field.
        options: AdapterOptions,
    },
    RequestDeviceInitialisationSteps {
        /// The request id this message answers.
        request: RequestId,
        /// The backend adapter object id.
        adapter: ObjectId,
        /// The `device` field.
        device: ObjectId,
        /// The `queue` field.
        queue: ObjectId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
        label: String,
        /// <https://www.w3.org/TR/webgpu/#dom-gpudevicedescriptor-requiredfeatures>
        required_features: Features,
        /// <https://www.w3.org/TR/webgpu/#dom-gpudevicedescriptor-requiredlimits>
        required_limits: Vec<(String, u64)>,
    },
    CreateBufferInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: BufferDescriptor<String>,
    },
    BufferDestroySubsequentSteps {
        /// The backend buffer object id.
        buffer: ObjectId,
    },
    MapAsyncValidationSteps {
        /// The backend device object id.
        device: ObjectId,
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The request id this message answers.
        request: RequestId,
        /// The `mode_flags` field.
        mode_flags: u32,
        /// The byte offset within the buffer.
        offset: u64,
        /// The byte length of the range.
        size: u64,
    },
    BufferUnmapSubsequentSteps {
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The `data_shmem_key` field.
        data_shmem_key: Option<usize>,
        /// The `data_len` field.
        data_len: usize,
    },
    QueueWriteBufferSubsequentSteps {
        /// The `queue` field.
        queue: ObjectId,
        /// The backend buffer object id.
        buffer: ObjectId,
        /// The byte offset within the buffer.
        offset: u64,
        /// The `data_shmem_key` field.
        data_shmem_key: usize,
        /// The `data_len` field.
        data_len: usize,
    },
    CreateShaderModuleInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `module` field.
        module: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: ShaderModuleDescriptor,
    },
    GetCompilationInfoSynchronizationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `module` field.
        module: ObjectId,
        /// The request id this message answers.
        request: RequestId,
    },
    CreateComputePipelineInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `pipeline` field.
        pipeline: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: ComputePipelineDescriptor,
    },
    CreateComputePipelineAsyncInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `pipeline` field.
        pipeline: ObjectId,
        /// The request id this message answers.
        request: RequestId,
        /// The descriptor carried by the operation.
        descriptor: ComputePipelineDescriptor,
    },
    GetBindGroupLayoutInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `pipeline` field.
        pipeline: ObjectId,
        /// The `layout` field.
        layout: ObjectId,
        /// The bind group index.
        index: u32,
    },
    CreateBindGroupInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The backend bind group object id.
        group: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: BindGroupDescriptor,
    },
    CreateCommandEncoderInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The backend command encoder object id.
        encoder: ObjectId,
    },
    CommandEncoderSubsequentSteps {
        /// The backend command encoder object id.
        encoder: ObjectId,
        /// The action to perform.
        action: CommandEncoderAction,
    },
    CommandEncoderFinishSteps {
        /// The `device` field.
        device: ObjectId,
        /// The command buffer object id.
        command_buffer: ObjectId,
        /// The backend command encoder object id.
        encoder: ObjectId,
    },
    QueueSubmitSubsequentSteps {
        /// The `queue` field.
        queue: ObjectId,
        /// The `command_buffers` field.
        command_buffers: Vec<ObjectId>,
    },
    OnSubmittedWorkDoneSynchronizationSteps {
        /// The `queue` field.
        queue: ObjectId,
        /// The request id this message answers.
        request: RequestId,
    },
    PushErrorScopeSubsequentSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `filter` field.
        filter: ErrorFilter,
    },
    PopErrorScopeCheckSteps {
        /// The `device` field.
        device: ObjectId,
        /// The request id this message answers.
        request: RequestId,
    },
    DeviceDestroySubsequentSteps {
        /// The `device` field.
        device: ObjectId,
    },
    MapAsyncEarlyRejectSteps {
        /// The backend device object id.
        device: ObjectId,
    },
    CreateTextureInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `texture` field.
        texture: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    },
    TextureDestroySubsequentSteps {
        /// The `texture` field.
        texture: ObjectId,
    },
    CreateTextureViewInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `texture` field.
        texture: ObjectId,
        /// The `view` field.
        view: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: TextureViewDescriptor<String>,
        /// <https://www.w3.org/TR/webgpu/#dom-gputextureviewdescriptor-swizzle>
        swizzle: String,
    },
    ConfigureCanvasSteps {
        /// The `device` field.
        device: ObjectId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-format>
        format: TextureFormat,
        /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-viewformats>
        view_formats: Vec<TextureFormat>,
        /// The canvas width in pixels.
        width: u32,
        /// The canvas height in pixels.
        height: u32,
    },
    CreateSamplerInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `sampler` field.
        sampler: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: SamplerDescriptor<String>,
    },
    CreateBindGroupLayoutInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `layout` field.
        layout: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: BindGroupLayoutDescriptor,
    },
    CreatePipelineLayoutInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `layout` field.
        layout: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: PipelineLayoutDescriptor,
    },
    CreateRenderPipelineInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `pipeline` field.
        pipeline: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: Box<RenderPipelineDescriptor>,
    },
    CreateRenderPipelineAsyncInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `pipeline` field.
        pipeline: ObjectId,
        /// The request id this message answers.
        request: RequestId,
        /// The descriptor carried by the operation.
        descriptor: Box<RenderPipelineDescriptor>,
    },
    QueueWriteTextureSubsequentSteps {
        /// The `queue` field.
        queue: ObjectId,
        /// The destination object id.
        destination: TexelCopyTextureInfo<ObjectId>,
        /// The `data_shmem_key` field.
        data_shmem_key: usize,
        /// The `data_len` field.
        data_len: usize,
        /// The `layout` field.
        layout: TexelCopyBufferLayout,
        /// The byte length of the range.
        size: Extent3d,
    },
    CreateCanvasTextureInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The `texture` field.
        texture: ObjectId,
        /// The `canvas_id` field.
        canvas_id: crate::content::CanvasId,
        /// The descriptor carried by the operation.
        descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
        /// The `alpha_mode` field.
        alpha_mode: CanvasAlphaMode,
    },
    Present {
        /// The `presentations` field.
        presentations: Vec<CanvasPresentationData>,
    },
    CreateQuerySetInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The backend query set object id.
        query_set: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: QuerySetDescriptor<String>,
    },
    QuerySetDestroySubsequentSteps {
        /// The backend query set object id.
        query_set: ObjectId,
    },
    CreateRenderBundleEncoderInitialisationSteps {
        /// The `device` field.
        device: ObjectId,
        /// The backend render bundle encoder object id.
        encoder: ObjectId,
        /// The descriptor carried by the operation.
        descriptor: RenderBundleEncoderDescriptorData,
    },
    RenderBundleEncoderSubsequentSteps {
        /// The backend render bundle encoder object id.
        encoder: ObjectId,
        /// The action to perform.
        action: RenderBundleEncoderAction,
    },
    FinishRenderBundleFinishSteps {
        /// The `device` field.
        device: ObjectId,
        /// The backend render bundle encoder object id.
        encoder: ObjectId,
        /// The bundle object id.
        bundle: ObjectId,
    },
    SubmitQueues,
    SubmitQueuesForQueue {
        /// The `queue` field.
        queue: ObjectId,
    },
}

/// A command on the content-to-graphics WebGPU channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WebGpuCommand {
    RegisterClient {
        /// The `client` field.
        client: ClientId,
        /// The `reply` field.
        reply: IpcSender<WebGpuReply>,
    },
    ReleaseClient {
        /// The `client` field.
        client: ClientId,
    },
    ReleaseClientsForEventLoop {
        /// The event loop whose clients are released.
        event_loop: EventLoopId,
    },
    ReleaseObjects {
        /// The `client` field.
        client: ClientId,
        /// The `objects` field.
        objects: Vec<ObjectId>,
    },
    ReleaseCanvas {
        /// The `canvas_id` field.
        canvas_id: crate::content::CanvasId,
    },
    DeviceTimeline {
        /// The `client` field.
        client: ClientId,
        /// The `steps` field.
        steps: DeviceTimeline,
    },
}

/// The result of a `GPUBuffer.mapAsync` request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MapResult {
    Mapped { bytes: Option<SharedBytes> },
    Failed { aborted: bool },
}

/// The result of a `GPUDevice.popErrorScope` request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ErrorScopeResult {
    Error(Option<GpuErrorData>),
    OperationError,
}

/// The rejection reason of a `GPUAdapter.requestDevice` request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DeviceRequestError {
    TypeError(String),
    OperationError(String),
}

/// The result of async pipeline creation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ComputePipelineResult {
    Created,
    ValidationError(GpuErrorData),
    Lost,
}

pub type RenderPipelineResult = ComputePipelineResult;

/// Steps issued to a content timeline by the graphics process.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ContentTimelineSteps {
    Adapter {
        /// The request id this message answers.
        request: RequestId,
        /// The backend adapter object id.
        adapter: Option<Box<AdapterReply>>,
    },
    Device {
        /// The request id this message answers.
        request: RequestId,
        /// The `device` field.
        device: ObjectId,
        /// The `queue` field.
        queue: ObjectId,
        /// The `result` field.
        result: Result<Box<Limits>, DeviceRequestError>,
    },
    DeviceLost {
        /// The `device` field.
        device: ObjectId,
        /// The `reason` field.
        reason: DeviceLostReason,
        /// The `message` field.
        message: String,
    },
    Map {
        /// The request id this message answers.
        request: RequestId,
        /// The `result` field.
        result: MapResult,
    },
    WorkDone {
        /// The request id this message answers.
        request: RequestId,
    },
    ErrorScope {
        /// The request id this message answers.
        request: RequestId,
        /// The `result` field.
        result: ErrorScopeResult,
    },
    UncapturedError {
        /// The `device` field.
        device: ObjectId,
        /// The `error` field.
        error: GpuErrorData,
    },
    CompilationInfo {
        /// The request id this message answers.
        request: RequestId,
        /// The `messages` field.
        messages: Vec<CompilationMessageData>,
    },
    ComputePipeline {
        /// The request id this message answers.
        request: RequestId,
        /// The `result` field.
        result: ComputePipelineResult,
    },
    RenderPipeline {
        /// The request id this message answers.
        request: RequestId,
        /// The `result` field.
        result: RenderPipelineResult,
    },
}

/// A WebGPU message from the graphics process to a content client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WebGpuReply {
    /// A global task for a GPUDevice: the graphics process issues content
    /// timeline steps from an operation on `device`.
    /// <https://www.w3.org/TR/webgpu/#abstract-opdef-queue-a-global-task-for-gpudevice>
    GlobalTaskForDevice {
        /// The WebGPU client whose global object was used to create `device`.
        client: ClientId,
        /// The device the task is queued for.
        device: ObjectId,
        /// The content timeline steps the task runs.
        steps: ContentTimelineSteps,
    },
    /// Content timeline steps issued on the content timeline captured by
    /// `GPU.requestAdapter` or `GPUAdapter.requestDevice`, before any device
    /// exists.
    ContentTimeline {
        /// The WebGPU client whose content timeline captured the steps.
        client: ClientId,
        /// The content timeline steps.
        steps: ContentTimelineSteps,
    },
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
pub fn vertex_format_by_name(name: &str) -> Option<VertexFormat> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUCompareFunction` spelling.
pub fn compare_function_by_name(name: &str) -> Option<CompareFunction> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUBlendFactor` spelling.
pub fn blend_factor_by_name(name: &str) -> Option<BlendFactor> {
    serde_json::from_value(serde_json::Value::String(name.to_owned())).ok()
}

/// Parse a WebGPU `GPUBlendOperation` spelling.
pub fn blend_operation_by_name(name: &str) -> Option<BlendOperation> {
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
