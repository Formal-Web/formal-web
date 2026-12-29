//! WebGPU messages between the content process (front end) and the graphics
//! process (backend).

use crate::content::EventLoopId;
use ipc::{IpcSender, SharedBytes};
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use wgpu_types::{
    AdapterInfo, AddressMode, BindGroupLayoutEntry, BufferDescriptor, ColorTargetState,
    CompareFunction, DepthStencilState, DeviceDescriptor as WgpuDeviceDescriptor, Extent3d,
    Features, FilterMode, IndexFormat, Limits, MipmapFilterMode, MultisampleState, PrimitiveState,
    QuerySetDescriptor, SamplerDescriptor, TexelCopyBufferInfo, TexelCopyTextureInfo,
    TextureDescriptor, TextureFormat, TextureViewDescriptor, VertexAttribute, VertexStepMode,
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
    /// <https://www.w3.org/TR/webgpu/#dom-gpurequestadapteroptions-featurelevel>
    pub feature_level: String,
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
    pub features: Features,
    pub limits: Limits,
    pub info: AdapterInfo,
    pub is_fallback_adapter: bool,
}
/// <https://www.w3.org/TR/webgpu/#dictdef-gpubindgrouplayoutdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BindGroupLayoutDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubindgrouplayoutdescriptor-entries>
    pub entries: Vec<BindGroupLayoutEntry>,
    pub validation_error: Option<String>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpupipelinelayoutdescriptor>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineLayoutDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinelayoutdescriptor-bindgrouplayouts>
    pub bind_group_layouts: Vec<Option<ObjectId>>,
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
    pub buffers: Vec<VertexBufferLayoutData>,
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

/// Wire encoding of the GPUMapMode flags for a mapped buffer.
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
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-view>
    pub view: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-resolvetarget>
    pub resolve_target: Option<ObjectId>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-depthslice>
    pub depth_slice: Option<u32>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-clearvalue>
    pub clear_value: [f64; 4],
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-loadop>
    pub load_op: RenderLoadOp,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpasscolorattachment-storeop>
    pub store_op: RenderStoreOp,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpurenderpassdepthstencilattachment>
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DepthStencilAttachmentData {
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-view>
    pub view: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthclearvalue>
    pub depth_clear_value: f32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthloadop>
    pub depth_load_op: Option<RenderLoadOp>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-depthstoreop>
    pub depth_store_op: Option<RenderStoreOp>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilclearvalue>
    pub stencil_clear_value: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilloadop>
    pub stencil_load_op: Option<RenderLoadOp>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassdepthstencilattachment-stencilstoreop>
    pub stencil_store_op: Option<RenderStoreOp>,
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
        source: TexelCopyBufferInfo<ObjectId>,
        destination: TexelCopyTextureInfo<ObjectId>,
        copy_size: Extent3d,
    },
    CopyTextureToBuffer {
        source: TexelCopyTextureInfo<ObjectId>,
        destination: TexelCopyBufferInfo<ObjectId>,
        copy_size: Extent3d,
    },
    CopyTextureToTexture {
        source: TexelCopyTextureInfo<ObjectId>,
        destination: TexelCopyTextureInfo<ObjectId>,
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
    pub kind: GpuErrorKind,
    pub message: String,
}

/// <https://www.w3.org/TR/webgpu/#enumdef-gpudevicelostreason>
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceLostReason {
    Unknown,
    Destroyed,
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
        descriptor: Box<WgpuDeviceDescriptor<String>>,
    },
    CreateBuffer {
        device: ObjectId,
        buffer: ObjectId,
        descriptor: BufferDescriptor<String>,
        invalid_usage: bool,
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
        descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
        invalid_usage: bool,
    },
    DestroyTexture {
        texture: ObjectId,
    },
    CreateTextureView {
        device: ObjectId,
        texture: ObjectId,
        view: ObjectId,
        descriptor: TextureViewDescriptor<String>,
    },
    CreateSampler {
        device: ObjectId,
        sampler: ObjectId,
        descriptor: SamplerDescriptor<String>,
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
        destination: TexelCopyTextureInfo<ObjectId>,
        data_shmem_key: usize,
        data_len: usize,
        layout: wgpu_types::TexelCopyBufferLayout,
        size: Extent3d,
    },
    CreateCanvasTexture {
        device: ObjectId,
        texture: ObjectId,
        canvas_id: crate::content::CanvasId,
        descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
        alpha_mode: CanvasAlphaMode,
    },
    Present {
        presentations: Vec<CanvasPresentationData>,
    },
    CreateQuerySet {
        device: ObjectId,
        query_set: ObjectId,
        descriptor: QuerySetDescriptor<String>,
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
        result: Result<Box<Limits>, DeviceRequestError>,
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
