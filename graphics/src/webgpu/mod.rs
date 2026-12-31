//! WebGPU backend: the WebGPU thread, its per-client object tables, error
//! scopes, buffer mapping and command replay on top of `wgpu`.

mod limits;
mod shader_validation;
mod trace;
mod usage;

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::Arc;
use std::thread::JoinHandle;

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
use crate::iosurface::create_iosurface_texture_for_device;
use crossbeam_channel::{Receiver, Sender, unbounded};
use ipc::{IpcSender, IpcSharedRegion, SharedBytes};
use ipc_messages::content::CanvasId;
use ipc_messages::webgpu::{
    AdapterOptions, AdapterReply, BindGroupDescriptor, BindGroupLayoutDescriptor,
    BindGroupResourceDescriptor, CanvasAlphaMode, CanvasPresentationData, ClientId,
    CommandEncoderAction, CompilationMessageData, CompilationMessageKind, ComputeOp,
    ComputePipelineDescriptor, ComputePipelineResult, ContentTimelineSteps, DebugGroupAction,
    DeviceRequestError, DeviceTimeline, EncoderOp, ErrorFilter, ErrorScopeResult, GpuErrorData,
    GpuErrorKind, MapResult, ObjectId, PipelineLayoutDescriptor, RenderBundleEncoderAction,
    RenderBundleEncoderDescriptorData, RenderOp, RenderPassDescriptorData,
    RenderPassTimestampWritesData, RenderPipelineDescriptor, RenderPipelineResult, RequestId,
    ShaderModuleDescriptor, VertexBufferLayoutData, WebGpuCommand, WebGpuReply,
};
use log::{error, info};
use usage::{Subresource, Usage, UsageScope};
use verification::TraceSender;
use wgpu::naga;
use wgpu::{
    Backends, BindGroupLayoutEntry, BindingType, ExternalTexture, ExternalTextureDescriptor,
    ExternalTextureFormat, ExternalTextureTransferFunction, Features, Instance, InstanceDescriptor,
    InstanceFlags, MapMode, PipelineCompilationOptions, PollType, RequestAdapterOptions,
    TextureAspect, TextureDimension, TextureFormat, TextureUsages, TextureViewDimension,
};
use wgpu_types::{
    BufferDescriptor, Color, DeviceLostReason, DownlevelFlags, IndexFormat, Limits, LoadOp,
    QuerySetDescriptor, QueryType, SamplerDescriptor, StoreOp, TexelCopyTextureInfo,
    TextureDescriptor, TextureFormatFeatureFlags, TextureViewDescriptor,
};

pub struct WebGpuIncoming {
    /// The WebGPU command payload.
    pub command: WebGpuCommand,
    /// The shared-memory regions referenced by keys in the command.
    pub shmem_regions: HashMap<usize, IpcSharedRegion>,
}

/// A message on the graphics event loop's channel to the WebGPU thread.
enum WebGpuInput {
    Command(Box<WebGpuIncoming>),
    SetTraceSender(Option<TraceSender>),
}

/// A presentation surface the WebGPU backend delivers to the compositor.
pub enum PresentationSurface {
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    SharedTexture {
        /// The backend texture id.
        texture_id: u64,
        /// The compositor surface id.
        surface_id: u32,
        /// The Mach port carrying the shared surface.
        port: ipc_channel::platform::OsMachPort,
        /// The width in pixels.
        width: u32,
        /// The height in pixels.
        height: u32,
    },
    Pixels {
        /// The width in pixels.
        width: u32,
        /// The height in pixels.
        height: u32,
        /// The pixel bytes.
        bytes: std::sync::Arc<[u8]>,
    },
}

/// A WebGPU canvas presentation completion event delivered to the graphics
/// event loop.
pub struct WebGpuPresentationEvent {
    /// The canvas the message refers to.
    pub canvas_id: CanvasId,
    /// The presentation sequence number.
    pub presentation: u64,
    /// The presented surface, if any.
    pub surface: Option<PresentationSurface>,
}

struct DevicePollDone {
    /// The completed canvas presentations.
    presentations: Vec<(CanvasId, u64, Option<PresentationSurface>)>,
}

/// The data carried by a completed timeline event.
enum TimelineEventData {
    /// Shader module compilation completed with these messages.
    CompilationInfo(Vec<CompilationMessageData>),
    /// All currently-enqueued queue operations completed.
    WorkDone,
}

/// The outcome issued to a timeline event listener's steps.
enum TimelineEventOutcome {
    /// The timeline event completed with this data.
    Completed(TimelineEventData),
    /// The device became lost before the event completed.
    DeviceLost,
}

/// Steps issued when a timeline event completes or the device is lost.
type TimelineEventSteps = Box<dyn FnOnce(TimelineEventOutcome) + Send>;

/// A request to the graphics GPU poll thread to poll a WebGPU device and
/// deliver its pending presentation completion, if any.
pub struct WebGpuPollRequest {
    /// The device to poll.
    device: wgpu::Device,
    /// The WebGPU thread's backend event sender.
    event_tx: Sender<BackendEvent>,
    /// The presentation completion delivered after the poll.
    done: Option<DevicePollDone>,
}

impl WebGpuPollRequest {
    /// Blocks in `device.poll(Wait)` on the graphics GPU poll thread and
    /// sends the presentation completion to the WebGPU thread.
    pub(crate) fn poll(self) {
        if let Err(poll_error) = self.device.poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        }) {
            error!("[webgpu] device poll failed: {poll_error:?}");
        }
        if let Some(done) = self.done
            && let Err(send_error) = self.event_tx.send(BackendEvent::PresentationDone(done))
        {
            error!("[webgpu] failed to deliver presentation done: {send_error}");
        }
    }
}

enum BackendEvent {
    Map {
        /// The WebGPU client this entry belongs to.
        client: ClientId,
        /// The backend device object id.
        device: ObjectId,
        /// The backend buffer.
        buffer: ObjectId,
        /// The request id.
        request: RequestId,
        /// Whether the operation succeeded.
        success: bool,
    },
    DeviceLost {
        /// The WebGPU client this entry belongs to.
        client: ClientId,
        /// The backend device object id.
        device: ObjectId,
        /// The device-lost reason.
        reason: DeviceLostReason,
        /// The error message.
        message: String,
    },
    Errors {
        /// The WebGPU client this entry belongs to.
        client: ClientId,
    },
    AdapterReady {
        /// The WebGPU client this entry belongs to.
        client: ClientId,
        /// The request id.
        request: RequestId,
        /// The backend adapter object id.
        adapter_id: ObjectId,
        /// Whether only a fallback adapter was requested.
        force_fallback_adapter: bool,
        /// The operation result.
        result: Option<wgpu::Adapter>,
    },
    DeviceReady {
        /// The WebGPU client this entry belongs to.
        client: ClientId,
        /// The request id.
        request: RequestId,
        /// The backend adapter object id.
        adapter_id: ObjectId,
        /// The backend device object id.
        device_id: ObjectId,
        /// The backend queue object id.
        queue_id: ObjectId,
        /// The device limits.
        limits: Box<Limits>,
        /// The device features.
        features: Features,
        /// The internal features the device was created with.
        internal_features: Features,
        /// The adapter's downlevel capabilities.
        downlevel_flags: DownlevelFlags,
        /// The operation result.
        result: Result<Box<(wgpu::Device, wgpu::Queue)>, String>,
    },
    TimelineEvent {
        /// The WebGPU client this entry belongs to.
        client: ClientId,
        /// The backend device object id.
        device: ObjectId,
        /// The request id identifying the event listener.
        event: RequestId,
        /// The completed event data.
        data: TimelineEventData,
    },
    PresentationDone(DevicePollDone),
    #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
    PresentationPixels {
        /// The canvas the message refers to.
        canvas_id: CanvasId,
        /// The presentation sequence number.
        presentation: u64,
        /// The width in pixels.
        width: u32,
        /// The height in pixels.
        height: u32,
        /// The pixel bytes.
        bytes: std::sync::Arc<[u8]>,
    },
    #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
    PresentationFailed {
        /// The canvas the message refers to.
        canvas_id: CanvasId,
        /// The presentation sequence number.
        presentation: u64,
    },
}

struct FuturePool {
    /// The sender side of the channel.
    sender: Option<Sender<Box<dyn FnOnce() + Send>>>,
    /// The worker thread handles.
    joins: Vec<JoinHandle<()>>,
}

impl FuturePool {
    fn new(worker_count: usize) -> Self {
        let (sender, receiver) = unbounded::<Box<dyn FnOnce() + Send>>();
        let mut joins = Vec::new();
        for index in 0..worker_count {
            let receiver = receiver.clone();
            match std::thread::Builder::new()
                .name(format!("formal-web:webgpu-future-{index}"))
                .spawn(move || {
                    while let Ok(job) = receiver.recv() {
                        let outcome = catch_unwind(AssertUnwindSafe(job));
                        if let Err(panic_payload) = outcome {
                            error!(
                                "[webgpu] future worker panicked: {}",
                                panic_message(&panic_payload)
                            );
                        }
                    }
                }) {
                Ok(join) => joins.push(join),
                Err(spawn_error) => {
                    error!("[webgpu] failed to spawn future worker: {spawn_error}");
                }
            }
        }
        Self {
            sender: if joins.is_empty() { None } else { Some(sender) },
            joins,
        }
    }

    fn spawn(&self, job: impl FnOnce() + Send + 'static) {
        if let Some(sender) = &self.sender
            && let Err(send_error) = sender.send(Box::new(job))
        {
            error!("[webgpu] failed to queue future job: {send_error}");
        }
    }
}

impl Drop for FuturePool {
    fn drop(&mut self) {
        self.sender.take();
        for join in self.joins.drain(..) {
            if let Err(join_error) = join.join() {
                error!("[webgpu] future worker panicked on shutdown: {join_error:?}");
            }
        }
    }
}

pub struct WebGpuRuntime {
    /// The sender side of the channel.
    sender: Sender<WebGpuInput>,
    /// The receiver for canvas presentation events.
    presentation_rx: Receiver<WebGpuPresentationEvent>,
    /// The receiver for device poll requests the WebGPU thread schedules on
    /// the graphics GPU poll thread.
    poll_request_rx: Receiver<WebGpuPollRequest>,
    /// The thread handle for joining on shutdown.
    join: Option<JoinHandle<()>>,
}

impl WebGpuRuntime {
    pub fn start() -> Self {
        let (sender, receiver) = unbounded();
        let (presentation_tx, presentation_rx) = unbounded();
        let (poll_request_tx, poll_request_rx) = unbounded();
        let join = match std::thread::Builder::new()
            .name(String::from("formal-web:webgpu"))
            .spawn(move || run_webgpu_thread(receiver, presentation_tx, poll_request_tx))
        {
            Ok(join) => Some(join),
            Err(spawn_error) => {
                error!("[webgpu] failed to spawn WebGPU thread: {spawn_error}");
                None
            }
        };
        Self {
            sender,
            presentation_rx,
            poll_request_rx,
            join,
        }
    }

    pub fn presentation_receiver(&self) -> &Receiver<WebGpuPresentationEvent> {
        &self.presentation_rx
    }

    pub(crate) fn poll_request_receiver(&self) -> &Receiver<WebGpuPollRequest> {
        &self.poll_request_rx
    }

    pub fn send(&self, command: WebGpuCommand, shmem_regions: HashMap<usize, IpcSharedRegion>) {
        if let Err(send_error) = self
            .sender
            .send(WebGpuInput::Command(Box::new(WebGpuIncoming {
                command,
                shmem_regions,
            })))
        {
            error!("[webgpu] failed to forward command to WebGPU thread: {send_error}");
        }
    }

    pub fn set_trace_sender(&self, trace_sender: Option<TraceSender>) {
        if let Err(send_error) = self.sender.send(WebGpuInput::SetTraceSender(trace_sender)) {
            error!("[webgpu] failed to forward the trace sender to WebGPU thread: {send_error}");
        }
    }

    pub fn shutdown(&mut self) {
        let (placeholder_sender, _) = unbounded();
        let sender = std::mem::replace(&mut self.sender, placeholder_sender);
        drop(sender);
        if let Some(join) = self.join.take()
            && let Err(join_error) = join.join()
        {
            error!("[webgpu] WebGPU thread panicked: {join_error:?}");
        }
    }
}

impl Drop for WebGpuRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ContentTimeline {
    /// The WebGPU client this content timeline belongs to.
    client: ClientId,
    /// The channel content timeline steps are sent on.
    reply: IpcSender<WebGpuReply>,
    /// The per-content-timeline backend object table.
    objects: HashMap<ObjectId, Resource>,
    /// Objects whose content-side wrappers were collected while live command
    /// work still referenced them.
    pending_releases: Vec<ObjectId>,
    /// The next usage scope id for trace events.
    next_usage_scope: u64,
    /// Set while verification traces are recorded.
    trace_sender: Option<TraceSender>,
    /// Whether the call being handled generated a `GPUError`.
    error_generated: Cell<bool>,
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    /// The per-canvas presentation surfaces.
    canvas_surfaces: HashMap<CanvasId, CanvasSurfaces>,
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    /// The next texture id assigned to a presentation surface.
    next_presentation_texture_id: u64,
}

impl ContentTimeline {
    fn queue_content_timeline_steps(&self, steps: ContentTimelineSteps) {
        self.steps_sender().queue_content_timeline_steps(steps);
    }

    fn queue_global_task_for_gpudevice(&self, device: ObjectId, steps: ContentTimelineSteps) {
        self.steps_sender()
            .queue_global_task_for_gpudevice(device, steps);
    }

    fn steps_sender(&self) -> ContentTimelineStepsSender {
        ContentTimelineStepsSender {
            client: self.client,
            reply: self.reply.clone(),
        }
    }
}

/// A cloned sender for content timeline steps, carried by timeline-event steps.
struct ContentTimelineStepsSender {
    /// The WebGPU client this content timeline belongs to.
    client: ClientId,
    /// The content timeline's reply sender.
    reply: IpcSender<WebGpuReply>,
}

impl ContentTimelineStepsSender {
    fn queue_content_timeline_steps(&self, steps: ContentTimelineSteps) {
        if let Err(send_error) = self.reply.send(WebGpuReply::ContentTimeline {
            client: self.client,
            steps,
        }) {
            error!("[webgpu] failed to send content timeline steps: {send_error}");
        }
    }

    fn queue_global_task_for_gpudevice(&self, device: ObjectId, steps: ContentTimelineSteps) {
        if let Err(send_error) = self.reply.send(WebGpuReply::GlobalTaskForDevice {
            client: self.client,
            device,
            steps,
        }) {
            error!("[webgpu] failed to queue WebGPU global task for device: {send_error}");
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResourceUse {
    /// A buffer whose internal state must be available at submit.
    Buffer(ObjectId),
    /// A texture whose destroyed flag must be false at submit.
    Texture(ObjectId),
    /// A query set whose destroyed flag must be false at submit.
    QuerySet(ObjectId),
}

impl ResourceUse {
    fn object_id(self) -> ObjectId {
        match self {
            Self::Buffer(id) | Self::Texture(id) | Self::QuerySet(id) => id,
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#compatible-usage-list>
fn binding_entry_usage(entry: &wgpu::BindGroupLayoutEntry) -> Option<Usage> {
    match entry.ty {
        wgpu::BindingType::Buffer { ty, .. } => Some(match ty {
            wgpu::BufferBindingType::Uniform => Usage::Constant,
            wgpu::BufferBindingType::Storage { read_only: true } => Usage::StorageRead,
            wgpu::BufferBindingType::Storage { read_only: false } => Usage::Storage,
        }),
        wgpu::BindingType::Texture { .. } => Some(Usage::Constant),
        wgpu::BindingType::StorageTexture { access, .. } => Some(match access {
            wgpu::StorageTextureAccess::ReadOnly => Usage::StorageRead,
            wgpu::StorageTextureAccess::WriteOnly
            | wgpu::StorageTextureAccess::ReadWrite
            | wgpu::StorageTextureAccess::Atomic => Usage::Storage,
        }),
        wgpu::BindingType::ExternalTexture => Some(Usage::Constant),
        wgpu::BindingType::Sampler(_) => None,
        wgpu::BindingType::AccelerationStructure { .. } => None,
    }
}

fn texture_aspect_label(aspect: wgpu::TextureAspect) -> &'static str {
    match aspect {
        wgpu::TextureAspect::All => "all",
        wgpu::TextureAspect::StencilOnly => "stencil",
        wgpu::TextureAspect::DepthOnly => "depth",
        wgpu::TextureAspect::Plane0 => "plane0",
        wgpu::TextureAspect::Plane1 => "plane1",
        wgpu::TextureAspect::Plane2 => "plane2",
    }
}

fn bind_group_usage_scope(client: &ContentTimeline, group: Option<ObjectId>) -> UsageScope {
    let Some(group) = group else {
        return UsageScope::default();
    };
    match client.objects.get(&group) {
        Some(Resource::BindGroup(_, _, _, scope)) => scope.clone(),
        _ => UsageScope::default(),
    }
}

fn render_op_usage_scope(client: &ContentTimeline, op: &RenderOp) -> UsageScope {
    let mut scope = UsageScope::default();
    match op {
        RenderOp::SetBindGroup { group, .. } => {
            scope.merge(&bind_group_usage_scope(client, *group));
        }
        RenderOp::SetVertexBuffer {
            buffer: Some(buffer),
            ..
        }
        | RenderOp::DrawIndirect { buffer, .. }
        | RenderOp::DrawIndexedIndirect { buffer, .. } => {
            scope.add(Subresource::Buffer(*buffer), Usage::Input);
        }
        RenderOp::SetIndexBuffer { buffer, .. } => {
            scope.add(Subresource::Buffer(*buffer), Usage::Input);
        }
        RenderOp::ExecuteBundle(bundle) => {
            if let Some(Resource::RenderBundle(bundle)) = client.objects.get(bundle) {
                scope.merge(&bundle.usage_scope);
            }
        }
        _ => {}
    }
    scope
}

fn render_pass_usage_scope(
    client: &ContentTimeline,
    descriptor: &RenderPassDescriptorData,
) -> UsageScope {
    let mut scope = UsageScope::default();
    let mut add_view = |view_id: ObjectId, usage: Usage| {
        if let Some(Resource::TextureView(view)) = client.objects.get(&view_id) {
            scope.add(
                Subresource::Texture {
                    texture: view.texture,
                    aspect: texture_aspect_label(view.aspect),
                },
                usage,
            );
        }
    };
    for attachment in descriptor.color_attachments.iter().flatten() {
        add_view(attachment.view, Usage::Attachment);
        if let Some(resolve_target) = attachment.resolve_target {
            add_view(resolve_target, Usage::Attachment);
        }
    }
    if let Some(attachment) = &descriptor.depth_stencil_attachment
        && let Some(Resource::TextureView(view)) = client.objects.get(&attachment.view)
    {
        scope.add(
            Subresource::Texture {
                texture: view.texture,
                aspect: "depth",
            },
            if attachment.depth_read_only {
                Usage::AttachmentRead
            } else {
                Usage::Attachment
            },
        );
        scope.add(
            Subresource::Texture {
                texture: view.texture,
                aspect: "stencil",
            },
            if attachment.stencil_read_only {
                Usage::AttachmentRead
            } else {
                Usage::Attachment
            },
        );
    }
    scope
}

#[derive(Default)]
struct CommandBufferResources {
    /// The resources the command buffer uses, checked at submit.
    uses: Vec<ResourceUse>,
}

impl CommandBufferResources {
    fn record(&mut self, resource: ResourceUse) {
        if !self.uses.contains(&resource) {
            self.uses.push(resource);
        }
    }

    fn record_buffer(&mut self, buffer: ObjectId) {
        self.record(ResourceUse::Buffer(buffer));
    }

    fn record_texture(&mut self, texture: ObjectId) {
        self.record(ResourceUse::Texture(texture));
    }

    fn record_query_set(&mut self, query_set: ObjectId) {
        self.record(ResourceUse::QuerySet(query_set));
    }
}

enum Resource {
    Invalid,
    Adapter(Box<AdapterResource>),
    Device(Rc<RefCell<DeviceState>>),
    Queue {
        /// The backend device object id.
        device: ObjectId,
    },
    Buffer(BufferResource),
    Texture(TextureResource),
    TextureView(TextureViewResource),
    Sampler(SamplerResource),
    ShaderModule(ShaderModuleResource),
    BindGroupLayout(BindGroupLayoutResource),
    PipelineLayout(PipelineLayoutResource),
    BindGroup(
        wgpu::BindGroup,
        Vec<ExternalTexture>,
        Vec<ResourceUse>,
        UsageScope,
    ),
    ComputePipeline(ComputePipelineResource),
    RenderPipeline(RenderPipelineResource),
    QuerySet(QuerySetResource),
    RenderBundle(RenderBundleResource),
    CommandBuffer {
        /// The backend device object id.
        device: ObjectId,
        /// The backend buffer.
        buffer: Option<wgpu::CommandBuffer>,
        /// The resources the command buffer uses, checked at submit.
        resources: CommandBufferResources,
    },
    CommandEncoder(CommandEncoderResource),
    RenderBundleEncoder(RenderBundleEncoderResource),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommandEncoderState {
    Open,
    Locked,
    Ended,
}

enum OpenPassResource {
    Compute {
        id: ObjectId,
        operations: Vec<ComputeOp>,
        timestamp_writes: Option<RenderPassTimestampWritesData>,
        valid: bool,
        debug_group_depth: u32,
        bind_groups: Vec<UsageScope>,
    },
    Render {
        id: ObjectId,
        descriptor: RenderPassDescriptorData,
        operations: Vec<RenderOp>,
        valid: bool,
        debug_group_depth: u32,
        usage_scope: UsageScope,
    },
}

struct CommandEncoderResource {
    device: ObjectId,
    state: CommandEncoderState,
    valid: bool,
    debug_group_depth: u32,
    operations: Vec<EncoderOp>,
    pass: Option<OpenPassResource>,
}

struct RenderBundleEncoderResource {
    device: ObjectId,
    operations: Vec<RenderOp>,
    finished: bool,
    valid: bool,
    debug_group_depth: u32,
    color_formats: Vec<Option<TextureFormat>>,
    depth_stencil_format: Option<TextureFormat>,
    sample_count: u32,
    depth_read_only: bool,
    stencil_read_only: bool,
    usage_scope: UsageScope,
}

struct QuerySetResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend query set.
    query_set: wgpu::QuerySet,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-type>
    ty: QueryType,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-count>
    count: u32,
    /// Whether the resource was destroyed.
    destroyed: bool,
}

struct ShaderModuleResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend shader module.
    module: wgpu::ShaderModule,
    /// The original WGSL source.
    source: String,
    /// The parsed and validated shader module.
    parsed: Result<Rc<shader_validation::ParsedShaderModule>, String>,
}

struct RenderBundleResource {
    /// The backend device object id.
    device: ObjectId,
    /// The recorded render operations.
    operations: Vec<RenderOp>,
    /// The color formats the bundle was created with.
    color_formats: Vec<Option<TextureFormat>>,
    /// The depth-stencil format the bundle was created with.
    depth_stencil_format: Option<TextureFormat>,
    /// The sample count the bundle was created with.
    sample_count: u32,
    /// Whether the bundle was created with depthReadOnly.
    depth_read_only: bool,
    /// Whether the bundle was created with stencilReadOnly.
    stencil_read_only: bool,
    /// The bundle's usage scope.
    usage_scope: UsageScope,
}

struct TextureResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend texture.
    texture: wgpu::Texture,
    /// The descriptor the resource was created with.
    descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    /// Whether the resource was destroyed.
    destroyed: bool,
    /// The canvas this texture backs, when it is a canvas texture.
    canvas: Option<(CanvasId, CanvasAlphaMode)>,
}

#[derive(Clone)]
struct TextureViewResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend texture object id.
    texture: ObjectId,
    /// The backend texture view.
    view: wgpu::TextureView,
    /// The texture view format.
    format: TextureFormat,
    /// The texture aspect the view exposes.
    aspect: TextureAspect,
    /// The texture view dimension.
    dimension: TextureViewDimension,
    /// The number of mip levels in the view.
    mip_level_count: u32,
    /// The sample count of the view.
    sample_count: u32,
    /// The allowed usages.
    usage: TextureUsages,
    /// The width in pixels.
    width: u32,
    /// The height in pixels.
    height: u32,
}

struct SamplerResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend sampler.
    sampler: wgpu::Sampler,
}

#[derive(Clone)]
struct BindGroupLayoutResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend bind group layout.
    layout: wgpu::BindGroupLayout,
    /// The binding indices the layout declares.
    bindings: Vec<u32>,
    /// The binding indices that are external textures.
    external_texture_bindings: Vec<u32>,
    /// The internal usage of each binding that names a subresource.
    binding_usages: Vec<(u32, Usage)>,
}

struct PipelineLayoutResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend pipeline layout.
    layout: wgpu::PipelineLayout,
    /// The bind group layout object ids declared by the layout.
    bind_group_layouts: Vec<Option<ObjectId>>,
    /// The immediate data size declared by the layout.
    immediate_size: u32,
}

struct RenderPipelineResource {
    /// The backend render pipeline.
    pipeline: wgpu::RenderPipeline,
    /// The vertex buffer layouts the pipeline expects, indexed by slot.
    vertex_buffers: Vec<Option<VertexBufferLayoutData>>,
    /// The immediate data slots required by the pipeline's shader stages.
    immediate_slots_used: naga::valid::ImmediateSlots,
    /// The immediate data size of the pipeline's layout.
    immediate_size: u32,
}

struct ComputePipelineResource {
    /// The backend compute pipeline.
    pipeline: wgpu::ComputePipeline,
    /// The immediate data slots required by the compute shader entry point.
    immediate_slots_used: naga::valid::ImmediateSlots,
    /// The immediate data size of the pipeline's layout.
    immediate_size: u32,
}

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
struct CanvasSurfaces {
    /// The backend device object id.
    device: ObjectId,
    /// The width in pixels.
    width: u32,
    /// The height in pixels.
    height: u32,
    /// The next surface index to assign.
    next_index: usize,
    /// The per-pipeline presentation surfaces.
    surfaces: Vec<PipelineCanvasSurface>,
}

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
struct PipelineCanvasSurface {
    /// The backend texture.
    texture: wgpu::Texture,
    /// The backend texture id.
    texture_id: u64,
    /// The compositor surface id.
    surface_id: u32,
    /// The Mach port carrying the shared surface.
    port: ipc_channel::platform::OsMachPort,
}

struct BlitPipelines {
    /// The bind group layout used by the blit pipelines.
    bind_group_layout: wgpu::BindGroupLayout,
    /// The blit pipeline for opaque alpha.
    opaque: wgpu::RenderPipeline,
    /// The blit pipeline for premultiplied alpha.
    premultiplied: wgpu::RenderPipeline,
    /// The blit pipeline for unpremultiplied alpha.
    unpremultiplied: wgpu::RenderPipeline,
}

struct AdapterResource {
    /// The backend adapter.
    adapter: wgpu::Adapter,
    /// Whether the adapter has been consumed.
    consumed: bool,
    /// The script-visible adapter features.
    features: Features,
    /// The script-visible adapter limits.
    limits: Limits,
    /// The raw adapter features, before WebGPU masking and bucketing.
    raw_features: Features,
    /// The raw adapter limits, before WebGPU masking and bucketing.
    raw_limits: Limits,
    /// The adapter's downlevel capabilities.
    downlevel_flags: DownlevelFlags,
}

struct BufferResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend buffer.
    buffer: wgpu::Buffer,
    /// The `size` field.
    size: u64,
    /// The allowed usages.
    usage: wgpu::BufferUsages,
    /// Whether the resource was destroyed.
    destroyed: bool,
    /// Whether the buffer is currently mapped.
    mapped: bool,
    /// The active map mode.
    map_mode: Option<MapMode>,
    /// The active map byte offset.
    map_offset: u64,
    /// The active map byte length.
    map_size: u64,
    /// The pending map request id.
    current_map: Option<RequestId>,
}

struct BackendErrorScope {
    /// The error filter this scope observes.
    filter: ErrorFilter,
    /// The errors observed by this scope.
    errors: Vec<GpuErrorData>,
}

struct DeviceState {
    /// The backend device object id.
    device: wgpu::Device,
    /// The backend queue.
    queue: wgpu::Queue,
    /// The script-visible device limits.
    webgpu_limits: Limits,
    /// The script-visible device features.
    webgpu_features: Features,
    /// The features the internal wgpu device was created with.
    internal_features: Features,
    /// The adapter's downlevel capabilities.
    downlevel_flags: DownlevelFlags,
    /// The command buffers held until flush.
    held: Vec<wgpu::CommandBuffer>,
    /// The pending timeline-event listeners keyed by event request id, in
    /// registration order.
    timeline_listeners: Vec<(RequestId, TimelineEventSteps)>,
    /// The error scope stack.
    error_scopes: Vec<BackendErrorScope>,
    /// The uncaptured errors sent by the wgpu error callback.
    uncaptured_errors_rx: Receiver<wgpu::Error>,
    /// Whether the device is lost.
    lost: bool,
    /// The sender to the graphics loop that schedules device polls on the
    /// graphics GPU poll thread.
    poll_request_tx: Option<Sender<WebGpuPollRequest>>,
    /// The canvas blit pipelines.
    blit: Option<BlitPipelines>,
    /// A non-empty zero-filled buffer bound when a vertex buffer slice is empty.
    empty_vertex_buffer: wgpu::Buffer,
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        self.held.clear();
    }
}

fn run_webgpu_thread(
    command_rx: Receiver<WebGpuInput>,
    presentation_tx: Sender<WebGpuPresentationEvent>,
    poll_request_tx: Sender<WebGpuPollRequest>,
) {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::all(),
        flags: InstanceFlags::default(),
        ..InstanceDescriptor::new_without_display_handle()
    });
    let (event_tx, event_rx) = unbounded::<BackendEvent>();
    let future_pool = FuturePool::new(2);
    let mut clients: HashMap<ClientId, ContentTimeline> = HashMap::new();
    let mut trace_sender: Option<TraceSender> = None;

    loop {
        crossbeam_channel::select! {
            recv(command_rx) -> incoming => {
                let Ok(input) = incoming else { break };
                let incoming = match input {
                    WebGpuInput::Command(incoming) => *incoming,
                    WebGpuInput::SetTraceSender(sender) => {
                        for client in clients.values_mut() {
                            client.trace_sender = sender.clone();
                        }
                        trace_sender = sender;
                        continue;
                    }
                };
                let client_id = command_client_id(&incoming.command);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    handle_incoming(
                        &instance,
                        &event_tx,
                        &future_pool,
                        &presentation_tx,
                        &mut clients,
                        &trace_sender,
                        incoming,
                    );
                }));
                if let Err(panic_payload) = result {
                    let message = panic_message(&panic_payload);
                    error!("[webgpu] panic handling command for client {client_id:?}: {message}");
                    if let Some(client_id) = client_id
                        && let Some(mut client) = clients.remove(&client_id)
                    {
                        let device_ids: Vec<ObjectId> = client
                            .objects
                            .iter()
                            .filter_map(|(id, resource)| match resource {
                                Resource::Device(_) => Some(*id),
                                _ => None,
                            })
                            .collect();
                        for device_id in device_ids {
                            client.lose_device(device_id, DeviceLostReason::Unknown, message.clone());
                        }
                        client.objects.clear();
                    }
                }
            }
            recv(event_rx) -> event => {
                let Ok(event) = event else { break };
                handle_backend_event(
                    &event_tx,
                    &mut clients,
                    &poll_request_tx,
                    event,
                    &presentation_tx,
                );
            }
        }
    }

    drop(future_pool);
    for content_timeline in clients.values() {
        content_timeline.dispatch_all_errors();
    }
    clients.clear();
}

fn command_client_id(command: &WebGpuCommand) -> Option<ClientId> {
    Some(match command {
        WebGpuCommand::RegisterClient { client, .. } => *client,
        WebGpuCommand::ReleaseClient { client } => *client,
        WebGpuCommand::ReleaseObjects { client, .. } => *client,
        WebGpuCommand::DeviceTimeline { client, .. } => *client,
        WebGpuCommand::ReleaseCanvas { .. } => return None,
    })
}

fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        String::from("WebGPU backend panic")
    }
}

fn handle_incoming(
    instance: &Instance,
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    clients: &mut HashMap<ClientId, ContentTimeline>,
    trace_sender: &Option<TraceSender>,
    incoming: WebGpuIncoming,
) {
    match incoming.command {
        WebGpuCommand::RegisterClient { client, reply } => {
            info!("[webgpu] register client {client:?}");
            clients.insert(
                client,
                ContentTimeline {
                    client,
                    reply,
                    objects: HashMap::new(),
                    pending_releases: Vec::new(),
                    next_usage_scope: 0,
                    trace_sender: trace_sender.clone(),
                    error_generated: Cell::new(false),
                    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
                    canvas_surfaces: HashMap::new(),
                    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
                    next_presentation_texture_id: 1,
                },
            );
        }
        #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
        WebGpuCommand::ReleaseCanvas { canvas_id } => {
            for client in clients.values_mut() {
                client.canvas_surfaces.remove(&canvas_id);
            }
        }
        #[cfg(not(all(target_os = "macos", not(feature = "cpu_readback"))))]
        WebGpuCommand::ReleaseCanvas { .. } => {}
        WebGpuCommand::ReleaseClient { client } => {
            info!("[webgpu] release client {client:?}");
            if let Some(mut released) = clients.remove(&client) {
                let device_ids: Vec<ObjectId> = released
                    .objects
                    .iter()
                    .filter_map(|(id, resource)| match resource {
                        Resource::Device(_) => Some(*id),
                        _ => None,
                    })
                    .collect();
                for device_id in device_ids {
                    released.lose_device(device_id, DeviceLostReason::Unknown, String::new());
                }
                released.objects.clear();
            }
        }
        WebGpuCommand::ReleaseObjects { client, objects } => {
            if let Some(content_timeline) = clients.get_mut(&client) {
                content_timeline.pending_releases.extend(objects);
                flush_pending_releases(content_timeline);
            }
        }
        WebGpuCommand::DeviceTimeline { client, steps } => {
            let Some(content_timeline) = clients.get_mut(&client) else {
                error!("[webgpu] device timeline steps for unregistered client {client:?}");
                return;
            };
            let finish_resources = match &steps {
                DeviceTimeline::CommandEncoderFinishSteps { encoder, .. } => {
                    match content_timeline.objects.get(encoder) {
                        Some(Resource::CommandEncoder(encoder)) => {
                            Some(collect_command_buffer_resources(
                                &content_timeline.objects,
                                &encoder.operations,
                            ))
                        }
                        _ => None,
                    }
                }
                DeviceTimeline::FinishRenderBundleFinishSteps { encoder, .. } => {
                    match content_timeline.objects.get(encoder) {
                        Some(Resource::RenderBundleEncoder(encoder)) => {
                            Some(collect_render_bundle_resources(
                                &content_timeline.objects,
                                &encoder.operations,
                            ))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let mapped_at_creation_buffer = match &steps {
                DeviceTimeline::CreateBufferInitialisationSteps {
                    buffer, descriptor, ..
                } if descriptor.mapped_at_creation => Some(*buffer),
                _ => None,
            };
            let map_async_request = match &steps {
                DeviceTimeline::MapAsyncValidationSteps {
                    buffer, request, ..
                } => Some((*buffer, *request)),
                _ => None,
            };
            let mut traced = content_timeline.trace_sender.as_ref().and_then(|_| {
                trace::traced_operation(&steps, |queue| {
                    match content_timeline.objects.get(&queue) {
                        Some(Resource::Queue { device }) => Some(*device),
                        _ => None,
                    }
                })
            });
            if let (Some(operation), Some(resources)) = (traced.as_mut(), finish_resources.as_ref())
            {
                operation.set_dependencies(
                    resources
                        .uses
                        .iter()
                        .map(|resource| resource.object_id())
                        .collect(),
                );
            }
            content_timeline.error_generated.set(false);
            handle_call(
                instance,
                event_tx,
                future_pool,
                presentation_tx,
                content_timeline,
                steps,
                &incoming.shmem_regions,
            );
            content_timeline.dispatch_all_errors();
            flush_pending_releases(content_timeline);
            if let Some(sender) = &content_timeline.trace_sender
                && let Some(operation) = traced
            {
                trace::log_operation(
                    sender,
                    content_timeline.client,
                    operation,
                    content_timeline.error_generated.get(),
                );
            }
            if let Some(buffer) = mapped_at_creation_buffer
                && matches!(
                    content_timeline.objects.get(&buffer),
                    Some(Resource::Buffer(_))
                )
            {
                trace_event(
                    content_timeline,
                    "SetUnavailable",
                    vec![trace::trace_id(content_timeline.client, buffer)],
                );
            }
            if let Some((buffer, request)) = map_async_request
                && matches!(
                    content_timeline.objects.get(&buffer),
                    Some(Resource::Buffer(resource))
                        if resource.current_map == Some(request)
                )
            {
                trace_event(
                    content_timeline,
                    "SetUnavailable",
                    vec![trace::trace_id(content_timeline.client, buffer)],
                );
            }
        }
    }
}

fn handle_backend_event(
    event_tx: &Sender<BackendEvent>,
    clients: &mut HashMap<ClientId, ContentTimeline>,
    poll_request_tx: &Sender<WebGpuPollRequest>,
    event: BackendEvent,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
) {
    match event {
        BackendEvent::Map {
            client,
            device,
            buffer,
            request,
            success,
        } => {
            if let Some(content_timeline) = clients.get_mut(&client) {
                content_timeline.handle_map_callback(device, buffer, request, success);
            }
        }
        BackendEvent::DeviceLost {
            client,
            device,
            reason,
            message,
        } => {
            if let Some(content_timeline) = clients.get_mut(&client) {
                content_timeline.lose_device(device, reason, message);
            }
        }
        BackendEvent::Errors { client } => {
            if let Some(content_timeline) = clients.get(&client) {
                content_timeline.dispatch_all_errors();
            }
        }
        BackendEvent::AdapterReady {
            client,
            request,
            adapter_id,
            force_fallback_adapter,
            result,
        } => {
            if let Some(content_timeline) = clients.get_mut(&client) {
                content_timeline.handle_adapter_ready(
                    request,
                    adapter_id,
                    force_fallback_adapter,
                    result,
                );
            }
        }
        BackendEvent::DeviceReady {
            client,
            request,
            adapter_id,
            device_id,
            queue_id,
            limits,
            features,
            internal_features,
            downlevel_flags,
            result,
        } => {
            if let Some(content_timeline) = clients.get_mut(&client) {
                content_timeline.handle_device_ready(
                    event_tx,
                    poll_request_tx,
                    request,
                    adapter_id,
                    device_id,
                    queue_id,
                    *limits,
                    features,
                    internal_features,
                    downlevel_flags,
                    result,
                );
            }
        }
        BackendEvent::TimelineEvent {
            client,
            device,
            event,
            data,
        } => {
            if let Some(content_timeline) = clients.get(&client) {
                content_timeline.handle_timeline_event(device, event, data);
            }
        }
        BackendEvent::PresentationDone(done) => {
            for (canvas_id, presentation, surface) in done.presentations {
                if let Err(send_error) = presentation_tx.send(WebGpuPresentationEvent {
                    canvas_id,
                    presentation,
                    surface,
                }) {
                    error!("[webgpu] failed to deliver presentation: {send_error}");
                }
            }
        }
        #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
        BackendEvent::PresentationPixels {
            canvas_id,
            presentation,
            width,
            height,
            bytes,
        } => {
            if let Err(send_error) = presentation_tx.send(WebGpuPresentationEvent {
                canvas_id,
                presentation,
                surface: Some(PresentationSurface::Pixels {
                    width,
                    height,
                    bytes,
                }),
            }) {
                error!("[webgpu] failed to deliver presentation pixels: {send_error}");
            }
        }
        #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
        BackendEvent::PresentationFailed {
            canvas_id,
            presentation,
        } => {
            if let Err(send_error) = presentation_tx.send(WebGpuPresentationEvent {
                canvas_id,
                presentation,
                surface: None,
            }) {
                error!("[webgpu] failed to deliver presentation failure: {send_error}");
            }
        }
    }
}

impl ContentTimeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
    fn handle_adapter_ready(
        &mut self,
        request: RequestId,
        adapter_id: ObjectId,
        force_fallback_adapter: bool,
        result: Option<wgpu::Adapter>,
    ) {
        // Note: This is the asynchronous continuation of the Device timeline of GPU.requestAdapter (step 3's adapter selection runs on the future pool); it is not a Queue timeline step.
        // Step 3 (Device timeline): Set adapter to either:
        // Step 4 (Device timeline): Issue the resolution steps on contentTimeline.
        let Some(adapter) = result else {
            trace_event(
                self,
                "AdapterReady",
                vec![
                    trace::request_id(self.client, request),
                    trace::trace_id(self.client, adapter_id),
                    String::from("null"),
                ],
            );
            self.queue_content_timeline_steps(ContentTimelineSteps::Adapter {
                request,
                adapter: None,
            });
            return;
        };
        let raw_features = adapter.features();
        let raw_limits = adapter.limits();
        let downlevel_flags = adapter.get_downlevel_capabilities().flags;
        let features = raw_features & Features::all_webgpu_mask();
        let limits = limits::webgpu_adapter_limits(&raw_limits, raw_features);
        let info = adapter.get_info();
        let is_fallback_adapter =
            info.device_type == wgpu::DeviceType::Cpu || force_fallback_adapter;
        let reply = AdapterReply {
            features,
            limits: limits.clone(),
            info,
            is_fallback_adapter,
        };
        self.objects.insert(
            adapter_id,
            Resource::Adapter(Box::new(AdapterResource {
                adapter,
                consumed: false,
                features,
                limits,
                raw_features,
                raw_limits,
                downlevel_flags,
            })),
        );
        trace_event(
            self,
            "AdapterReady",
            vec![
                trace::request_id(self.client, request),
                trace::trace_id(self.client, adapter_id),
                String::from("adapter"),
            ],
        );
        self.queue_content_timeline_steps(ContentTimelineSteps::Adapter {
            request,
            adapter: Some(Box::new(reply)),
        });
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
    #[allow(clippy::too_many_arguments)]
    fn handle_device_ready(
        &mut self,
        event_tx: &Sender<BackendEvent>,
        poll_request_tx: &Sender<WebGpuPollRequest>,
        request: RequestId,
        adapter_id: ObjectId,
        device_id: ObjectId,
        queue_id: ObjectId,
        limits: Limits,
        features: Features,
        internal_features: Features,
        downlevel_flags: DownlevelFlags,
        result: Result<Box<(wgpu::Device, wgpu::Queue)>, String>,
    ) {
        // Note: This is the asynchronous continuation of Device timeline step 3.4 of GPUAdapter.requestDevice (wgpu device creation runs on the future pool); it is not a Queue timeline step. The content timeline steps run in content from the issued steps.
        // Step 3.4 (Device timeline): Let device be the result of creating a new device from adapter with descriptor.
        // Step 3.5 (Device timeline): Set adapter.[[adapter]].[[state]] to
        let outcome = if result.is_ok() {
            "created"
        } else {
            "operation-error"
        };
        trace_event(
            self,
            "DeviceReady",
            vec![
                trace::request_id(self.client, request),
                trace::trace_id(self.client, device_id),
                trace::trace_id(self.client, queue_id),
                String::from(outcome),
            ],
        );
        match result {
            Ok(device_and_queue) => {
                let (device, queue) = *device_and_queue;
                if let Some(Resource::Adapter(adapter_resource)) = self.objects.get_mut(&adapter_id)
                {
                    adapter_resource.consumed = true;
                }
                let state = create_device_state(
                    event_tx,
                    poll_request_tx.clone(),
                    self.client,
                    device_id,
                    device,
                    queue,
                    limits.clone(),
                    features,
                    internal_features,
                    downlevel_flags,
                );
                self.objects
                    .insert(device_id, Resource::Device(Rc::new(RefCell::new(state))));
                self.objects
                    .insert(queue_id, Resource::Queue { device: device_id });
                self.queue_content_timeline_steps(ContentTimelineSteps::Device {
                    request,
                    device: device_id,
                    queue: queue_id,
                    result: Ok(Box::new(limits)),
                });
            }
            Err(message) => {
                self.queue_content_timeline_steps(ContentTimelineSteps::Device {
                    request,
                    device: device_id,
                    queue: queue_id,
                    result: Err(DeviceRequestError::OperationError(message)),
                });
            }
        }
    }

    fn handle_timeline_event(&self, device: ObjectId, event: RequestId, data: TimelineEventData) {
        match data {
            TimelineEventData::WorkDone => self.handle_work_done_complete(device, event),
            TimelineEventData::CompilationInfo(messages) => {
                self.handle_compilation_info_complete(device, event, messages)
            }
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
    fn handle_work_done_complete(&self, device: ObjectId, event: RequestId) {
        // Note: This is the queue timeline completion that Device timeline step 1 waits on; step 2's subsequent content timeline steps run in content from the issued steps.
        // Step 1 (Device timeline): Let event occur upon the completion of all currently-enqueued operations.
        // Step 2 (Device timeline): Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
        let Some(state) = device_state(self, device) else {
            return;
        };
        let listener_pending = state
            .borrow()
            .timeline_listeners
            .iter()
            .any(|(listener_event, _)| *listener_event == event);
        if listener_pending {
            trace_event(
                self,
                "WorkDoneComplete",
                vec![
                    trace::request_id(self.client, event),
                    trace::trace_id(self.client, device),
                ],
            );
        }
        complete_timeline_event(&state, event, TimelineEventData::WorkDone);
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
    fn handle_compilation_info_complete(
        &self,
        device: ObjectId,
        event: RequestId,
        messages: Vec<CompilationMessageData>,
    ) {
        // Note: This is the shader module creation completion that Device timeline step 1 waits on; it is not a Queue timeline step, and step 2's subsequent content timeline steps run in content from the issued steps.
        // Step 1 (Device timeline): Let event occur upon the (successful or unsuccessful) completion of shader module creation for this.
        // Step 2 (Device timeline): Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
        let Some(state) = device_state(self, device) else {
            return;
        };
        let listener_pending = state
            .borrow()
            .timeline_listeners
            .iter()
            .any(|(listener_event, _)| *listener_event == event);
        if listener_pending {
            trace_event(
                self,
                "CompilationInfoComplete",
                vec![
                    trace::request_id(self.client, event),
                    trace::trace_id(self.client, device),
                ],
            );
        }
        complete_timeline_event(&state, event, TimelineEventData::CompilationInfo(messages));
    }
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-listen-for-timeline-event>
fn listen_for_timeline_event(
    state: &Rc<RefCell<DeviceState>>,
    event: RequestId,
    steps: TimelineEventSteps,
) {
    // To listen for timeline event event on device device, handled by steps on timeline timeline:
    // If or when the device timeline has been informed of the completion of event, or
    // If device is lost already, or when it becomes lost:
    // Then issue steps on timeline.
    let mut device_state = state.borrow_mut();
    if device_state.lost {
        drop(device_state);
        steps(TimelineEventOutcome::DeviceLost);
        return;
    }
    device_state.timeline_listeners.push((event, steps));
}

/// Informs the device timeline that a pending timeline event completed with
/// `data`, issuing its listener's steps if it has not been completed already.
fn complete_timeline_event(
    state: &Rc<RefCell<DeviceState>>,
    event: RequestId,
    data: TimelineEventData,
) {
    let steps = {
        let mut device_state = state.borrow_mut();
        let position = device_state
            .timeline_listeners
            .iter()
            .position(|(listener_event, _)| *listener_event == event);
        position.map(|index| device_state.timeline_listeners.remove(index).1)
    };
    if let Some(steps) = steps {
        steps(TimelineEventOutcome::Completed(data));
    }
}

fn handle_call(
    instance: &Instance,
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    client: &mut ContentTimeline,
    call: DeviceTimeline,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    match call {
        DeviceTimeline::RequestAdapterInitialisationSteps {
            request,
            adapter,
            options,
        } => handle_request_adapter(
            instance,
            event_tx,
            future_pool,
            client,
            request,
            adapter,
            options,
        ),
        DeviceTimeline::RequestDeviceInitialisationSteps {
            request,
            adapter,
            device,
            queue,
            label,
            required_features,
            required_limits,
        } => handle_request_device(
            event_tx,
            future_pool,
            client,
            request,
            adapter,
            device,
            queue,
            label,
            required_features,
            required_limits,
        ),
        DeviceTimeline::CreateBufferInitialisationSteps {
            device,
            buffer,
            descriptor,
        } => handle_create_buffer(client, device, buffer, descriptor),
        DeviceTimeline::BufferDestroySubsequentSteps { buffer } => {
            handle_destroy_buffer(client, buffer)
        }
        DeviceTimeline::MapAsyncValidationSteps {
            device,
            buffer,
            request,
            mode_flags,
            offset,
            size,
        } => handle_map_async(
            event_tx, client, device, buffer, request, mode_flags, offset, size,
        ),
        DeviceTimeline::BufferUnmapSubsequentSteps {
            buffer,
            data_shmem_key,
            data_len,
        } => handle_unmap(client, buffer, data_shmem_key, data_len, shmem_regions),
        DeviceTimeline::QueueWriteBufferSubsequentSteps {
            queue,
            buffer,
            offset,
            data_shmem_key,
            data_len,
        } => handle_write_buffer(
            client,
            queue,
            buffer,
            offset,
            data_shmem_key,
            data_len,
            shmem_regions,
        ),
        DeviceTimeline::CreateShaderModuleInitialisationSteps {
            device,
            module,
            descriptor,
        } => handle_create_shader_module(client, device, module, descriptor),
        DeviceTimeline::GetCompilationInfoSynchronizationSteps {
            device,
            module,
            request,
        } => handle_get_compilation_info(event_tx, future_pool, client, device, module, request),
        DeviceTimeline::CreateComputePipelineInitialisationSteps {
            device,
            pipeline,
            descriptor,
        } => handle_create_compute_pipeline(client, device, pipeline, descriptor),
        DeviceTimeline::CreateComputePipelineAsyncInitialisationSteps {
            device,
            pipeline,
            request,
            descriptor,
        } => handle_create_compute_pipeline_async(client, device, pipeline, request, descriptor),
        DeviceTimeline::GetBindGroupLayoutInitialisationSteps {
            device,
            pipeline,
            layout,
            index,
        } => handle_get_bind_group_layout(client, device, pipeline, layout, index),
        DeviceTimeline::CreateBindGroupInitialisationSteps {
            device,
            group,
            descriptor,
        } => handle_create_bind_group(client, device, group, descriptor),
        DeviceTimeline::CreateCommandEncoderInitialisationSteps { device, encoder } => {
            handle_create_command_encoder(client, device, encoder)
        }
        DeviceTimeline::CommandEncoderSubsequentSteps { encoder, action } => {
            handle_command_encoder_action(client, encoder, action)
        }
        DeviceTimeline::CommandEncoderFinishSteps {
            device,
            command_buffer,
            encoder,
        } => handle_finish(client, device, command_buffer, encoder),
        DeviceTimeline::QueueSubmitSubsequentSteps {
            queue,
            command_buffers,
        } => handle_submit(client, queue, command_buffers),
        DeviceTimeline::OnSubmittedWorkDoneSynchronizationSteps { queue, request } => {
            handle_on_submitted_work_done(event_tx, client, queue, request)
        }
        DeviceTimeline::PushErrorScopeSubsequentSteps { device, filter } => {
            handle_push_error_scope(client, device, filter)
        }
        DeviceTimeline::PopErrorScopeCheckSteps { device, request } => {
            handle_pop_error_scope(client, device, request)
        }
        DeviceTimeline::DeviceDestroySubsequentSteps { device } => {
            handle_destroy_device(client, device)
        }
        DeviceTimeline::MapAsyncEarlyRejectSteps { device } => {
            if let Some(state) = device_state(client, device) {
                dispatch_one_error(
                    client,
                    device,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("buffer map state is not unmapped"),
                    },
                );
            }
        }
        DeviceTimeline::Flush => flush_all_devices(client),
        DeviceTimeline::FlushQueue { queue } => {
            if let Some(state) = queue_device(client, queue) {
                flush_device(&state);
            }
        }
        DeviceTimeline::CreateTextureInitialisationSteps {
            device,
            texture,
            descriptor,
        } => handle_create_texture(client, device, texture, descriptor, None),
        DeviceTimeline::TextureDestroySubsequentSteps { texture } => {
            handle_destroy_texture(client, texture)
        }
        DeviceTimeline::CreateTextureViewInitialisationSteps {
            device,
            texture,
            view,
            descriptor,
            swizzle,
        } => handle_create_texture_view(client, device, texture, view, descriptor, swizzle),
        DeviceTimeline::ConfigureCanvasSteps {
            device,
            format,
            view_formats,
            width,
            height,
        } => handle_configure_canvas(client, device, format, view_formats, width, height),
        DeviceTimeline::CreateSamplerInitialisationSteps {
            device,
            sampler,
            descriptor,
        } => handle_create_sampler(client, device, sampler, descriptor),
        DeviceTimeline::CreateBindGroupLayoutInitialisationSteps {
            device,
            layout,
            descriptor,
        } => handle_create_bind_group_layout(client, device, layout, descriptor),
        DeviceTimeline::CreatePipelineLayoutInitialisationSteps {
            device,
            layout,
            descriptor,
        } => handle_create_pipeline_layout(client, device, layout, descriptor),
        DeviceTimeline::CreateRenderPipelineInitialisationSteps {
            device,
            pipeline,
            descriptor,
        } => handle_create_render_pipeline(client, device, pipeline, descriptor),
        DeviceTimeline::CreateRenderPipelineAsyncInitialisationSteps {
            device,
            pipeline,
            request,
            descriptor,
        } => handle_create_render_pipeline_async(client, device, pipeline, request, descriptor),
        DeviceTimeline::QueueWriteTextureSubsequentSteps {
            queue,
            destination,
            data_shmem_key,
            data_len,
            layout,
            size,
        } => handle_write_texture(
            client,
            queue,
            destination,
            data_shmem_key,
            data_len,
            layout,
            size,
            shmem_regions,
        ),
        DeviceTimeline::CreateCanvasTextureInitialisationSteps {
            device,
            texture,
            canvas_id,
            descriptor,
            alpha_mode,
        } => handle_create_texture(
            client,
            device,
            texture,
            descriptor,
            Some((canvas_id, alpha_mode)),
        ),
        DeviceTimeline::Present { presentations } => {
            handle_present(event_tx, presentation_tx, client, presentations)
        }
        DeviceTimeline::CreateQuerySetInitialisationSteps {
            device,
            query_set,
            descriptor,
        } => handle_create_query_set(client, device, query_set, descriptor),
        DeviceTimeline::QuerySetDestroySubsequentSteps { query_set } => {
            let destroyed = match client.objects.get_mut(&query_set) {
                Some(Resource::QuerySet(resource)) if !resource.destroyed => {
                    resource.destroyed = true;
                    true
                }
                _ => false,
            };
            if destroyed {
                trace_event(
                    client,
                    "DestroyObject",
                    vec![trace::trace_id(client.client, query_set)],
                );
            }
        }
        DeviceTimeline::CreateRenderBundleEncoderInitialisationSteps {
            device,
            encoder,
            descriptor,
        } => handle_create_render_bundle_encoder(client, device, encoder, descriptor),
        DeviceTimeline::RenderBundleEncoderSubsequentSteps { encoder, action } => {
            handle_render_bundle_encoder_action(client, encoder, action)
        }
        DeviceTimeline::FinishRenderBundleFinishSteps {
            device,
            encoder,
            bundle,
        } => handle_finish_render_bundle(client, device, encoder, bundle),
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
fn handle_request_adapter(
    instance: &Instance,
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ContentTimeline,
    request: RequestId,
    adapter_id: ObjectId,
    options: AdapterOptions,
) {
    // Note: This runs the Device timeline initialization steps of GPU.requestAdapter. Step 3's adapter selection runs asynchronously on the FuturePool but stays on the Device timeline; its continuation is handle_adapter_ready.
    // Step 1.1 (Device timeline): options.featureLevel must be a feature level string.
    // Step 1.2 (Device timeline): Let adapter be null, issue the resolution steps on contentTimeline, and return.
    // Note: the resolution steps run in content when it receives this empty Adapter reply.
    if options.feature_level.is_none() {
        client.queue_content_timeline_steps(ContentTimelineSteps::Adapter {
            request,
            adapter: None,
        });
        return;
    }
    // Note: step 2 (optionally downgrading options.featureLevel to "core") is
    // not implemented; the converted feature level is not applied to adapter
    // selection.
    trace_event(
        client,
        "RequestAdapterDevice",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, adapter_id),
        ],
    );
    let adapter_options = RequestAdapterOptions {
        power_preference: options.power_preference.unwrap_or_default(),
        force_fallback_adapter: options.force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: false,
    };
    let client_id = client.client;
    let force_fallback_adapter = options.force_fallback_adapter;
    let instance = instance.clone();
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        // Step 3 (Device timeline): Set adapter to either: A new adapter object chosen according to the rules in § 4.2.2 Adapter Selection and the criteria in options, adhering to § 4.2.1 Adapter Capability Guarantees, with the capabilities determined in an implementation-defined way by the user agent. null, if the user agent is unable to return an adapter, or makes an implementation-defined choice not to return an adapter.
        // Note: This future still runs on the Device timeline; step 4 is issued from handle_adapter_ready when this call returns.
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options)).ok();
        if let Err(send_error) = event_tx.send(BackendEvent::AdapterReady {
            client: client_id,
            request,
            adapter_id,
            force_fallback_adapter,
            result: adapter,
        }) {
            error!("[webgpu] failed to deliver adapter result: {send_error}");
        }
    });
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
#[allow(clippy::too_many_arguments)]
fn handle_request_device(
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ContentTimeline,
    request: RequestId,
    adapter_id: ObjectId,
    device_id: ObjectId,
    queue_id: ObjectId,
    label: String,
    required_features: Features,
    required_limits: Vec<(String, u64)>,
) {
    // Note: This runs the Device timeline initialization steps (steps 1-3) of GPUAdapter.requestDevice. Step 3.4's wgpu device creation runs asynchronously on the FuturePool but stays on the Device timeline; its continuation is handle_device_ready.
    let Some(Resource::Adapter(adapter_resource)) = client.objects.get(&adapter_id) else {
        client.queue_content_timeline_steps(ContentTimelineSteps::Device {
            request,
            device: device_id,
            queue: queue_id,
            result: Err(DeviceRequestError::OperationError(String::from(
                "invalid adapter",
            ))),
        });
        return;
    };
    let adapter = adapter_resource.adapter.clone();
    let adapter_features = adapter_resource.features;
    let adapter_limits = adapter_resource.limits.clone();
    let raw_features = adapter_resource.raw_features;
    let raw_limits = adapter_resource.raw_limits.clone();
    let downlevel_flags = adapter_resource.downlevel_flags;
    let consumed = adapter_resource.consumed;

    // Step 1 (Device timeline): If any of the following requirements are unmet: The set of values in descriptor.requiredFeatures must be a subset of those in adapter.[[features]]. Then issue the following steps on contentTimeline and return:
    // Step 1.1 (Content timeline): Reject promise with a TypeError.
    if !adapter_features.contains(required_features) {
        client.queue_content_timeline_steps(ContentTimelineSteps::Device {
            request,
            device: device_id,
            queue: queue_id,
            result: Err(DeviceRequestError::TypeError(String::from(
                "adapter does not support a required feature",
            ))),
        });
        return;
    }
    // Step 2 (Device timeline): All of the requirements in the following steps must be met.
    // Step 2.1 (Device timeline): adapter.[[state]] must not be "consumed".
    // Step 2.3 (Device timeline): Reject promise with an OperationError.
    if consumed {
        client.queue_content_timeline_steps(ContentTimelineSteps::Device {
            request,
            device: device_id,
            queue: queue_id,
            result: Err(DeviceRequestError::OperationError(String::from(
                "adapter is already consumed",
            ))),
        });
        return;
    }
    // Step 2.2 (Device timeline): For each [key, value] in descriptor.requiredLimits for which value is not undefined:
    let mut device_limits = Limits::defaults();
    if raw_features.contains(Features::IMMEDIATES) && raw_limits.max_immediate_size > 0 {
        device_limits.max_immediate_size =
            limits::WEBGPU_DEFAULT_MAX_IMMEDIATE_SIZE.min(raw_limits.max_immediate_size);
    }
    for (name, requested_value) in &required_limits {
        // Step 2.2.1 (Device timeline): key must be the name of a member of supported limits.
        let Some(adapter_value) = limits::value(&adapter_limits, name) else {
            client.queue_content_timeline_steps(ContentTimelineSteps::Device {
                request,
                device: device_id,
                queue: queue_id,
                result: Err(DeviceRequestError::OperationError(String::from(
                    "requiredLimits contains an unknown or invalid limit",
                ))),
            });
            return;
        };
        let alignment = limits::is_alignment_limit(name);
        // Step 2.2.3 (Device timeline): If key’s class is alignment, value must be a power of 2 less than 2^32.
        if alignment
            && (*requested_value == 0
                || *requested_value >= (1u64 << 32)
                || !requested_value.is_power_of_two())
        {
            client.queue_content_timeline_steps(ContentTimelineSteps::Device {
                request,
                device: device_id,
                queue: queue_id,
                result: Err(DeviceRequestError::OperationError(String::from(
                    "requiredLimits contains an invalid alignment limit",
                ))),
            });
            return;
        }
        // Step 2.2.2 (Device timeline): value must be no better than adapter.[[limits]][key].
        let better = if alignment {
            *requested_value < adapter_value
        } else {
            *requested_value > adapter_value
        };
        if better {
            client.queue_content_timeline_steps(ContentTimelineSteps::Device {
                request,
                device: device_id,
                queue: queue_id,
                result: Err(DeviceRequestError::OperationError(String::from(
                    "requiredLimits requests a limit beyond the adapter",
                ))),
            });
            return;
        }
        if !limits::apply_requested_limit(&mut device_limits, name, *requested_value) {
            client.queue_content_timeline_steps(ContentTimelineSteps::Device {
                request,
                device: device_id,
                queue: queue_id,
                result: Err(DeviceRequestError::OperationError(String::from(
                    "requiredLimits contains an invalid limit",
                ))),
            });
            return;
        }
    }

    trace_event(
        client,
        "RequestDeviceDevice",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, adapter_id),
            trace::trace_id(client.client, device_id),
            trace::trace_id(client.client, queue_id),
        ],
    );
    let external_texture_feature = if raw_features.contains(Features::EXTERNAL_TEXTURE) {
        Features::EXTERNAL_TEXTURE
    } else {
        Features::empty()
    };
    let internal_features =
        limits::internal_features(required_features | external_texture_feature, raw_features);
    let internal_limits =
        limits::internal_device_limits(&device_limits, &raw_limits, internal_features);
    let client_id = client.client;
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        // Step 3.4 (Device timeline): Let device be the result of creating a new device from adapter with descriptor.
        // Note: This future still runs on the Device timeline; step 3.5 and the content timeline steps run in handle_device_ready when this call returns.
        let device_descriptor = wgpu::DeviceDescriptor {
            label: Some(label.as_str()),
            required_features: internal_features,
            required_limits: internal_limits,
            ..Default::default()
        };
        let result = pollster::block_on(adapter.request_device(&device_descriptor))
            .map(Box::new)
            .map_err(|device_error| format!("requestDevice failed: {device_error}"));
        if let Err(send_error) = event_tx.send(BackendEvent::DeviceReady {
            client: client_id,
            request,
            adapter_id,
            device_id,
            queue_id,
            limits: Box::new(device_limits),
            features: required_features,
            internal_features,
            downlevel_flags,
            result,
        }) {
            error!("[webgpu] failed to deliver device result: {send_error}");
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn create_device_state(
    event_tx: &Sender<BackendEvent>,
    poll_request_tx: Sender<WebGpuPollRequest>,
    client: ClientId,
    device_id: ObjectId,
    device: wgpu::Device,
    queue: wgpu::Queue,
    webgpu_limits: Limits,
    webgpu_features: Features,
    internal_features: Features,
    downlevel_flags: DownlevelFlags,
) -> DeviceState {
    let (uncaptured_errors_tx, uncaptured_errors_rx) = unbounded::<wgpu::Error>();
    let errors_tx = event_tx.clone();
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        if let Err(send_error) = uncaptured_errors_tx.send(error) {
            error!("[webgpu] failed to record device error: {send_error}");
        }
        if let Err(send_error) = errors_tx.send(BackendEvent::Errors { client }) {
            error!("[webgpu] failed to report device error: {send_error}");
        }
    }));

    let lost_tx = event_tx.clone();
    device.set_device_lost_callback(move |reason, message| {
        if let Err(send_error) = lost_tx.send(BackendEvent::DeviceLost {
            client,
            device: device_id,
            reason,
            message,
        }) {
            error!("[webgpu] failed to report device loss: {send_error}");
        }
    });

    let empty_vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("webgpu empty vertex buffer binding placeholder"),
        size: 4,
        usage: wgpu::BufferUsages::VERTEX,
        mapped_at_creation: false,
    });
    DeviceState {
        device,
        queue,
        webgpu_limits,
        webgpu_features,
        internal_features,
        downlevel_flags,
        held: Vec::new(),
        timeline_listeners: Vec::new(),
        error_scopes: Vec::new(),
        uncaptured_errors_rx,
        lost: false,
        poll_request_tx: Some(poll_request_tx),
        blit: None,
        empty_vertex_buffer,
    }
}

fn device_state(client: &ContentTimeline, device_id: ObjectId) -> Option<Rc<RefCell<DeviceState>>> {
    match client.objects.get(&device_id) {
        Some(Resource::Device(state)) => Some(Rc::clone(state)),
        _ => None,
    }
}

fn trace_event(client: &ContentTimeline, event: &str, args: Vec<String>) {
    if let Some(sender) = &client.trace_sender {
        let mut args = args;
        args.push(trace::client_id(client.client));
        trace::log_event(sender, event, args);
    }
}

fn next_usage_scope_id(client: &mut ContentTimeline) -> String {
    let id = format!("{}:scope{}", client.client.uuid, client.next_usage_scope);
    client.next_usage_scope += 1;
    id
}

fn log_usage_scope(
    client: &ContentTimeline,
    scope_id: &str,
    scope: &UsageScope,
    passed_validation: bool,
) {
    if client.trace_sender.is_none() {
        return;
    }
    for (subresource, usage) in scope.entries() {
        trace_event(
            client,
            "UsageScopeEntry",
            vec![
                scope_id.to_owned(),
                format!(
                    "{}:{}",
                    trace::trace_id(client.client, subresource.object_id()),
                    subresource.label()
                ),
                String::from(usage.as_str()),
            ],
        );
    }
    trace_event(
        client,
        "UsageScopeResult",
        vec![
            scope_id.to_owned(),
            String::from(if passed_validation {
                "valid"
            } else {
                "invalid"
            }),
        ],
    );
}

fn error_filter_name(filter: ErrorFilter) -> &'static str {
    match filter {
        ErrorFilter::Validation => "validation",
        ErrorFilter::OutOfMemory => "out-of-memory",
        ErrorFilter::Internal => "internal",
    }
}

fn gpu_error_kind_name(kind: GpuErrorKind) -> &'static str {
    match kind {
        GpuErrorKind::Validation => "validation",
        GpuErrorKind::OutOfMemory => "out-of-memory",
        GpuErrorKind::Internal => "internal",
    }
}

fn collect_command_buffer_resources(
    objects: &HashMap<ObjectId, Resource>,
    operations: &[EncoderOp],
) -> CommandBufferResources {
    fn collect_bind_group(
        objects: &HashMap<ObjectId, Resource>,
        group: Option<ObjectId>,
        resources: &mut CommandBufferResources,
    ) {
        if let Some(group_id) = group
            && let Some(Resource::BindGroup(_, _, used_resources, _)) = objects.get(&group_id)
        {
            for resource in used_resources {
                resources.record(*resource);
            }
        }
    }

    fn collect_render_ops(
        objects: &HashMap<ObjectId, Resource>,
        operations: &[RenderOp],
        resources: &mut CommandBufferResources,
    ) {
        let mut pending: std::collections::VecDeque<RenderOp> =
            operations.iter().cloned().collect();
        while let Some(operation) = pending.pop_front() {
            match operation {
                RenderOp::ExecuteBundle(bundle_id) => {
                    if let Some(Resource::RenderBundle(bundle)) = objects.get(&bundle_id) {
                        for op in bundle.operations.iter().rev() {
                            pending.push_front(op.clone());
                        }
                    }
                }
                RenderOp::SetBindGroup { group, .. } => {
                    collect_bind_group(objects, group, resources);
                }
                RenderOp::SetVertexBuffer {
                    buffer: Some(buffer),
                    ..
                }
                | RenderOp::DrawIndirect { buffer, .. }
                | RenderOp::DrawIndexedIndirect { buffer, .. } => {
                    resources.record_buffer(buffer);
                }
                RenderOp::SetIndexBuffer { buffer, .. } => {
                    resources.record_buffer(buffer);
                }
                _ => {}
            }
        }
    }

    let mut resources = CommandBufferResources::default();
    for operation in operations {
        match operation {
            EncoderOp::ComputePass {
                operations,
                timestamp_query_set,
            } => {
                if let Some(query_set) = timestamp_query_set {
                    resources.record_query_set(*query_set);
                }
                for op in operations {
                    match op {
                        ComputeOp::SetBindGroup { group, .. } => {
                            collect_bind_group(objects, *group, &mut resources);
                        }
                        ComputeOp::DispatchIndirect { buffer, .. } => {
                            resources.record_buffer(*buffer);
                        }
                        _ => {}
                    }
                }
            }
            EncoderOp::RenderPass {
                descriptor,
                operations,
            } => {
                for attachment in descriptor.color_attachments.iter().flatten() {
                    if let Some(Resource::TextureView(view)) = objects.get(&attachment.view) {
                        resources.record_texture(view.texture);
                    }
                    if let Some(resolve_target) = attachment.resolve_target
                        && let Some(Resource::TextureView(view)) = objects.get(&resolve_target)
                    {
                        resources.record_texture(view.texture);
                    }
                }
                if let Some(attachment) = &descriptor.depth_stencil_attachment
                    && let Some(Resource::TextureView(view)) = objects.get(&attachment.view)
                {
                    resources.record_texture(view.texture);
                }
                if let Some(query_set) = descriptor.occlusion_query_set {
                    resources.record_query_set(query_set);
                }
                if let Some(timestamp_writes) = &descriptor.timestamp_writes {
                    resources.record_query_set(timestamp_writes.query_set);
                }
                collect_render_ops(objects, operations, &mut resources);
            }
            EncoderOp::CopyBufferToBuffer {
                source,
                destination,
                ..
            } => {
                resources.record_buffer(*source);
                resources.record_buffer(*destination);
            }
            EncoderOp::CopyBufferToTexture {
                source,
                destination,
                ..
            } => {
                resources.record_buffer(source.buffer);
                resources.record_texture(destination.texture);
            }
            EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                ..
            } => {
                resources.record_texture(source.texture);
                resources.record_buffer(destination.buffer);
            }
            EncoderOp::CopyTextureToTexture {
                source,
                destination,
                ..
            } => {
                resources.record_texture(source.texture);
                resources.record_texture(destination.texture);
            }
            EncoderOp::ClearBuffer { buffer, .. } => {
                resources.record_buffer(*buffer);
            }
            EncoderOp::ResolveQuerySet {
                query_set,
                destination,
                ..
            } => {
                resources.record_query_set(*query_set);
                resources.record_buffer(*destination);
            }
        }
    }
    resources
}

fn collect_render_bundle_resources(
    objects: &HashMap<ObjectId, Resource>,
    operations: &[RenderOp],
) -> CommandBufferResources {
    let mut resources = CommandBufferResources::default();
    let mut pending: std::collections::VecDeque<RenderOp> = operations.iter().cloned().collect();
    while let Some(operation) = pending.pop_front() {
        match operation {
            RenderOp::ExecuteBundle(bundle_id) => {
                if let Some(Resource::RenderBundle(bundle)) = objects.get(&bundle_id) {
                    for op in bundle.operations.iter().rev() {
                        pending.push_front(op.clone());
                    }
                }
            }
            RenderOp::SetBindGroup { group, .. } => {
                if let Some(group_id) = group
                    && let Some(Resource::BindGroup(_, _, used_resources, _)) =
                        objects.get(&group_id)
                {
                    for resource in used_resources {
                        resources.record(*resource);
                    }
                }
            }
            RenderOp::SetVertexBuffer {
                buffer: Some(buffer),
                ..
            }
            | RenderOp::DrawIndirect { buffer, .. }
            | RenderOp::DrawIndexedIndirect { buffer, .. } => {
                resources.record_buffer(buffer);
            }
            RenderOp::SetIndexBuffer { buffer, .. } => {
                resources.record_buffer(buffer);
            }
            _ => {}
        }
    }
    resources
}

fn queue_device(client: &ContentTimeline, queue_id: ObjectId) -> Option<Rc<RefCell<DeviceState>>> {
    match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => device_state(client, *device),
        _ => None,
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
fn handle_create_buffer(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    buffer_id: ObjectId,
    descriptor: BufferDescriptor<String>,
) {
    // Step 1 (Device timeline): If any of the following requirements are unmet, generate a validation error, invalidate b and return.
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(buffer_id, Resource::Invalid);
        return;
    };
    let (lost, max_buffer_size) = {
        let state = state.borrow();
        (state.lost, state.webgpu_limits.max_buffer_size)
    };
    let usage_bits = descriptor.usage.bits();
    let map_read = 0x0001;
    let map_write = 0x0002;
    let copy_src = 0x0004;
    let copy_dst = 0x0008;
    let invalid_usage = usage_bits == 0
        || usage_bits & !0x03ff != 0
        || (usage_bits & map_read != 0 && usage_bits & !(copy_dst | map_read) != 0)
        || (usage_bits & map_write != 0 && usage_bits & !(copy_src | map_write) != 0);
    let validation_message = if lost {
        Some(String::from("device is lost"))
    } else if invalid_usage {
        Some(String::from("buffer usage is invalid"))
    } else if descriptor.size > max_buffer_size {
        Some(String::from("buffer size exceeds maxBufferSize"))
    } else {
        None
    };
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(buffer_id, Resource::Invalid);
        return;
    }
    let device = state.borrow().device.clone();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(descriptor.label.as_str()),
        size: descriptor.size,
        usage: descriptor.usage,
        mapped_at_creation: descriptor.mapped_at_creation,
    });
    client.objects.insert(
        buffer_id,
        Resource::Buffer(BufferResource {
            device: device_id,
            buffer,
            size: descriptor.size,
            usage: descriptor.usage,
            destroyed: false,
            mapped: descriptor.mapped_at_creation,
            map_mode: descriptor.mapped_at_creation.then_some(MapMode::Write),
            map_offset: 0,
            map_size: descriptor.size,
            current_map: None,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
fn handle_destroy_buffer(client: &mut ContentTimeline, buffer_id: ObjectId) {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        return;
    };
    let device = buffer_resource.device;
    if let Some(state) = device_state(client, device) {
        // Note: flush_device submits held command buffers before the state
        // change so queued work still observes the buffer.
        flush_device(&state);
    }
    let mut destroyed = false;
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id)
        && !buffer_resource.destroyed
    {
        // Step 1 (Device timeline): Set this.[[internal state]] to "destroyed".
        buffer_resource.destroyed = true;
        if buffer_resource.mapped || buffer_resource.current_map.is_some() {
            buffer_resource.buffer.unmap();
        }
        buffer_resource.mapped = false;
        buffer_resource.current_map = None;
        destroyed = true;
        // Note: wgpu rejects bind groups referencing a destroyed buffer, while
        // WebGPU keeps a destroyed buffer valid to use with its device. The
        // wgpu buffer stays alive until the object is released; submit checks
        // `destroyed` for command buffers that use it.
    }
    if destroyed {
        trace_event(
            client,
            "DestroyObject",
            vec![trace::trace_id(client.client, buffer_id)],
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
#[allow(clippy::too_many_arguments)]
fn handle_map_async(
    event_tx: &Sender<BackendEvent>,
    client: &mut ContentTimeline,
    device_id: ObjectId,
    buffer_id: ObjectId,
    request: RequestId,
    mode_flags: u32,
    offset: u64,
    size: u64,
) {
    // Note: this handler runs the device-timeline validation steps of
    // GPUBuffer.mapAsync (device-timeline steps 1-4); the content timeline
    // steps run in content/src/webgpu/buffer.rs.
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::Map {
                request,
                result: MapResult::Failed { aborted: false },
            },
        );
        return;
    };
    if state.borrow().lost {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::Map {
                request,
                result: MapResult::Failed { aborted: true },
            },
        );
        return;
    }
    if !matches!(client.objects.get(&buffer_id), Some(Resource::Buffer(_))) {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("buffer is invalid"),
            },
        );
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::Map {
                request,
                result: MapResult::Failed { aborted: false },
            },
        );
        return;
    }
    flush_device(&state);
    let (buffer_handle, buffer_size, usage, destroyed) = match client.objects.get(&buffer_id) {
        Some(Resource::Buffer(buffer_resource)) => (
            buffer_resource.buffer.clone(),
            buffer_resource.size,
            buffer_resource.usage,
            buffer_resource.destroyed,
        ),
        _ => {
            client.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                },
            );
            return;
        }
    };
    // Step 1 (Device timeline): If size is undefined:
    // Step 2 (Device timeline): If any of the following conditions are unsatisfied: this.[[device]] must be valid.
    // Step 2.1 (Device timeline): Set deviceLost to true.
    // Step 2.2 (Device timeline): Issue the map failure steps on contentTimeline.
    // Step 2.3 (Device timeline): Return.
    // Note: the lost-device branch already returned above with MapResult::Failed
    // { aborted: true }; the map failure content steps run in content.
    // Step 3 (Device timeline): If any of the following conditions are unsatisfied: this must be valid, this.[[internal state]] is "available", offset is a multiple of 8, rangeSize is a multiple of 4, offset + rangeSize ≤ this.size, mode contains only bits defined in GPUMapMode, mode contains exactly one of READ or WRITE, If mode contains READ then this.usage must contain MAP_READ, If mode contains WRITE then this.usage must contain MAP_WRITE. Then: Set deviceLost to false. Issue the map failure steps on contentTimeline. Generate a validation error. Return.
    // Note: the rangeSize defaulting (step 1) ran in content before the call;
    // the checks below cover the remaining step 3 conditions. The content
    // timeline map failure steps run when this reply returns Failed.
    let valid_mode = matches!(mode_flags, 0x1 | 0x2);
    let mut validation_message = None;
    if destroyed {
        validation_message = Some(String::from("buffer is destroyed"));
    } else if !valid_mode {
        validation_message = Some(String::from("map mode must be READ or WRITE"));
    } else if !offset.is_multiple_of(8) {
        validation_message = Some(String::from("map offset must be a multiple of 8"));
    } else if !size.is_multiple_of(4) {
        validation_message = Some(String::from("map size must be a multiple of 4"));
    } else if offset.checked_add(size).is_none_or(|end| end > buffer_size) {
        validation_message = Some(String::from("map range is outside the buffer"));
    } else if mode_flags == 0x1 && !usage.contains(wgpu::BufferUsages::MAP_READ) {
        validation_message = Some(String::from("buffer usage does not include MAP_READ"));
    } else if mode_flags == 0x2 && !usage.contains(wgpu::BufferUsages::MAP_WRITE) {
        validation_message = Some(String::from("buffer usage does not include MAP_WRITE"));
    }
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::Map {
                request,
                result: MapResult::Failed { aborted: false },
            },
        );
        return;
    }
    // Step 4 (Device timeline): Set this.[[internal state]] to "unavailable".
    let map_mode = if mode_flags == 0x1 {
        MapMode::Read
    } else {
        MapMode::Write
    };
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
        buffer_resource.current_map = Some(request);
        buffer_resource.map_mode = Some(map_mode);
        buffer_resource.map_offset = offset;
        buffer_resource.map_size = size;
        buffer_resource.mapped = false;
    }
    // Step 5 (Device timeline): When either of the following events occur (whichever comes first), or if either has already occurred: The device timeline becomes informed of the completion of an unspecified queue timeline point after the completion of currently-enqueued operations that use this and no later than the completion of all currently-enqueued operations (regardless of whether they use this); this.[[device]] becomes lost. Then issue the subsequent steps on the device timeline of this.[[device]].
    // Note: the wgpu map callback reports the completion through
    // BackendEvent::Map to handle_map_callback.
    let callback_tx = event_tx.clone();
    let callback_client = client.client;
    let callback_device = device_id;
    let callback_buffer = buffer_id;
    buffer_handle
        .slice(offset..offset + size)
        .map_async(map_mode, move |result| {
            if let Err(send_error) = callback_tx.send(BackendEvent::Map {
                client: callback_client,
                device: callback_device,
                buffer: callback_buffer,
                request,
                success: result.is_ok(),
            }) {
                error!("[webgpu] failed to report map result: {send_error}");
            }
        });
    send_poll_request(&state, event_tx);
}

impl ContentTimeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
    fn handle_map_callback(
        &mut self,
        device_id: ObjectId,
        buffer_id: ObjectId,
        request: RequestId,
        success: bool,
    ) {
        // Note: This is the asynchronous continuation of Device timeline step 5 of GPUBuffer.mapAsync; it runs on the Device timeline, not the Queue timeline. The map success and map failure content timeline steps run in content from the issued steps.
        let Some(Resource::Buffer(buffer_resource)) = self.objects.get(&buffer_id) else {
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        };
        let device_id = buffer_resource.device;
        let Some(state) = device_state(self, device_id) else {
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        };
        if state.borrow().lost {
            return;
        }
        let current = buffer_resource.current_map;
        let destroyed = buffer_resource.destroyed;
        let map_mode = buffer_resource.map_mode;
        let map_offset = buffer_resource.map_offset;
        let map_size = buffer_resource.map_size;
        let buffer_handle = buffer_resource.buffer.clone();
        // Step 1 (Device timeline): Set deviceLost to true if this.[[device]] is lost, and false otherwise.
        // Step 2 (Device timeline): If deviceLost:
        // Step 2.2 (Device timeline): Let internalStateAtCompletion be this.[[internal state]].
        // Step 2.3 (Device timeline): Let dataForMappedRegion be the contents of this starting at offset offset, for rangeSize bytes.
        // Step 2.4 (Device timeline): Issue the map success steps on the contentTimeline.
        // Note: the device-lost check already returned; a map cancelled by unmap() or a destroyed buffer reports an aborted failure to content instead of running the success steps.
        if current != Some(request) || destroyed {
            trace_event(
                self,
                "MapComplete",
                vec![
                    trace::request_id(self.client, request),
                    trace::trace_id(self.client, device_id),
                    trace::trace_id(self.client, buffer_id),
                    String::from("aborted"),
                ],
            );
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        }
        if !success {
            if let Some(Resource::Buffer(buffer_resource)) = self.objects.get_mut(&buffer_id) {
                buffer_resource.current_map = None;
                buffer_resource.mapped = false;
            }
            if !destroyed {
                trace_event(
                    self,
                    "SetAvailable",
                    vec![trace::trace_id(self.client, buffer_id)],
                );
            }
            trace_event(
                self,
                "MapComplete",
                vec![
                    trace::request_id(self.client, request),
                    trace::trace_id(self.client, device_id),
                    trace::trace_id(self.client, buffer_id),
                    String::from("failed"),
                ],
            );
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                },
            );
            return;
        }
        let bytes = if map_mode == Some(MapMode::Read) {
            match buffer_handle
                .slice(map_offset..map_offset + map_size)
                .get_mapped_range()
            {
                Ok(view) => Some(SharedBytes::from_vec(view.to_vec())),
                Err(map_error) => {
                    dispatch_one_error(
                        self,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: format!("failed to read mapped range: {map_error}"),
                        },
                    );
                    if let Some(Resource::Buffer(buffer_resource)) =
                        self.objects.get_mut(&buffer_id)
                    {
                        buffer_resource.current_map = None;
                        buffer_resource.mapped = false;
                    }
                    if !destroyed {
                        trace_event(
                            self,
                            "SetAvailable",
                            vec![trace::trace_id(self.client, buffer_id)],
                        );
                    }
                    trace_event(
                        self,
                        "MapComplete",
                        vec![
                            trace::request_id(self.client, request),
                            trace::trace_id(self.client, device_id),
                            trace::trace_id(self.client, buffer_id),
                            String::from("failed"),
                        ],
                    );
                    self.queue_global_task_for_gpudevice(
                        device_id,
                        ContentTimelineSteps::Map {
                            request,
                            result: MapResult::Failed { aborted: false },
                        },
                    );
                    return;
                }
            }
        } else {
            None
        };
        if let Some(Resource::Buffer(buffer_resource)) = self.objects.get_mut(&buffer_id) {
            buffer_resource.mapped = true;
        }
        trace_event(
            self,
            "MapComplete",
            vec![
                trace::request_id(self.client, request),
                trace::trace_id(self.client, device_id),
                trace::trace_id(self.client, buffer_id),
                String::from("mapped"),
            ],
        );
        self.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::Map {
                request,
                result: MapResult::Mapped { bytes },
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
fn handle_unmap(
    client: &mut ContentTimeline,
    buffer_id: ObjectId,
    data_shmem_key: Option<usize>,
    data_len: usize,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    trace_event(
        client,
        "UnmapDevice",
        vec![trace::trace_id(client.client, buffer_id)],
    );
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        return;
    };
    let device_id = buffer_resource.device;
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    flush_device(&state);
    let (buffer_handle, destroyed, mapped, current_map, map_mode, map_offset, map_size) =
        match client.objects.get(&buffer_id) {
            Some(Resource::Buffer(buffer_resource)) => (
                buffer_resource.buffer.clone(),
                buffer_resource.destroyed,
                buffer_resource.mapped,
                buffer_resource.current_map,
                buffer_resource.map_mode,
                buffer_resource.map_offset,
                buffer_resource.map_size,
            ),
            _ => return,
        };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied, return. this is valid to use with this.[[device]].
    // Step 2 (Device timeline): Assert this.[[internal state]] is "unavailable".
    // Step 3 (Device timeline): If bufferUpdate is not null: Issue the following steps on the Queue timeline of this.[[device]].queue: Update the contents of this at offset bufferUpdate.offset with the data bufferUpdate.data.
    // Step 4 (Device timeline): Set this.[[internal state]] to "available".
    // Note: the content timeline steps (unmap()) run in
    // content/src/webgpu/buffer.rs; bufferUpdate arrives as the shared-memory
    // bytes written below, and wgpu applies them on the queue timeline via
    // unmap().
    let had_mapping = mapped || current_map.is_some();
    if !destroyed && had_mapping {
        if mapped
            && let Some(key) = data_shmem_key
            && map_mode == Some(MapMode::Write)
        {
            let bytes = shmem_regions
                .get(&key)
                .map(|region| region.as_slice())
                .unwrap_or(&[]);
            let copy_len = bytes.len().min(data_len).min(map_size as usize);
            match buffer_handle
                .slice(map_offset..map_offset + map_size)
                .get_mapped_range_mut()
            {
                Ok(mut view) => {
                    if copy_len > 0 {
                        view.slice(0..copy_len).copy_from_slice(&bytes[..copy_len]);
                    }
                }
                Err(map_error) => {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: format!("failed to write mapped range: {map_error}"),
                        },
                    );
                }
            }
        }
        buffer_handle.unmap();
    }
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
        buffer_resource.current_map = None;
        buffer_resource.mapped = false;
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
fn handle_write_buffer(
    client: &mut ContentTimeline,
    queue_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    data_shmem_key: usize,
    data_len: usize,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    let Some(state) = queue_device(client, queue_id) else {
        return;
    };
    let device_id = match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => *device,
        _ => return,
    };
    flush_device(&state);
    if state.borrow().lost {
        return;
    }
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("writeBuffer target is not a valid buffer"),
            },
        );
        return;
    };
    let buffer_handle = buffer_resource.buffer.clone();
    let buffer_size = buffer_resource.size;
    let buffer_device = buffer_resource.device;
    let destroyed = buffer_resource.destroyed;
    let mapped = buffer_resource.mapped;
    let pending_map = buffer_resource.current_map.is_some();
    let usage = buffer_resource.usage;
    let Some(region) = shmem_regions.get(&data_shmem_key) else {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("writeBuffer data is missing"),
            },
        );
        return;
    };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied, generate a validation error and return. buffer is valid to use with this. buffer.[[internal state]] is "available". buffer.usage includes COPY_DST. bufferOffset, converted to bytes, is a multiple of 4 bytes. bufferOffset + contentsSize, converted to bytes, ≤ buffer.size bytes.
    let bytes = region.as_slice();
    let mut validation_message = None;
    if buffer_device != device_id {
        validation_message = Some(String::from("buffer belongs to another device"));
    } else if destroyed {
        validation_message = Some(String::from("buffer is destroyed"));
    } else if mapped {
        validation_message = Some(String::from("buffer is mapped"));
    } else if pending_map {
        validation_message = Some(String::from("buffer has a pending map"));
    } else if !usage.contains(wgpu::BufferUsages::COPY_DST) {
        validation_message = Some(String::from("buffer usage does not include COPY_DST"));
    } else if data_len > bytes.len() {
        validation_message = Some(String::from("writeBuffer data length is invalid"));
    } else if !offset.is_multiple_of(4) || !(data_len as u64).is_multiple_of(4) {
        validation_message = Some(String::from(
            "writeBuffer offset and size must be multiples of 4",
        ));
    } else if offset
        .checked_add(data_len as u64)
        .is_none_or(|end| end > buffer_size)
    {
        validation_message = Some(String::from("writeBuffer range is outside the buffer"));
    }
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        return;
    }
    // Step 2 (Device timeline): Issue the subsequent steps on the Queue timeline of this.
    // Step 1 (Queue timeline): Write contents into buffer starting at bufferOffset.
    // Note: wgpu::Queue::write_buffer enqueues the write on the queue timeline.
    state
        .borrow()
        .queue
        .write_buffer(&buffer_handle, offset, &bytes[..data_len]);
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createshadermodule>
fn handle_create_shader_module(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    module_id: ObjectId,
    descriptor: ShaderModuleDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(module_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let error be any error that results from shader module creation with the WGSL source descriptor.code, or null if no errors occurred.
    // Step 2 (Device timeline): If any of the following requirements are unmet, generate a validation error, invalidate sm, and return.
    // Note: WGSL errors are reported through getCompilationInfo and at
    // pipeline creation; this handler does not dispatch them as device errors
    // during shader module creation.
    let (device, internal_features, downlevel_flags) = {
        let state = state.borrow();
        (
            state.device.clone(),
            state.internal_features,
            state.downlevel_flags,
        )
    };
    let parsed = shader_validation::parse_shader_module(
        &descriptor.code,
        internal_features,
        downlevel_flags,
    )
    .map(Rc::new);
    let module = {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = match &parsed {
            Ok(parsed) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(descriptor.label.as_str()),
                source: wgpu::ShaderSource::Naga(Cow::Owned(parsed.module.clone())),
            }),
            Err(_) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(descriptor.label.as_str()),
                source: wgpu::ShaderSource::Wgsl(descriptor.code.clone().into()),
            }),
        };
        drop(guard);
        module
    };
    if let Err(error) = &parsed {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: format!("shader module creation failed: {error}"),
            },
        );
    }
    client.objects.insert(
        module_id,
        Resource::ShaderModule(ShaderModuleResource {
            device: device_id,
            module,
            source: descriptor.code,
            parsed,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
fn handle_get_compilation_info(
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ContentTimeline,
    device_id: ObjectId,
    module_id: ObjectId,
    request: RequestId,
) {
    let Some(Resource::ShaderModule(module_resource)) = client.objects.get(&module_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::CompilationInfo {
                request,
                messages: Vec::new(),
            },
        );
        return;
    };
    let source = module_resource.source.clone();
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::CompilationInfo {
                request,
                messages: Vec::new(),
            },
        );
        return;
    };
    trace_event(
        client,
        "GetCompilationInfoDevice",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            trace::trace_id(client.client, module_id),
        ],
    );
    let client_id = client.client;
    let steps_sender = client.steps_sender();
    // Step 1 (Device timeline): Let event occur upon the (successful or unsuccessful) completion of shader module creation for this.
    // Note: the future worker waits for compilation and sends the completion
    // through BackendEvent::TimelineEvent.
    let device = state.borrow().device.clone();
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        drop(guard);
        let info = pollster::block_on(module.get_compilation_info());
        let messages = info
            .messages
            .into_iter()
            .map(|message| {
                let (line_num, line_pos, offset, length) = match message.location {
                    Some(location) => (
                        location.line_number as u64,
                        location.line_position as u64,
                        location.offset as u64,
                        location.length as u64,
                    ),
                    None => (0, 0, 0, 0),
                };
                CompilationMessageData {
                    message: message.message,
                    kind: match message.message_type {
                        wgpu::CompilationMessageType::Error => CompilationMessageKind::Error,
                        wgpu::CompilationMessageType::Warning => CompilationMessageKind::Warning,
                        wgpu::CompilationMessageType::Info => CompilationMessageKind::Info,
                    },
                    line_num,
                    line_pos,
                    offset,
                    length,
                }
            })
            .collect();
        if let Err(send_error) = event_tx.send(BackendEvent::TimelineEvent {
            client: client_id,
            device: device_id,
            event: request,
            data: TimelineEventData::CompilationInfo(messages),
        }) {
            error!("[webgpu] failed to deliver compilation info event: {send_error}");
        }
    });
    // Step 2 (Device timeline): Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
    // Note: the content-timeline steps that build GPUCompilationInfo and
    // resolve the promise run in content from this reply.
    listen_for_timeline_event(
        &state,
        request,
        Box::new(move |outcome| {
            let messages = match outcome {
                TimelineEventOutcome::Completed(TimelineEventData::CompilationInfo(messages)) => {
                    messages
                }
                TimelineEventOutcome::DeviceLost => Vec::new(),
                _ => unreachable!("compilation info listener received another timeline event"),
            };
            steps_sender.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::CompilationInfo { request, messages },
            );
        }),
    );
}

struct ResolvedPipelineLayout {
    layout: Option<wgpu::PipelineLayout>,
    bindings: Option<Vec<Option<Vec<u32>>>>,
    immediate_size: Option<u32>,
    bind_group_count: usize,
}

fn resolve_pipeline_layout(
    client: &ContentTimeline,
    device_id: ObjectId,
    layout_id: Option<ObjectId>,
) -> Result<ResolvedPipelineLayout, String> {
    let Some(layout_id) = layout_id else {
        return Ok(ResolvedPipelineLayout {
            layout: None,
            bindings: None,
            immediate_size: None,
            bind_group_count: 0,
        });
    };
    let Some(Resource::PipelineLayout(layout)) = client.objects.get(&layout_id) else {
        return Err(String::from("pipeline layout is invalid"));
    };
    if layout.device != device_id {
        return Err(String::from("pipeline layout belongs to another device"));
    }
    let mut bindings = Vec::with_capacity(layout.bind_group_layouts.len());
    for bind_group_layout_id in &layout.bind_group_layouts {
        match bind_group_layout_id {
            None => bindings.push(None),
            Some(id) => match client.objects.get(id) {
                Some(Resource::BindGroupLayout(bgl)) if bgl.device == device_id => {
                    bindings.push(Some(bgl.bindings.clone()));
                }
                _ => {
                    return Err(String::from("pipeline layout bind group layout is invalid"));
                }
            },
        }
    }
    Ok(ResolvedPipelineLayout {
        layout: Some(layout.layout.clone()),
        bindings: Some(bindings),
        immediate_size: Some(layout.immediate_size),
        bind_group_count: layout.bind_group_layouts.len(),
    })
}

fn parsed_shader_module(
    client: &ContentTimeline,
    module_id: ObjectId,
    device_id: ObjectId,
) -> Result<Rc<shader_validation::ParsedShaderModule>, String> {
    match client.objects.get(&module_id) {
        Some(Resource::ShaderModule(module)) if module.device == device_id => module
            .parsed
            .clone()
            .map_err(|error| format!("shader module is invalid: {error}")),
        Some(Resource::ShaderModule(_)) => Err(String::from(
            "pipeline shader module belongs to another device",
        )),
        _ => Err(String::from("pipeline shader module is invalid")),
    }
}

fn wgpu_shader_module(
    client: &ContentTimeline,
    module_id: ObjectId,
    device_id: ObjectId,
) -> Result<wgpu::ShaderModule, String> {
    match client.objects.get(&module_id) {
        Some(Resource::ShaderModule(module)) if module.device == device_id => {
            Ok(module.module.clone())
        }
        Some(Resource::ShaderModule(_)) => Err(String::from(
            "pipeline shader module belongs to another device",
        )),
        _ => Err(String::from("pipeline shader module is invalid")),
    }
}

fn round_up_4(value: u32) -> u32 {
    value.next_multiple_of(4)
}

fn layout_reflection<'a>(
    layout: &'a ResolvedPipelineLayout,
) -> Option<shader_validation::LayoutReflection<'a>> {
    layout
        .bindings
        .as_ref()
        .map(|bindings| shader_validation::LayoutReflection {
            bind_group_layouts: bindings,
            immediate_size: layout.immediate_size.unwrap_or(0),
        })
}

struct PreparedComputePipeline {
    module: wgpu::ShaderModule,
    layout: Option<wgpu::PipelineLayout>,
    reflection: shader_validation::PipelineReflection,
    immediate_size: u32,
}

fn prepare_compute_pipeline(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &ComputePipelineDescriptor,
) -> Result<PreparedComputePipeline, GpuErrorData> {
    let validation_error = |message: String| GpuErrorData {
        kind: GpuErrorKind::Validation,
        message,
    };
    let parsed =
        parsed_shader_module(client, descriptor.module, device_id).map_err(validation_error)?;
    let module =
        wgpu_shader_module(client, descriptor.module, device_id).map_err(validation_error)?;
    let layout =
        resolve_pipeline_layout(client, device_id, descriptor.layout).map_err(validation_error)?;
    let reflection = shader_validation::reflect_entry_point(
        &parsed,
        naga::ShaderStage::Compute,
        descriptor.entry_point.as_deref(),
        &descriptor.constants,
    )
    .map_err(validation_error)?;
    let limits = state.borrow().webgpu_limits.clone();
    shader_validation::validate_compute_workgroup(&reflection, &limits)
        .map_err(validation_error)?;
    let reflection_layout = layout_reflection(&layout);
    shader_validation::validate_shader_bindings(
        &[&reflection],
        reflection_layout.as_ref(),
        limits.max_bind_groups,
    )
    .map_err(validation_error)?;
    shader_validation::validate_storage_texture_access(
        &[&reflection],
        state.borrow().webgpu_features,
    )
    .map_err(validation_error)?;
    let immediate_size = layout
        .immediate_size
        .unwrap_or_else(|| round_up_4(reflection.immediate_required_size));
    Ok(PreparedComputePipeline {
        module,
        layout: layout.layout,
        reflection,
        immediate_size,
    })
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipeline>
fn handle_create_compute_pipeline(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    descriptor: ComputePipelineDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let layout be a new default pipeline layout for pipeline if descriptor.layout is "auto", and descriptor.layout otherwise.
    // Step 2 (Device timeline): All of the requirements in the following steps must be met. If any are unmet, generate a validation error, invalidate pipeline and return.
    // Note: the shader-module, layout, workgroup and binding checks run
    // through shader reflection before wgpu pipeline creation.
    let prepared = match prepare_compute_pipeline(client, &state, device_id, &descriptor) {
        Ok(prepared) => prepared,
        Err(error) => {
            dispatch_one_error(client, device_id, &state, error);
            client.objects.insert(pipeline_id, Resource::Invalid);
            return;
        }
    };
    let device = state.borrow().device.clone();
    let constants: Vec<(&str, f64)> = descriptor
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: prepared.layout.as_ref(),
        module: &prepared.module,
        entry_point: descriptor.entry_point.as_deref(),
        compilation_options: PipelineCompilationOptions {
            constants: &constants,
            zero_initialize_workgroup_memory: true,
        },
        cache: None,
    });
    // Step 3 (Device timeline): If any pipeline-creation uncategorized errors result from the implementation of pipeline creation, generate an internal error, invalidate pipeline and return.
    // Step 4 (Device timeline): Set pipeline.[[layout]] to layout.
    // Note: uncaptured errors from pipeline creation are delivered to the
    // device's error handler and dispatched by dispatch_all_errors.
    client.objects.insert(
        pipeline_id,
        Resource::ComputePipeline(ComputePipelineResource {
            pipeline,
            immediate_slots_used: prepared.reflection.immediate_slots_used,
            immediate_size: prepared.immediate_size,
        }),
    );
}

/// Creates the wgpu compute pipeline for device-timeline step 1 of
/// GPUDevice.createComputePipelineAsync, capturing validation errors instead of
/// dispatching them to the device.
fn create_compute_pipeline_capturing_error(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &ComputePipelineDescriptor,
) -> Result<ComputePipelineResource, ComputePipelineResult> {
    if state.borrow().lost {
        return Err(ComputePipelineResult::Lost);
    }
    let prepared = prepare_compute_pipeline(client, state, device_id, descriptor)
        .map_err(ComputePipelineResult::ValidationError)?;
    let device = state.borrow().device.clone();
    let constants: Vec<(&str, f64)> = descriptor
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: prepared.layout.as_ref(),
        module: &prepared.module,
        entry_point: descriptor.entry_point.as_deref(),
        compilation_options: PipelineCompilationOptions {
            constants: &constants,
            zero_initialize_workgroup_memory: true,
        },
        cache: None,
    });
    let errors = drain_wgpu_errors(state);
    if let Some(first) = errors.into_iter().next() {
        return Err(ComputePipelineResult::ValidationError(describe_wgpu_error(
            first,
        )));
    }
    Ok(ComputePipelineResource {
        pipeline,
        immediate_slots_used: prepared.reflection.immediate_slots_used,
        immediate_size: prepared.immediate_size,
    })
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
fn handle_create_compute_pipeline_async(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    request: RequestId,
    descriptor: ComputePipelineDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::ComputePipeline {
                request,
                result: ComputePipelineResult::Lost,
            },
        );
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let pipeline be a new GPUComputePipeline created as if this.createComputePipeline() was called with descriptor, except capturing any errors as error, rather than dispatching them to the device.
    let dependencies: Vec<ObjectId> = descriptor
        .layout
        .into_iter()
        .chain([descriptor.module])
        .collect();
    let creation = create_compute_pipeline_capturing_error(client, &state, device_id, &descriptor);
    let (resource, result) = match creation {
        Ok(pipeline) => (
            Resource::ComputePipeline(pipeline),
            ComputePipelineResult::Created,
        ),
        Err(result) => (Resource::Invalid, result),
    };
    // Step 2 (Device timeline): Let event occur upon the (successful or unsuccessful) completion of pipeline creation for pipeline.
    // Step 3 (Device timeline): Listen for timeline event event on this.[[device]], handled by the subsequent steps on the device timeline of this.
    // Note: wgpu pipeline creation completes synchronously on this device
    // timeline, so the event is already complete and the subsequent device
    // timeline steps run now.
    client.objects.insert(pipeline_id, resource);
    // Step 1 (Device timeline): If pipeline is valid or this is lost:
    // Step 1.1 (Device timeline): Issue the following steps on contentTimeline:
    // Step 1.1.1 (Content timeline): Resolve promise with pipeline.
    // Step 1.2 (Device timeline): Return.
    // Step 2 (Device timeline): If pipeline is invalid and error is an internal error, issue the following steps on contentTimeline, and return.
    // Step 2.1 (Content timeline): Reject promise with a GPUPipelineError with reason "internal".
    // Step 3 (Device timeline): If pipeline is invalid and error is a validation error, issue the following steps on contentTimeline, and return.
    // Step 3.1 (Content timeline): Reject promise with a GPUPipelineError with reason "validation".
    // Note: content selects the promise outcome from the result; Lost resolves
    // with the pipeline object and ValidationError carries the error kind that
    // selects the GPUPipelineError reason.
    let errored = matches!(&result, ComputePipelineResult::ValidationError(_));
    let outcome = match &result {
        ComputePipelineResult::Created => "created",
        ComputePipelineResult::Lost => "lost",
        ComputePipelineResult::ValidationError(error) => {
            if error.kind == GpuErrorKind::Validation {
                "validation-error"
            } else {
                "internal-error"
            }
        }
    };
    let mut create_args = vec![
        trace::trace_id(client.client, pipeline_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("computePipeline"),
    ];
    create_args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", create_args);
    trace_event(
        client,
        "PipelineComplete",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            String::from(outcome),
        ],
    );
    client.error_generated.set(errored);
    client.queue_global_task_for_gpudevice(
        device_id,
        ContentTimelineSteps::ComputePipeline { request, result },
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpupipelinebase-getbindgrouplayout>
fn handle_get_bind_group_layout(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    layout_id: ObjectId,
    index: u32,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let limits be this.[[device]].[[limits]].
    // Step 2 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate layout and return. this must be valid. index < limits.maxBindGroups.
    // Note: the index < limits.maxBindGroups check is not performed here; an
    // unknown pipeline id is reported as a validation error.
    let layout = match client.objects.get(&pipeline_id) {
        Some(Resource::ComputePipeline(pipeline)) => {
            Some(pipeline.pipeline.get_bind_group_layout(index))
        }
        Some(Resource::RenderPipeline(pipeline)) => {
            Some(pipeline.pipeline.get_bind_group_layout(index))
        }
        _ => None,
    };
    let Some(layout) = layout else {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("pipeline is invalid"),
            },
        );
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    };
    // Step 3 (Device timeline): Initialize layout so it is a copy of this.[[layout]].[[bindGroupLayouts]][index].
    client.objects.insert(
        layout_id,
        Resource::BindGroupLayout(BindGroupLayoutResource {
            device: device_id,
            layout,
            bindings: Vec::new(),
            external_texture_bindings: Vec::new(),
            binding_usages: Vec::new(),
        }),
    );
}

fn external_texture_validation_message(view: &TextureViewResource) -> Option<String> {
    if !view.usage.contains(TextureUsages::TEXTURE_BINDING) {
        return Some(String::from(
            "external texture view usage lacks TEXTURE_BINDING",
        ));
    }
    if view.dimension != TextureViewDimension::D2 {
        return Some(String::from("external texture view dimension must be 2d"));
    }
    if view.mip_level_count != 1 {
        return Some(String::from(
            "external texture view mip level count must be 1",
        ));
    }
    if !matches!(
        view.format,
        TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm | TextureFormat::Rgba16Float
    ) {
        return Some(String::from(
            "external texture view format is not supported",
        ));
    }
    if view.sample_count != 1 {
        return Some(String::from("external texture sample count must be 1"));
    }
    None
}

fn create_external_texture(device: &wgpu::Device, view: &TextureViewResource) -> ExternalTexture {
    let descriptor = ExternalTextureDescriptor {
        label: None,
        width: view.width,
        height: view.height,
        format: ExternalTextureFormat::Rgba,
        yuv_conversion_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        gamut_conversion_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        src_transfer_function: ExternalTextureTransferFunction::default(),
        dst_transfer_function: ExternalTextureTransferFunction::default(),
        sample_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        load_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    device.create_external_texture(&descriptor, &[&view.view])
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgroup>
fn handle_create_bind_group(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    group_id: ObjectId,
    descriptor: BindGroupDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(group_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let limits be this.[[device]].[[limits]].
    // Step 2 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate bindGroup and return.
    // Note: this handler checks the layout and resource existence, buffer range
    // and external-texture view shape; the remaining binding requirements of
    // step 2 are left to wgpu::Device::create_bind_group validation.
    let device = state.borrow().device.clone();
    let (layout, external_texture_bindings, binding_usages) =
        match client.objects.get(&descriptor.layout) {
            Some(Resource::BindGroupLayout(layout)) if layout.device == device_id => (
                layout.layout.clone(),
                layout.external_texture_bindings.clone(),
                layout.binding_usages.clone(),
            ),
            _ => {
                dispatch_one_error(
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("bind group layout is invalid"),
                    },
                );
                client.objects.insert(group_id, Resource::Invalid);
                return;
            }
        };
    enum OwnedBindingResource {
        Buffer(wgpu::Buffer, u64, Option<wgpu::BufferSize>),
        Sampler(wgpu::Sampler),
        TextureView(TextureViewResource),
        ExternalTexture(usize),
    }
    let mut resources: Vec<OwnedBindingResource> = Vec::with_capacity(descriptor.entries.len());
    let mut external_textures: Vec<ExternalTexture> = Vec::new();
    let mut used_resources: Vec<ResourceUse> = Vec::new();
    let mut usage_scope = UsageScope::default();
    let mut validation_message = None;
    for entry in &descriptor.entries {
        let expects_external_texture = external_texture_bindings.contains(&entry.binding);
        match &entry.resource {
            BindGroupResourceDescriptor::Buffer {
                buffer,
                offset,
                size,
            } => match client.objects.get(buffer) {
                Some(Resource::Buffer(buffer_resource)) if buffer_resource.device == device_id => {
                    let effective_size = match size {
                        Some(size) => *size,
                        None => buffer_resource.size.saturating_sub(*offset),
                    };
                    let end = offset.saturating_add(effective_size);
                    if *offset > buffer_resource.size
                        || effective_size == 0
                        || end > buffer_resource.size
                    {
                        validation_message = Some(String::from(
                            "bind group buffer range is outside the buffer",
                        ));
                        break;
                    }
                    resources.push(OwnedBindingResource::Buffer(
                        buffer_resource.buffer.clone(),
                        *offset,
                        size.and_then(std::num::NonZeroU64::new),
                    ));
                    used_resources.push(ResourceUse::Buffer(*buffer));
                    if let Some((_, usage)) = binding_usages
                        .iter()
                        .find(|(binding, _)| *binding == entry.binding)
                    {
                        usage_scope.add(Subresource::Buffer(*buffer), *usage);
                    }
                }
                _ => {
                    validation_message = Some(String::from("bind group buffer is invalid"));
                    break;
                }
            },
            BindGroupResourceDescriptor::Sampler(sampler_id) => {
                match client.objects.get(sampler_id) {
                    Some(Resource::Sampler(sampler)) if sampler.device == device_id => {
                        resources.push(OwnedBindingResource::Sampler(sampler.sampler.clone()));
                    }
                    _ => {
                        validation_message = Some(String::from("bind group sampler is invalid"));
                        break;
                    }
                }
            }
            BindGroupResourceDescriptor::TextureView(view_id) => {
                match client.objects.get(view_id) {
                    Some(Resource::TextureView(view)) if view.device == device_id => {
                        used_resources.push(ResourceUse::Texture(view.texture));
                        if let Some((_, usage)) = binding_usages
                            .iter()
                            .find(|(binding, _)| *binding == entry.binding)
                        {
                            usage_scope.add(
                                Subresource::Texture {
                                    texture: view.texture,
                                    aspect: texture_aspect_label(view.aspect),
                                },
                                *usage,
                            );
                        }
                        if expects_external_texture {
                            if let Some(message) = external_texture_validation_message(view) {
                                validation_message = Some(message);
                                break;
                            }
                            let index = external_textures.len();
                            external_textures.push(create_external_texture(&device, view));
                            resources.push(OwnedBindingResource::ExternalTexture(index));
                        } else {
                            resources.push(OwnedBindingResource::TextureView(view.clone()));
                        }
                    }
                    _ => {
                        validation_message =
                            Some(String::from("bind group texture view is invalid"));
                        break;
                    }
                }
            }
            BindGroupResourceDescriptor::Texture(texture_id) => {
                match client.objects.get(texture_id) {
                    Some(Resource::Texture(texture)) if texture.device == device_id => {
                        let dimension = match texture.descriptor.dimension {
                            TextureDimension::D1 => TextureViewDimension::D1,
                            TextureDimension::D2 => TextureViewDimension::D2,
                            TextureDimension::D3 => TextureViewDimension::D3,
                        };
                        let view = TextureViewResource {
                            device: device_id,
                            texture: *texture_id,
                            view: texture
                                .texture
                                .create_view(&wgpu::TextureViewDescriptor::default()),
                            format: texture.descriptor.format,
                            aspect: TextureAspect::All,
                            dimension,
                            mip_level_count: texture.descriptor.mip_level_count,
                            sample_count: texture.descriptor.sample_count,
                            usage: texture.descriptor.usage,
                            width: texture.descriptor.size.width,
                            height: texture.descriptor.size.height,
                        };
                        used_resources.push(ResourceUse::Texture(*texture_id));
                        if let Some((_, usage)) = binding_usages
                            .iter()
                            .find(|(binding, _)| *binding == entry.binding)
                        {
                            usage_scope.add(
                                Subresource::Texture {
                                    texture: *texture_id,
                                    aspect: "all",
                                },
                                *usage,
                            );
                        }
                        if expects_external_texture {
                            if let Some(message) = external_texture_validation_message(&view) {
                                validation_message = Some(message);
                                break;
                            }
                            let index = external_textures.len();
                            external_textures.push(create_external_texture(&device, &view));
                            resources.push(OwnedBindingResource::ExternalTexture(index));
                        } else {
                            resources.push(OwnedBindingResource::TextureView(view));
                        }
                    }
                    _ => {
                        validation_message = Some(String::from("bind group texture is invalid"));
                        break;
                    }
                }
            }
        }
    }
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(group_id, Resource::Invalid);
        return;
    }
    let entries: Vec<wgpu::BindGroupEntry<'_>> = descriptor
        .entries
        .iter()
        .zip(resources.iter())
        .map(|(entry, resource)| wgpu::BindGroupEntry {
            binding: entry.binding,
            resource: match resource {
                OwnedBindingResource::Buffer(buffer, offset, size) => {
                    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer,
                        offset: *offset,
                        size: *size,
                    })
                }
                OwnedBindingResource::Sampler(sampler) => wgpu::BindingResource::Sampler(sampler),
                OwnedBindingResource::TextureView(view) => {
                    wgpu::BindingResource::TextureView(&view.view)
                }
                OwnedBindingResource::ExternalTexture(index) => {
                    wgpu::BindingResource::ExternalTexture(&external_textures[*index])
                }
            },
        })
        .collect();
    // Step 3 (Device timeline): Let bindGroup.[[layout]] = descriptor.layout.
    // Step 4 (Device timeline): Let bindGroup.[[entries]] = descriptor.entries.
    // Step 5 (Device timeline): Let bindGroup.[[usedResources]] = {}.
    // Step 6 (Device timeline): For each GPUBindGroupEntry bindingDescriptor in descriptor.entries: ...
    // Note: the layout, entries and external textures are held by the wgpu
    // bind group; [[prevalidatedSize]] is not modeled.
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: &layout,
        entries: &entries,
    });
    client.objects.insert(
        group_id,
        Resource::BindGroup(group, external_textures, used_resources, usage_scope),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createtexture>
fn handle_create_texture(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    texture_id: ObjectId,
    descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    canvas: Option<(CanvasId, CanvasAlphaMode)>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(texture_id, Resource::Invalid);
        return;
    };
    let (device, limits, features, lost) = {
        let state = state.borrow();
        (
            state.device.clone(),
            state.webgpu_limits.clone(),
            state.webgpu_features,
            state.lost,
        )
    };
    let usage_bits = descriptor.usage.bits();
    let usage = descriptor.usage;
    let size = descriptor.size;
    let dimension = descriptor.dimension;
    let format = descriptor.format;
    let format_features = format.guaranteed_format_features(features);
    let allowed_usages = format_features.allowed_usages;
    let invalid_usage_bits = usage_bits == 0 || usage_bits & !0x3f != 0;
    let mut validation_message = if lost {
        Some(String::from("device is lost"))
    } else if invalid_usage_bits {
        Some(String::from("texture usage is invalid"))
    } else if !allowed_usages.contains(usage) {
        Some(String::from("texture usage is not supported by the format"))
    } else if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
        Some(String::from("texture size must be greater than zero"))
    } else if descriptor.mip_level_count == 0 {
        Some(String::from(
            "texture mipLevelCount must be greater than zero",
        ))
    } else if descriptor.sample_count != 1 && descriptor.sample_count != 4 {
        Some(String::from("texture sampleCount must be 1 or 4"))
    } else {
        match dimension {
            wgpu::TextureDimension::D1 => {
                if size.width > limits.max_texture_dimension_1d
                    || size.height != 1
                    || size.depth_or_array_layers != 1
                    || descriptor.sample_count != 1
                    || format.is_compressed()
                    || format.is_depth_stencil_format()
                {
                    Some(String::from("1d texture descriptor is invalid"))
                } else {
                    None
                }
            }
            wgpu::TextureDimension::D2 => {
                if size.width > limits.max_texture_dimension_2d
                    || size.height > limits.max_texture_dimension_2d
                    || size.depth_or_array_layers > limits.max_texture_array_layers
                {
                    Some(String::from("texture size exceeds device limits"))
                } else {
                    None
                }
            }
            wgpu::TextureDimension::D3 => {
                if size.width > limits.max_texture_dimension_3d
                    || size.height > limits.max_texture_dimension_3d
                    || size.depth_or_array_layers > limits.max_texture_dimension_3d
                    || descriptor.sample_count != 1
                {
                    Some(String::from("3d texture descriptor is invalid"))
                } else {
                    None
                }
            }
        }
    };
    if validation_message.is_none()
        && descriptor.sample_count > 1
        && (descriptor.mip_level_count != 1
            || size.depth_or_array_layers != 1
            || usage.contains(wgpu::TextureUsages::STORAGE_BINDING)
            || !usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
            || !format_features.flags.sample_count_supported(4))
    {
        validation_message = Some(String::from("multisampled texture descriptor is invalid"));
    }
    if validation_message.is_none() {
        let max_mip_dimension = match dimension {
            wgpu::TextureDimension::D1 => 1,
            wgpu::TextureDimension::D2 => size.width.max(size.height),
            wgpu::TextureDimension::D3 => {
                size.width.max(size.height).max(size.depth_or_array_layers)
            }
        };
        let max_mip_levels = u32::BITS - max_mip_dimension.leading_zeros();
        if descriptor.mip_level_count > max_mip_levels {
            validation_message = Some(String::from("texture mipLevelCount exceeds maximum"));
        }
    }
    if validation_message.is_none() && usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
        if dimension == wgpu::TextureDimension::D1 {
            validation_message = Some(String::from("1d texture cannot be a render attachment"));
        } else if !allowed_usages.contains(wgpu::TextureUsages::RENDER_ATTACHMENT) {
            validation_message = Some(String::from("texture format is not renderable"));
        }
    }
    if validation_message.is_none()
        && usage.contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT)
        && (usage
            != wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
            || !descriptor.view_formats.is_empty()
            || dimension != wgpu::TextureDimension::D2
            || descriptor.mip_level_count != 1
            || size.depth_or_array_layers != 1)
    {
        validation_message = Some(String::from(
            "TRANSIENT_ATTACHMENT texture descriptor is invalid",
        ));
    }
    if validation_message.is_none() && format.is_compressed() {
        let (block_width, block_height) = format.block_dimensions();
        if !size.width.is_multiple_of(block_width) || !size.height.is_multiple_of(block_height) {
            validation_message = Some(String::from("compressed texture size is not block aligned"));
        }
    }
    if validation_message.is_none() {
        for view_format in &descriptor.view_formats {
            let compatible = *view_format == format
                || view_format.remove_srgb_suffix() == format.remove_srgb_suffix();
            if !compatible {
                validation_message = Some(String::from(
                    "texture view format is not compatible with the format",
                ));
                break;
            }
        }
    }
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate t and return.
    // Step 2 (Device timeline): Set t.[[viewFormats]] to descriptor.viewFormats.
    // Step 3 (Device timeline): Create a device allocation for t where each block has an equivalent texel representation to a block with a bit representation of zero. If the allocation fails without side-effects, generate an out-of-memory error, invalidate t, and return.
    // Note: this handler validates GPUTextureDescriptor; the allocation is
    // created by wgpu.
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(texture_id, Resource::Invalid);
        return;
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(descriptor.label.as_str()),
        size,
        mip_level_count: descriptor.mip_level_count,
        sample_count: descriptor.sample_count,
        dimension,
        format,
        usage,
        view_formats: &descriptor.view_formats,
    });
    client.objects.insert(
        texture_id,
        Resource::Texture(TextureResource {
            device: device_id,
            texture,
            descriptor,
            destroyed: false,
            canvas,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
fn handle_destroy_texture(client: &mut ContentTimeline, texture_id: ObjectId) {
    let destroyed = match client.objects.get_mut(&texture_id) {
        Some(Resource::Texture(texture)) if !texture.destroyed => {
            // Step 1 (Device timeline): Set this.[[destroyed]] to true.
            texture.destroyed = true;
            true
        }
        _ => false,
        // Note: wgpu rejects views of a destroyed texture, while WebGPU keeps
        // a destroyed texture valid to use with its device. The wgpu texture
        // stays alive until the object is released; submit checks `destroyed`
        // for command buffers that use it.
    };
    if destroyed {
        trace_event(
            client,
            "DestroyObject",
            vec![trace::trace_id(client.client, texture_id)],
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gputexture-createview>
fn handle_create_texture_view(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    texture_id: ObjectId,
    view_id: ObjectId,
    descriptor: TextureViewDescriptor<String>,
    swizzle: String,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(view_id, Resource::Invalid);
        return;
    };
    let view_resource = {
        let Some(Resource::Texture(texture)) = client.objects.get(&texture_id) else {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("texture view texture is invalid"),
                },
            );
            client.objects.insert(view_id, Resource::Invalid);
            return;
        };
        if texture.device != device_id {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("texture view texture belongs to another device"),
                },
            );
            client.objects.insert(view_id, Resource::Invalid);
            return;
        }
        let default_dimension = match texture.descriptor.dimension {
            TextureDimension::D1 => TextureViewDimension::D1,
            TextureDimension::D2 => {
                if texture.descriptor.size.depth_or_array_layers > 1 {
                    TextureViewDimension::D2Array
                } else {
                    TextureViewDimension::D2
                }
            }
            TextureDimension::D3 => TextureViewDimension::D3,
        };
        // Step 1 (Device timeline): Set descriptor to the result of resolving GPUTextureViewDescriptor defaults for this with descriptor.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate view and return.
        // Note: this handler resolves format, dimension, usage and mipLevelCount
        // and checks the swizzle feature and usage subset; the remaining step 2
        // checks (aspect, format/viewFormats, dimension/array-layer rules) are
        // left to wgpu's texture-view validation.
        if swizzle != "rgba" {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("texture-component-swizzle feature is not enabled"),
                },
            );
            client.objects.insert(view_id, Resource::Invalid);
            return;
        }
        let format = descriptor.format.unwrap_or(texture.descriptor.format);
        let dimension = descriptor.dimension.unwrap_or(default_dimension);
        let usage = match descriptor.usage {
            Some(usage) if !usage.is_empty() => {
                if !texture.descriptor.usage.contains(usage)
                    || (texture
                        .descriptor
                        .usage
                        .contains(TextureUsages::TRANSIENT_ATTACHMENT)
                        && usage != texture.descriptor.usage)
                {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("texture view usage is invalid"),
                        },
                    );
                    client.objects.insert(view_id, Resource::Invalid);
                    return;
                }
                usage
            }
            _ => texture.descriptor.usage,
        };
        let mip_level_count = descriptor.mip_level_count.unwrap_or_else(|| {
            texture
                .descriptor
                .mip_level_count
                .saturating_sub(descriptor.base_mip_level)
        });
        // Step 3 (Device timeline): Let view be a new GPUTextureView object.
        // Step 4 (Device timeline): Set view.[[texture]] to this.
        // Step 5 (Device timeline): Set view.[[descriptor]] to descriptor.
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some(descriptor.label.as_str()),
            format: descriptor.format,
            dimension: descriptor.dimension,
            usage: Some(usage),
            aspect: descriptor.aspect,
            base_mip_level: descriptor.base_mip_level,
            mip_level_count: descriptor.mip_level_count,
            base_array_layer: descriptor.base_array_layer,
            array_layer_count: descriptor.array_layer_count,
        });
        // Step 6 (Device timeline): If descriptor.usage contains RENDER_ATTACHMENT: Let renderExtent be compute render extent([this.width, this.height, this.depthOrArrayLayers], descriptor.baseMipLevel). Set view.[[renderExtent]] to renderExtent.
        // Note: renderExtent is not stored; the view record keeps the texture
        // width and height.
        TextureViewResource {
            device: device_id,
            texture: texture_id,
            view,
            format,
            aspect: descriptor.aspect,
            dimension,
            mip_level_count,
            sample_count: texture.descriptor.sample_count,
            usage,
            width: texture.descriptor.size.width,
            height: texture.descriptor.size.height,
        }
    };
    client
        .objects
        .insert(view_id, Resource::TextureView(view_resource));
}

/// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-configure>
fn handle_configure_canvas(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    format: TextureFormat,
    view_formats: Vec<TextureFormat>,
    width: u32,
    height: u32,
) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    // Step 1 (Device timeline): If any of the following requirements are unmet, generate a validation error and return.
    let max_texture_dimension_2d = state.borrow().webgpu_limits.max_texture_dimension_2d;
    let mut validation_message = None;
    for view_format in &view_formats {
        if !texture_view_format_compatible(format, *view_format) {
            validation_message = Some(String::from(
                "canvas viewFormats are not compatible with format",
            ));
            break;
        }
    }
    if validation_message.is_none()
        && (width > max_texture_dimension_2d || height > max_texture_dimension_2d)
    {
        validation_message = Some(String::from("canvas size exceeds maxTextureDimension2D"));
    }
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createsampler>
fn handle_create_sampler(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    sampler_id: ObjectId,
    descriptor: SamplerDescriptor<String>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(sampler_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate s and return.
    // Step 2 (Device timeline): Set s.[[descriptor]] to descriptor.
    // Step 3 (Device timeline): Set s.[[isComparison]] to false if the compare attribute of s.[[descriptor]] is null or undefined. Otherwise, set it to true.
    // Step 4 (Device timeline): Set s.[[isFiltering]] to false if none of minFilter, magFilter, or mipmapFilter has the value of "linear". Otherwise, set it to true.
    // Note: the step 1 checks are left to wgpu's sampler validation (errors
    // surface through the device error handler); the sampler descriptor is
    // held by the wgpu sampler and isComparison/isFiltering are not modeled.
    let device = state.borrow().device.clone();
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(descriptor.label.as_str()),
        address_mode_u: descriptor.address_mode_u,
        address_mode_v: descriptor.address_mode_v,
        address_mode_w: descriptor.address_mode_w,
        mag_filter: descriptor.mag_filter,
        min_filter: descriptor.min_filter,
        mipmap_filter: descriptor.mipmap_filter,
        lod_min_clamp: descriptor.lod_min_clamp,
        lod_max_clamp: descriptor.lod_max_clamp,
        compare: descriptor.compare,
        anisotropy_clamp: descriptor.anisotropy_clamp,
        border_color: None,
    });
    client.objects.insert(
        sampler_id,
        Resource::Sampler(SamplerResource {
            device: device_id,
            sampler,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgrouplayout>
fn handle_create_bind_group_layout(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    layout_id: ObjectId,
    descriptor: BindGroupLayoutDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate layout and return.
    // Note: this handler checks that each entry provides exactly one binding
    // type; the remaining step 1 checks are validated by
    // wgpu::Device::create_bind_group_layout and surface through the device
    // error handler.
    if descriptor
        .entries
        .iter()
        .any(|entry| entry.binding_type_count != 1)
    {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from(
                    "exactly one of buffer, sampler, texture, storageTexture, or externalTexture must be specified",
                ),
            },
        );
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    }
    let features = state.borrow().webgpu_features;
    for entry in &descriptor.entries {
        if let BindingType::StorageTexture { access, format, .. } = entry.entry.ty {
            let format_features = format.guaranteed_format_features(features);
            let supported = format_features
                .allowed_usages
                .contains(TextureUsages::STORAGE_BINDING)
                && match access {
                    wgpu::StorageTextureAccess::WriteOnly => format_features
                        .flags
                        .contains(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY),
                    wgpu::StorageTextureAccess::ReadOnly => format_features
                        .flags
                        .contains(TextureFormatFeatureFlags::STORAGE_READ_ONLY),
                    wgpu::StorageTextureAccess::ReadWrite => format_features
                        .flags
                        .contains(TextureFormatFeatureFlags::STORAGE_READ_WRITE),
                    _ => false,
                };
            if !supported {
                dispatch_one_error(
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from(
                            "storage texture format does not support the requested access",
                        ),
                    },
                );
                client.objects.insert(layout_id, Resource::Invalid);
                return;
            }
        }
    }
    let entries: Vec<BindGroupLayoutEntry> =
        descriptor.entries.iter().map(|entry| entry.entry).collect();
    let bindings = entries.iter().map(|entry| entry.binding).collect();
    let external_texture_bindings = entries
        .iter()
        .filter(|entry| matches!(entry.ty, BindingType::ExternalTexture))
        .map(|entry| entry.binding)
        .collect();
    let binding_usages = entries
        .iter()
        .filter_map(|entry| binding_entry_usage(entry).map(|usage| (entry.binding, usage)))
        .collect();
    let device = state.borrow().device.clone();
    // Step 2 (Device timeline): Set layout.[[descriptor]] to descriptor.
    // Step 3 (Device timeline): Set layout.[[dynamicOffsetCount]] to the number of entries in descriptor where buffer is provided and buffer.hasDynamicOffset is true.
    // Step 4 (Device timeline): Set layout.[[exclusivePipeline]] to null.
    // Step 5 (Device timeline): For each GPUBindGroupLayoutEntry entry in descriptor.entries: Insert entry into layout.[[entryMap]] with the key of entry.binding.
    // Note: the wgpu layout holds the descriptor and entries; external texture
    // binding ids are tracked separately.
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(descriptor.label.as_str()),
        entries: &entries,
    });
    client.objects.insert(
        layout_id,
        Resource::BindGroupLayout(BindGroupLayoutResource {
            device: device_id,
            layout,
            bindings,
            external_texture_bindings,
            binding_usages,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createpipelinelayout>
fn handle_create_pipeline_layout(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    layout_id: ObjectId,
    descriptor: PipelineLayoutDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let limits be this.[[device]].[[limits]].
    // Step 2 (Device timeline): Let bindGroupLayouts be a list of null GPUBindGroupLayouts with size equal to limits.maxBindGroups.
    // Step 5 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate pl and return.
    // Note: this handler checks the bindGroupLayouts size, layout validity and
    // immediateSize; the binding-slot and exclusivePipeline requirements of
    // step 5 are left to wgpu's pipeline-layout validation.
    let max_bind_groups = state.borrow().webgpu_limits.max_bind_groups as usize;
    let max_immediate_size = state.borrow().webgpu_limits.max_immediate_size;
    if !descriptor.immediate_size.is_multiple_of(4)
        || descriptor.immediate_size > max_immediate_size
    {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("pipeline layout immediateSize is invalid"),
            },
        );
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    }
    if descriptor.bind_group_layouts.len() > max_bind_groups {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("too many bind group layouts in pipeline layout"),
            },
        );
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    }
    let mut layouts = Vec::with_capacity(descriptor.bind_group_layouts.len());
    for layout in &descriptor.bind_group_layouts {
        let Some(layout) = layout else {
            layouts.push(None);
            continue;
        };
        match client.objects.get(layout) {
            Some(Resource::BindGroupLayout(layout)) if layout.device == device_id => {
                layouts.push(Some(layout.layout.clone()));
            }
            _ => {
                dispatch_one_error(
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("pipeline layout bind group layout is invalid"),
                    },
                );
                client.objects.insert(layout_id, Resource::Invalid);
                return;
            }
        }
    }
    let device = state.borrow().device.clone();
    let layout_refs: Vec<Option<&wgpu::BindGroupLayout>> =
        layouts.iter().map(|layout| layout.as_ref()).collect();
    // Step 3 (Device timeline): For each bindGroupLayout at index i in descriptor.bindGroupLayouts: If bindGroupLayout is not null and bindGroupLayout.[[descriptor]].entries is not empty: Set bindGroupLayouts[i] to bindGroupLayout.
    // Step 4 (Device timeline): Let allEntries be the result of concatenating bgl.[[descriptor]].entries for all non-null bgl in bindGroupLayouts.
    // Step 6 (Device timeline): Set the pl.[[bindGroupLayouts]] to bindGroupLayouts.
    // Step 7 (Device timeline): Set the pl.[[immediateSize]] to descriptor.immediateSize.
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(descriptor.label.as_str()),
        bind_group_layouts: &layout_refs,
        immediate_size: descriptor.immediate_size,
    });
    client.objects.insert(
        layout_id,
        Resource::PipelineLayout(PipelineLayoutResource {
            device: device_id,
            layout,
            bind_group_layouts: descriptor.bind_group_layouts,
            immediate_size: descriptor.immediate_size,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gputexturedescriptor-viewformats>
fn texture_view_format_compatible(format: TextureFormat, view_format: TextureFormat) -> bool {
    // Two GPUTextureFormats format and viewFormat are texture view format compatible on a given device if:
    // Step 1: format equals viewFormat, or
    if format == view_format {
        return true;
    }
    // Step 2: format and viewFormat differ only in whether they are srgb formats (have the -srgb suffix) and device.[[features]] contains "core-features-and-limits".
    // Note: formal-web devices expose "core-features-and-limits".
    matches!(
        (format, view_format),
        (TextureFormat::Rgba8Unorm, TextureFormat::Rgba8UnormSrgb)
            | (TextureFormat::Rgba8UnormSrgb, TextureFormat::Rgba8Unorm)
            | (TextureFormat::Bgra8Unorm, TextureFormat::Bgra8UnormSrgb)
            | (TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm)
    )
}

/// <https://www.w3.org/TR/webgpu/#plain-color-formats>
fn texture_format_is_color_renderable(format: TextureFormat) -> bool {
    format.target_pixel_byte_cost().is_some()
        && !matches!(
            format,
            TextureFormat::R8Snorm | TextureFormat::Rg8Snorm | TextureFormat::Rgba8Snorm
        )
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-calculating-color-attachment-bytes-per-sample>
fn color_attachment_bytes_per_sample(formats: &[Option<TextureFormat>]) -> u32 {
    // Step 1: Let total be 0.
    let mut total = 0u32;
    // Step 2: For each non-null format in formats
    for format in formats.iter().flatten() {
        // Step 2.1: Assert: format is a color renderable format.
        let Some(byte_cost) = format.target_pixel_byte_cost() else {
            continue;
        };
        let alignment = format.target_component_alignment().unwrap_or(1);
        // Step 2.2: Let renderTargetPixelByteCost be the render target pixel byte cost of format.
        // Step 2.3: Let renderTargetComponentAlignment be the render target component alignment of format.
        // Step 2.4: Round total up to the smallest multiple of renderTargetComponentAlignment greater than or equal to total.
        total = total.div_ceil(alignment) * alignment;
        // Step 2.5: Add renderTargetPixelByteCost to total.
        total = total.saturating_add(byte_cost);
    }
    // Step 3: Return total.
    total
}

struct PreparedRenderPipeline {
    pipeline: wgpu::RenderPipeline,
    immediate_slots_used: naga::valid::ImmediateSlots,
    immediate_size: u32,
}

fn alpha_to_coverage_format_has_alpha(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
            | TextureFormat::Rgb10a2Unorm
            | TextureFormat::Rgb10a2Uint
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba16Sint
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba32Uint
            | TextureFormat::Rgba32Sint
            | TextureFormat::Rgba32Float
    )
}

fn derived_bind_group_count(reflections: &[&shader_validation::PipelineReflection]) -> usize {
    reflections
        .iter()
        .flat_map(|reflection| reflection.resources.iter())
        .map(|resource| resource.group as usize + 1)
        .max()
        .unwrap_or(0)
}

fn build_render_pipeline(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &RenderPipelineDescriptor,
) -> Result<PreparedRenderPipeline, GpuErrorData> {
    let validation_error = |message: String| GpuErrorData {
        kind: GpuErrorKind::Validation,
        message,
    };
    let (device, limits, features) = {
        let state = state.borrow();
        (
            state.device.clone(),
            state.webgpu_limits.clone(),
            state.webgpu_features,
        )
    };
    if let Some(fragment) = &descriptor.fragment {
        for target in fragment.targets.iter().flatten() {
            let required = target.format.required_features();
            if !required.is_empty() && !features.contains(required) {
                return Err(validation_error(format!(
                    "fragment target format {:?} requires an unsupported feature",
                    target.format
                )));
            }
        }
    }
    if let Some(depth_stencil) = &descriptor.depth_stencil {
        let required = depth_stencil.format.required_features();
        if !required.is_empty() && !features.contains(required) {
            return Err(validation_error(format!(
                "depth stencil format {:?} requires an unsupported feature",
                depth_stencil.format
            )));
        }
    }
    if descriptor.vertex.buffers.len() as u32 > limits.max_vertex_buffers {
        return Err(validation_error(String::from(
            "vertex state exceeds maxVertexBuffers",
        )));
    }
    if descriptor.multisample.count != 1 && descriptor.multisample.count != 4 {
        return Err(validation_error(String::from(
            "multisample.count must be 1 or 4",
        )));
    }
    if let Some(fragment) = &descriptor.fragment {
        let non_null_targets = fragment
            .targets
            .iter()
            .filter(|target| target.is_some())
            .count() as u32;
        if non_null_targets > limits.max_color_attachments {
            return Err(validation_error(String::from(
                "fragment state exceeds maxColorAttachments",
            )));
        }
        let formats: Vec<Option<TextureFormat>> = fragment
            .targets
            .iter()
            .map(|target| target.as_ref().map(|target| target.format))
            .collect();
        if color_attachment_bytes_per_sample(&formats)
            > limits.max_color_attachment_bytes_per_sample
        {
            return Err(validation_error(String::from(
                "fragment state exceeds maxColorAttachmentBytesPerSample",
            )));
        }
    }
    if descriptor.multisample.alpha_to_coverage_enabled {
        if descriptor.multisample.count <= 1 {
            return Err(validation_error(String::from(
                "alphaToCoverage requires multisample.count greater than 1",
            )));
        }
        let has_first_target = descriptor
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.targets.first())
            .is_some_and(Option::is_some);
        if !has_first_target {
            return Err(validation_error(String::from(
                "alphaToCoverage requires a fragment stage with a first color target",
            )));
        }
        if let Some(format) = descriptor
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.targets.first())
            .and_then(|target| target.as_ref())
            .map(|target| target.format)
        {
            let blendable = format
                .guaranteed_format_features(features)
                .flags
                .contains(TextureFormatFeatureFlags::BLENDABLE);
            if !blendable || !alpha_to_coverage_format_has_alpha(format) {
                return Err(validation_error(String::from(
                    "alphaToCoverage requires a blendable first target format with alpha",
                )));
            }
        }
    }

    let vertex_parsed = parsed_shader_module(client, descriptor.vertex.module, device_id)
        .map_err(validation_error)?;
    let vertex_module = wgpu_shader_module(client, descriptor.vertex.module, device_id)
        .map_err(validation_error)?;
    let vertex_reflection = shader_validation::reflect_entry_point(
        &vertex_parsed,
        naga::ShaderStage::Vertex,
        descriptor.vertex.entry_point.as_deref(),
        &descriptor.vertex.constants,
    )
    .map_err(validation_error)?;

    let fragment_parsed = match &descriptor.fragment {
        Some(fragment) => Some(
            parsed_shader_module(client, fragment.module, device_id).map_err(validation_error)?,
        ),
        None => None,
    };
    let fragment_module = match &descriptor.fragment {
        Some(fragment) => {
            Some(wgpu_shader_module(client, fragment.module, device_id).map_err(validation_error)?)
        }
        None => None,
    };
    let fragment_reflection = match (&descriptor.fragment, &fragment_parsed) {
        (Some(fragment), Some(parsed)) => Some(
            shader_validation::reflect_entry_point(
                parsed,
                naga::ShaderStage::Fragment,
                fragment.entry_point.as_deref(),
                &fragment.constants,
            )
            .map_err(validation_error)?,
        ),
        _ => None,
    };

    let layout =
        resolve_pipeline_layout(client, device_id, descriptor.layout).map_err(validation_error)?;
    let mut reflections = vec![&vertex_reflection];
    if let Some(fragment_reflection) = &fragment_reflection {
        reflections.push(fragment_reflection);
    }
    let reflection_layout = layout_reflection(&layout);
    shader_validation::validate_shader_bindings(
        &reflections,
        reflection_layout.as_ref(),
        limits.max_bind_groups,
    )
    .map_err(validation_error)?;
    shader_validation::validate_storage_texture_access(&reflections, features)
        .map_err(validation_error)?;

    let vertex_buffer_count = descriptor
        .vertex
        .buffers
        .iter()
        .rposition(|buffer| buffer.is_some())
        .map_or(0, |index| index + 1) as u32;
    let bind_group_count = match descriptor.layout {
        Some(_) => layout.bind_group_count as u32,
        None => derived_bind_group_count(&reflections) as u32,
    };
    if bind_group_count + vertex_buffer_count > limits.max_bind_groups_plus_vertex_buffers {
        return Err(validation_error(String::from(
            "bind groups plus vertex buffers exceed maxBindGroupsPlusVertexBuffers",
        )));
    }

    if let (Some(fragment), Some(fragment_reflection)) =
        (&descriptor.fragment, &fragment_reflection)
    {
        shader_validation::validate_fragment_outputs(
            fragment_reflection,
            &fragment.targets,
            limits.max_color_attachments,
            features,
        )
        .map_err(validation_error)?;
        if descriptor.multisample.alpha_to_coverage_enabled
            && fragment_reflection.has_builtin_output(naga::BuiltIn::SampleMask)
        {
            return Err(validation_error(String::from(
                "alphaToCoverage cannot be used with a sample_mask shader output",
            )));
        }
        if fragment_reflection.has_builtin_output(naga::BuiltIn::FragDepth)
            && !descriptor
                .depth_stencil
                .as_ref()
                .is_some_and(|depth_stencil| depth_stencil.format.has_depth_aspect())
        {
            return Err(validation_error(String::from(
                "frag_depth output requires a depthStencil format with a depth aspect",
            )));
        }
        shader_validation::validate_inter_stage(&vertex_reflection, fragment_reflection, &limits)
            .map_err(validation_error)?;
    }

    let layout_for_wgpu = layout.layout.clone();
    let vertex_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = descriptor
        .vertex
        .buffers
        .iter()
        .map(|buffer| {
            buffer.as_ref().map(|buffer| wgpu::VertexBufferLayout {
                array_stride: buffer.array_stride,
                step_mode: buffer.step_mode,
                attributes: &buffer.attributes,
            })
        })
        .collect();
    let vertex_constants: Vec<(&str, f64)> = descriptor
        .vertex
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let fragment_constants: Vec<(&str, f64)> = descriptor
        .fragment
        .as_ref()
        .map(|fragment| {
            fragment
                .constants
                .iter()
                .map(|(name, value)| (name.as_str(), *value))
                .collect()
        })
        .unwrap_or_default();
    let fragment_state = descriptor
        .fragment
        .as_ref()
        .map(|fragment| wgpu::FragmentState {
            module: fragment_module.as_ref().expect("validated fragment module"),
            entry_point: fragment.entry_point.as_deref(),
            compilation_options: PipelineCompilationOptions {
                constants: &fragment_constants,
                zero_initialize_workgroup_memory: true,
            },
            targets: &fragment.targets,
        });
    let wgpu_pipeline_descriptor = wgpu::RenderPipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: layout_for_wgpu.as_ref(),
        vertex: wgpu::VertexState {
            module: &vertex_module,
            entry_point: descriptor.vertex.entry_point.as_deref(),
            compilation_options: PipelineCompilationOptions {
                constants: &vertex_constants,
                zero_initialize_workgroup_memory: true,
            },
            buffers: &vertex_buffers,
        },
        primitive: descriptor.primitive,
        depth_stencil: descriptor.depth_stencil.clone(),
        multisample: descriptor.multisample,
        fragment: fragment_state,
        multiview_mask: None,
        cache: None,
    };
    let has_snorm_10_10_10_2 = descriptor
        .vertex
        .buffers
        .iter()
        .flatten()
        .any(|buffer| !buffer.snorm_10_10_10_2_locations.is_empty());
    let pipeline = if has_snorm_10_10_10_2 {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_render_pipeline(&wgpu_pipeline_descriptor);
        if let Some(error) = pollster::block_on(guard.pop()) {
            return Err(describe_wgpu_error(error));
        }
        drop(pipeline);
        return Err(validation_error(String::from(
            "snorm10-10-10-2 vertex format is not supported by the backend",
        )));
    } else {
        device.create_render_pipeline(&wgpu_pipeline_descriptor)
    };
    let immediate_slots_used = reflections.iter().fold(
        naga::valid::ImmediateSlots::default(),
        |used, reflection| used | reflection.immediate_slots_used,
    );
    let immediate_size = layout.immediate_size.unwrap_or_else(|| {
        reflections
            .iter()
            .map(|reflection| round_up_4(reflection.immediate_required_size))
            .max()
            .unwrap_or(0)
    });
    Ok(PreparedRenderPipeline {
        pipeline,
        immediate_slots_used,
        immediate_size,
    })
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipeline>
fn handle_create_render_pipeline(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    descriptor: Box<RenderPipelineDescriptor>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let layout be a new default pipeline layout for pipeline if descriptor.layout is "auto", and descriptor.layout otherwise.
    // Step 2 (Device timeline): All of the requirements in the following steps must be met. If any are unmet, generate a validation error, invalidate pipeline, and return.
    // Note: step 2.4 (maxBindGroupsPlusVertexBuffers) and the shader
    // validation rules run in build_render_pipeline before wgpu creation.
    let prepared = match build_render_pipeline(client, &state, device_id, &descriptor) {
        Ok(prepared) => prepared,
        Err(error) => {
            dispatch_one_error(client, device_id, &state, error);
            client.objects.insert(pipeline_id, Resource::Invalid);
            return;
        }
    };
    // Step 3 (Device timeline): If any pipeline-creation uncategorized errors result from the implementation of pipeline creation, generate an internal error, invalidate pipeline and return.
    // Step 4 (Device timeline): Set pipeline.[[descriptor]] to descriptor.
    // Step 5 (Device timeline): Set pipeline.[[writesDepth]] to false.
    // Step 6 (Device timeline): Set pipeline.[[writesStencil]] to false.
    // Step 7 (Device timeline): Let depthStencil be descriptor.depthStencil.
    // Step 8 (Device timeline): If depthStencil is not null: ... Set pipeline.[[writesDepth]] ... Set pipeline.[[writesStencil]] ...
    // Step 9 (Device timeline): Set pipeline.[[layout]] to layout.
    // Note: writesDepth, writesStencil and [[descriptor]] are held by the wgpu
    // pipeline.
    let vertex_buffers = descriptor.vertex.buffers.clone();
    client.objects.insert(
        pipeline_id,
        Resource::RenderPipeline(RenderPipelineResource {
            pipeline: prepared.pipeline,
            vertex_buffers,
            immediate_slots_used: prepared.immediate_slots_used,
            immediate_size: prepared.immediate_size,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
fn handle_create_render_pipeline_async(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    request: RequestId,
    descriptor: Box<RenderPipelineDescriptor>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::RenderPipeline {
                request,
                result: RenderPipelineResult::Lost,
            },
        );
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): Let pipeline be a new GPURenderPipeline created as if this.createRenderPipeline() was called with descriptor, except capturing any errors as error, rather than dispatching them to the device.
    let dependencies: Vec<ObjectId> = descriptor
        .layout
        .into_iter()
        .chain([descriptor.vertex.module])
        .chain(descriptor.fragment.as_ref().map(|fragment| fragment.module))
        .collect();
    let creation = if state.borrow().lost {
        Err(RenderPipelineResult::Lost)
    } else {
        match build_render_pipeline(client, &state, device_id, &descriptor) {
            Ok(prepared) => {
                let errors = drain_wgpu_errors(&state);
                match errors.into_iter().next() {
                    Some(first) => Err(RenderPipelineResult::ValidationError(describe_wgpu_error(
                        first,
                    ))),
                    None => Ok(prepared),
                }
            }
            Err(error) => Err(RenderPipelineResult::ValidationError(error)),
        }
    };
    let (resource, result) = match creation {
        Ok(prepared) => (
            Resource::RenderPipeline(RenderPipelineResource {
                pipeline: prepared.pipeline,
                vertex_buffers: descriptor.vertex.buffers.clone(),
                immediate_slots_used: prepared.immediate_slots_used,
                immediate_size: prepared.immediate_size,
            }),
            RenderPipelineResult::Created,
        ),
        Err(result) => (Resource::Invalid, result),
    };
    // Step 2 (Device timeline): Let event occur upon the (successful or unsuccessful) completion of pipeline creation for pipeline.
    // Step 3 (Device timeline): Listen for timeline event event on this.[[device]], handled by the subsequent steps on the device timeline of this.
    // Note: wgpu pipeline creation completes synchronously on this device
    // timeline, so the event is already complete and the subsequent device
    // timeline steps run now.
    client.objects.insert(pipeline_id, resource);
    // Step 1 (Device timeline): If pipeline is valid or this is lost:
    // Step 1.1 (Device timeline): Issue the following steps on contentTimeline:
    // Step 1.1.1 (Content timeline): Resolve promise with pipeline.
    // Step 1.2 (Device timeline): Return.
    // Step 2 (Device timeline): If pipeline is invalid and error is an internal error, issue the following steps on contentTimeline, and return.
    // Step 2.1 (Content timeline): Reject promise with a GPUPipelineError with reason "internal".
    // Step 3 (Device timeline): If pipeline is invalid and error is a validation error, issue the following steps on contentTimeline, and return.
    // Step 3.1 (Content timeline): Reject promise with a GPUPipelineError with reason "validation".
    // Note: content selects the promise outcome from the result; Lost resolves
    // with the pipeline object and ValidationError carries the error kind that
    // selects the GPUPipelineError reason.
    let errored = matches!(&result, RenderPipelineResult::ValidationError(_));
    let outcome = match &result {
        RenderPipelineResult::Created => "created",
        RenderPipelineResult::Lost => "lost",
        RenderPipelineResult::ValidationError(error) => {
            if error.kind == GpuErrorKind::Validation {
                "validation-error"
            } else {
                "internal-error"
            }
        }
    };
    let mut create_args = vec![
        trace::trace_id(client.client, pipeline_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("renderPipeline"),
    ];
    create_args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", create_args);
    trace_event(
        client,
        "PipelineComplete",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            String::from(outcome),
        ],
    );
    client.error_generated.set(errored);
    client.queue_global_task_for_gpudevice(
        device_id,
        ContentTimelineSteps::RenderPipeline { request, result },
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createqueryset>
fn handle_create_query_set(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    query_set_id: ObjectId,
    descriptor: QuerySetDescriptor<String>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(query_set_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following requirements are unmet, generate a validation error, invalidate q and return.
    let (lost, count_valid) = {
        let state = state.borrow();
        (state.lost, descriptor.count <= 4096)
    };
    let validation_message = if lost {
        Some(String::from("device is lost"))
    } else if !count_valid {
        Some(String::from("query set count exceeds 4096"))
    } else {
        None
    };
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(query_set_id, Resource::Invalid);
        return;
    }
    // Step 2 (Device timeline): Create a device allocation for q where each entry in the query set is zero. If the allocation fails without side-effects, generate an out-of-memory error, invalidate q, and return.
    // Note: this handler clamps the wgpu query count to at least 1 and leaves
    // allocation errors to wgpu's device error handler.
    let device = state.borrow().device.clone();
    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some(descriptor.label.as_str()),
        ty: descriptor.ty,
        count: descriptor.count.max(1),
    });
    client.objects.insert(
        query_set_id,
        Resource::QuerySet(QuerySetResource {
            device: device_id,
            query_set,
            ty: descriptor.ty,
            count: descriptor.count,
            destroyed: false,
        }),
    );
}

#[allow(clippy::too_many_arguments)]
/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
fn handle_write_texture(
    client: &mut ContentTimeline,
    queue_id: ObjectId,
    destination: TexelCopyTextureInfo<ObjectId>,
    data_shmem_key: usize,
    data_len: usize,
    layout: wgpu::TexelCopyBufferLayout,
    size: wgpu::Extent3d,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    let Some(state) = queue_device(client, queue_id) else {
        return;
    };
    let device_id = match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => *device,
        _ => return,
    };
    flush_device(&state);
    if state.borrow().lost {
        return;
    }
    // Step 1 (Device timeline): Let aligned be false.
    // Step 2 (Device timeline): Let dataLength be dataBytes.length.
    // Step 3 (Device timeline): If any of the following conditions are unsatisfied, generate a validation error and return. destination.texture.[[destroyed]] is false. validating texture buffer copy(destination, dataLayout, dataLength, size, COPY_DST, aligned) returns true.
    // Note: this handler checks the destination object, its destroyed state and
    // device, and the data length; the texture-buffer-copy validation of step 3
    // is left to wgpu::Queue::write_texture.
    let Some(Resource::Texture(texture)) = client.objects.get(&destination.texture) else {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("writeTexture destination is invalid"),
            },
        );
        return;
    };
    if texture.destroyed || texture.device != device_id {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("writeTexture destination texture is invalid"),
            },
        );
        return;
    }
    let Some(region) = shmem_regions.get(&data_shmem_key) else {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("writeTexture data is missing"),
            },
        );
        return;
    };
    let bytes = region.as_slice();
    if data_len > bytes.len() {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("writeTexture data length is invalid"),
            },
        );
        return;
    }
    // Step 4 (Device timeline): Issue the subsequent steps on the Queue timeline of this.
    // Step 1 (Queue timeline): Let blockWidth be the texel block width of destination.texture.
    // Step 2 (Queue timeline): Let blockHeight be the texel block height of destination.texture.
    // Step 3 (Queue timeline): Let dstOrigin be destination.origin;
    // Step 4 (Queue timeline): Let dstBlockOriginX be (dstOrigin.x ÷ blockWidth).
    // Step 5 (Queue timeline): Let dstBlockOriginY be (dstOrigin.y ÷ blockHeight).
    // Step 6 (Queue timeline): Let blockColumns be (copySize.width ÷ blockWidth).
    // Step 7 (Queue timeline): Let blockRows be (copySize.height ÷ blockHeight).
    // Step 8 (Queue timeline): Assert that dstBlockOriginX, dstBlockOriginY, blockColumns, and blockRows are integers.
    // Step 9 (Queue timeline): For each z in the range [0, copySize.depthOrArrayLayers − 1]: ... Set texel block ... to be an equivalent texel representation to the texel block described by dataBytes at offset blockOffset.
    // Note: wgpu::Queue::write_texture performs these queue-timeline texel
    // copies; flush_device ensures earlier submissions precede the write.
    state.borrow().queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture.texture,
            mip_level: destination.mip_level,
            origin: destination.origin,
            aspect: destination.aspect,
        },
        &bytes[..data_len],
        layout,
        size,
    );
}

fn ensure_blit_pipelines(state: &Rc<RefCell<DeviceState>>) -> bool {
    if state.borrow().blit.is_some() {
        return true;
    }
    let device = state.borrow().device.clone();
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("webgpu-canvas-blit"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@group(0) @binding(0) var source: texture_2d<f32>;

@fragment
fn fs_opaque(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(source, vec2<i32>(position.xy), 0);
    return vec4<f32>(color.rgb, 1.0);
}

@fragment
fn fs_premultiplied(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(source, vec2<i32>(position.xy), 0);
}

@fragment
fn fs_unpremultiplied(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(source, vec2<i32>(position.xy), 0);
    return vec4<f32>(color.rgb * color.a, color.a);
}
"#
            .into(),
        ),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgpu-canvas-blit-bindings"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("webgpu-canvas-blit-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let make_pipeline = |entry_point: &'static str, label: &'static str| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipelines = BlitPipelines {
        bind_group_layout,
        opaque: make_pipeline("fs_opaque", "webgpu-canvas-blit-opaque"),
        premultiplied: make_pipeline("fs_premultiplied", "webgpu-canvas-blit-premultiplied"),
        unpremultiplied: make_pipeline("fs_unpremultiplied", "webgpu-canvas-blit-unpremultiplied"),
    };
    state.borrow_mut().blit = Some(pipelines);
    true
}

fn record_canvas_blit(
    state: &Rc<RefCell<DeviceState>>,
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    target: &wgpu::TextureView,
    width: u32,
    height: u32,
    alpha_mode: CanvasAlphaMode,
) {
    if !ensure_blit_pipelines(state) {
        return;
    }
    let (device, bind_group_layout, pipeline) = {
        let guard = state.borrow();
        let Some(blit) = guard.blit.as_ref() else {
            return;
        };
        (
            guard.device.clone(),
            blit.bind_group_layout.clone(),
            match alpha_mode {
                CanvasAlphaMode::Opaque => blit.opaque.clone(),
                CanvasAlphaMode::Premultiplied => blit.premultiplied.clone(),
                CanvasAlphaMode::Unpremultiplied => blit.unpremultiplied.clone(),
            },
        )
    };
    let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("webgpu-canvas-blit-bind-group"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&source_view),
        }],
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("webgpu-canvas-blit-pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
    pass.draw(0..3, 0..1);
}

struct CanvasPresentItem {
    /// The canvas the message refers to.
    canvas_id: CanvasId,
    /// The presentation sequence number.
    presentation: u64,
    /// The backend texture.
    texture: wgpu::Texture,
    /// The width in pixels.
    width: u32,
    /// The height in pixels.
    height: u32,
    /// The `alpha_mode` field.
    alpha_mode: CanvasAlphaMode,
}

fn send_presentation_failure(
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    canvas_id: CanvasId,
    presentation: u64,
) {
    if let Err(send_error) = presentation_tx.send(WebGpuPresentationEvent {
        canvas_id,
        presentation,
        surface: None,
    }) {
        error!("[webgpu] failed to deliver presentation failure: {send_error}");
    }
}

/// Blits each presented canvas texture into a presentation surface and submits
/// the blit; not a WebGPU spec algorithm.
fn handle_present(
    event_tx: &Sender<BackendEvent>,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    client: &mut ContentTimeline,
    presentations: Vec<CanvasPresentationData>,
) {
    let mut groups: HashMap<ObjectId, Vec<CanvasPresentItem>> = HashMap::new();
    for presentation in presentations {
        let item = match client.objects.get(&presentation.texture) {
            Some(Resource::Texture(texture))
                if !texture.destroyed
                    && texture
                        .canvas
                        .as_ref()
                        .is_some_and(|(canvas_id, _)| *canvas_id == presentation.canvas_id) =>
            {
                let alpha_mode = texture
                    .canvas
                    .as_ref()
                    .map(|(_, mode)| *mode)
                    .unwrap_or(CanvasAlphaMode::Opaque);
                let width = texture.descriptor.size.width.max(1);
                let height = texture.descriptor.size.height.max(1);
                let supported_format = matches!(
                    texture.descriptor.format,
                    wgpu::TextureFormat::Rgba8Unorm
                        | wgpu::TextureFormat::Rgba8UnormSrgb
                        | wgpu::TextureFormat::Bgra8Unorm
                        | wgpu::TextureFormat::Bgra8UnormSrgb
                );
                if !supported_format {
                    None
                } else {
                    Some((
                        texture.device,
                        CanvasPresentItem {
                            canvas_id: presentation.canvas_id,
                            presentation: presentation.presentation,
                            texture: texture.texture.clone(),
                            width,
                            height,
                            alpha_mode,
                        },
                    ))
                }
            }
            _ => None,
        };
        match item {
            Some((device_id, item)) => groups.entry(device_id).or_default().push(item),
            None => send_presentation_failure(
                presentation_tx,
                presentation.canvas_id,
                presentation.presentation,
            ),
        }
    }
    for (device_id, items) in groups {
        let Some(state) = device_state(client, device_id) else {
            for item in items {
                send_presentation_failure(presentation_tx, item.canvas_id, item.presentation);
            }
            continue;
        };
        if state.borrow().lost {
            for item in items {
                send_presentation_failure(presentation_tx, item.canvas_id, item.presentation);
            }
            continue;
        }
        let device = state.borrow().device.clone();
        let mut encoder = device.create_command_encoder(&Default::default());
        #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
        {
            let raw_device = {
                // SAFETY: this device was created on the Metal backend (the
                // default macOS backend), so downcasting to the Metal hal device
                // is valid; the returned raw device is cloned for importing the
                // IOSurface textures on the same device.
                let hal_device = unsafe { device.as_hal::<wgpu::hal::metal::Api>() };
                hal_device.map(|hal_device| hal_device.raw_device().clone())
            };
            let Some(raw_device) = raw_device else {
                for item in items {
                    send_presentation_failure(presentation_tx, item.canvas_id, item.presentation);
                }
                continue;
            };
            let mut done = Vec::new();
            let mut failed = Vec::new();
            for item in &items {
                let needs_new = match client.canvas_surfaces.get(&item.canvas_id) {
                    Some(surfaces) => {
                        surfaces.device != device_id
                            || surfaces.width != item.width
                            || surfaces.height != item.height
                            || surfaces.surfaces.is_empty()
                    }
                    None => true,
                };
                if needs_new {
                    let mut surfaces = Vec::new();
                    for _ in 0..3 {
                        let texture_id = client.next_presentation_texture_id;
                        client.next_presentation_texture_id += 1;
                        let Some(created) = create_iosurface_texture_for_device(
                            &device,
                            raw_device.clone(),
                            item.width,
                            item.height,
                            texture_id,
                            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        ) else {
                            break;
                        };
                        let surface_id = created.surface_id();
                        let port = created.port_for_frame();
                        surfaces.push(PipelineCanvasSurface {
                            texture: created.texture,
                            texture_id: created.texture_id,
                            surface_id,
                            port,
                        });
                    }
                    if surfaces.len() != 3 {
                        failed.push((item.canvas_id, item.presentation));
                        continue;
                    }
                    client.canvas_surfaces.insert(
                        item.canvas_id,
                        CanvasSurfaces {
                            device: device_id,
                            width: item.width,
                            height: item.height,
                            next_index: 0,
                            surfaces,
                        },
                    );
                }
                let canvas_surfaces = client
                    .canvas_surfaces
                    .get_mut(&item.canvas_id)
                    .expect("canvas surfaces inserted above");
                let index = canvas_surfaces.next_index % canvas_surfaces.surfaces.len();
                canvas_surfaces.next_index = index + 1;
                let surface = &canvas_surfaces.surfaces[index];
                let target_view = surface
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                record_canvas_blit(
                    &state,
                    &mut encoder,
                    &item.texture,
                    &target_view,
                    item.width,
                    item.height,
                    item.alpha_mode,
                );
                done.push((
                    item.canvas_id,
                    item.presentation,
                    Some(PresentationSurface::SharedTexture {
                        texture_id: surface.texture_id,
                        surface_id: surface.surface_id,
                        port: surface.port.clone(),
                        width: item.width,
                        height: item.height,
                    }),
                ));
            }
            for (canvas_id, presentation) in failed {
                send_presentation_failure(presentation_tx, canvas_id, presentation);
            }
            let command_buffer = encoder.finish();
            state.borrow_mut().held.push(command_buffer);
            flush_device(&state);
            if !done.is_empty() {
                send_poll_request_with_done(
                    &state,
                    event_tx,
                    Some(DevicePollDone {
                        presentations: done,
                    }),
                );
            }
        }
        #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
        {
            let mut mapped_any = false;
            for item in &items {
                let target = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("webgpu-canvas-readback-target"),
                    size: wgpu::Extent3d {
                        width: item.width,
                        height: item.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
                record_canvas_blit(
                    &state,
                    &mut encoder,
                    &item.texture,
                    &target_view,
                    item.width,
                    item.height,
                    item.alpha_mode,
                );
                let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let bytes_per_row = (item.width * 4).div_ceil(alignment) * alignment;
                let buffer_size = bytes_per_row as u64 * u64::from(item.height);
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("webgpu-canvas-readback"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &target,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bytes_per_row),
                            rows_per_image: Some(item.height),
                        },
                    },
                    wgpu::Extent3d {
                        width: item.width,
                        height: item.height,
                        depth_or_array_layers: 1,
                    },
                );
                let callback_tx = event_tx.clone();
                let canvas_id = item.canvas_id;
                let presentation = item.presentation;
                let width = item.width;
                let height = item.height;
                let row_bytes = (width * 4) as usize;
                let aligned = bytes_per_row as usize;
                let callback_buffer = buffer.clone();
                encoder.map_buffer_on_submit(
                    &buffer,
                    MapMode::Read,
                    0..buffer_size,
                    move |result| {
                        if result.is_err() {
                            if let Err(send_error) =
                                callback_tx.send(BackendEvent::PresentationFailed {
                                    canvas_id,
                                    presentation,
                                })
                            {
                                error!(
                                    "[webgpu] failed to report presentation failure: {send_error}"
                                );
                            }
                            return;
                        }
                        let mut pixels = vec![0u8; row_bytes * height as usize];
                        if let Ok(data) = callback_buffer.slice(..).get_mapped_range() {
                            for row in 0..height as usize {
                                let source_start = row * aligned;
                                let destination_start = row * row_bytes;
                                if source_start + row_bytes <= data.len() {
                                    pixels[destination_start..destination_start + row_bytes]
                                        .copy_from_slice(
                                            &data[source_start..source_start + row_bytes],
                                        );
                                }
                            }
                        }
                        callback_buffer.unmap();
                        if let Err(send_error) =
                            callback_tx.send(BackendEvent::PresentationPixels {
                                canvas_id,
                                presentation,
                                width,
                                height,
                                bytes: std::sync::Arc::from(pixels),
                            })
                        {
                            error!("[webgpu] failed to report presentation pixels: {send_error}");
                        }
                    },
                );
                mapped_any = true;
            }
            let command_buffer = encoder.finish();
            state.borrow_mut().held.push(command_buffer);
            flush_device(&state);
            if mapped_any {
                send_poll_request(&state, event_tx);
            }
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcommandencoder>
fn handle_create_command_encoder(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    encoder_id: ObjectId,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate e and return.
    if state.borrow().lost {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("device is lost"),
            },
        );
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    }
    client.objects.insert(
        encoder_id,
        Resource::CommandEncoder(CommandEncoderResource {
            device: device_id,
            state: CommandEncoderState::Open,
            valid: true,
            debug_group_depth: 0,
            operations: Vec::new(),
            pass: None,
        }),
    );
}

enum EncoderStateCheck {
    Open,
    Invalidated,
    Ended,
}

fn check_encoder_state(encoder: &mut CommandEncoderResource) -> EncoderStateCheck {
    // Step 1 (Device timeline): If encoder.[[state]] is:
    match encoder.state {
        // "open": Return true.
        CommandEncoderState::Open => EncoderStateCheck::Open,
        // "locked": Invalidate encoder and return false.
        CommandEncoderState::Locked => {
            encoder.valid = false;
            EncoderStateCheck::Invalidated
        }
        // "ended": Generate a validation error, and return false.
        CommandEncoderState::Ended => EncoderStateCheck::Ended,
    }
}

fn timestamp_writes_valid(
    client: &ContentTimeline,
    device_id: ObjectId,
    timestamp_writes: &RenderPassTimestampWritesData,
) -> bool {
    let Some(Resource::QuerySet(query_set)) = client.objects.get(&timestamp_writes.query_set)
    else {
        return false;
    };
    if query_set.device != device_id || !matches!(query_set.ty, QueryType::Timestamp) {
        return false;
    }
    if timestamp_writes.beginning_of_pass_write_index.is_none()
        && timestamp_writes.end_of_pass_write_index.is_none()
    {
        return false;
    }
    if timestamp_writes.beginning_of_pass_write_index == timestamp_writes.end_of_pass_write_index {
        return false;
    }
    let count = query_set.count;
    timestamp_writes
        .beginning_of_pass_write_index
        .is_none_or(|index| index < count)
        && timestamp_writes
            .end_of_pass_write_index
            .is_none_or(|index| index < count)
}

fn handle_command_encoder_action(
    client: &mut ContentTimeline,
    encoder_id: ObjectId,
    action: CommandEncoderAction,
) {
    let Some(device_id) = (match client.objects.get(&encoder_id) {
        Some(Resource::CommandEncoder(encoder)) => Some(encoder.device),
        _ => None,
    }) else {
        return;
    };
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    let timestamp_writes_invalid = match &action {
        CommandEncoderAction::BeginComputePass {
            timestamp_writes: Some(timestamp_writes),
            ..
        } => !timestamp_writes_valid(client, device_id, timestamp_writes),
        CommandEncoderAction::BeginRenderPass { descriptor, .. } => descriptor
            .timestamp_writes
            .as_ref()
            .is_some_and(|timestamp_writes| {
                !timestamp_writes_valid(client, device_id, timestamp_writes)
            }),
        _ => false,
    };
    let max_bind_groups = state.borrow().webgpu_limits.max_bind_groups;
    let initial_render_pass_usage = match &action {
        CommandEncoderAction::BeginRenderPass { descriptor, .. } => {
            render_pass_usage_scope(client, descriptor)
        }
        _ => UsageScope::default(),
    };
    let render_op_usage = match &action {
        CommandEncoderAction::RenderOp { op, .. } => render_op_usage_scope(client, op),
        _ => UsageScope::default(),
    };
    let compute_group_usage = match &action {
        CommandEncoderAction::ComputeOp {
            op: ComputeOp::SetBindGroup { index, group, .. },
            ..
        } => Some((*index, bind_group_usage_scope(client, *group))),
        _ => None,
    };
    let mut usage_scope_trace: Option<(UsageScope, bool)> = None;
    let mut error_message = None;
    {
        let Some(Resource::CommandEncoder(encoder)) = client.objects.get_mut(&encoder_id) else {
            return;
        };
        match action {
            CommandEncoderAction::BeginComputePass {
                pass,
                timestamp_writes,
            } => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => {
                    // Step 2 (Device timeline): Set this.[[state]] to "locked".
                    encoder.state = CommandEncoderState::Locked;
                    // Step 3 (Device timeline): If any of the following requirements are unmet, invalidate pass and return.
                    let valid = !timestamp_writes_invalid;
                    // Step 4 (Device timeline): If descriptor.timestampWrites is provided: ...
                    encoder.pass = Some(OpenPassResource::Compute {
                        id: pass,
                        operations: Vec::new(),
                        timestamp_writes,
                        valid,
                        debug_group_depth: 0,
                        bind_groups: Vec::new(),
                    });
                }
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::BeginRenderPass { pass, descriptor } => {
                match check_encoder_state(encoder) {
                    EncoderStateCheck::Open => {
                        // Step 2 (Device timeline): Set this.[[state]] to "locked".
                        encoder.state = CommandEncoderState::Locked;
                        let valid = !timestamp_writes_invalid;
                        encoder.pass = Some(OpenPassResource::Render {
                            id: pass,
                            descriptor: *descriptor,
                            operations: Vec::new(),
                            valid,
                            debug_group_depth: 0,
                            usage_scope: initial_render_pass_usage,
                        });
                    }
                    EncoderStateCheck::Invalidated => {}
                    EncoderStateCheck::Ended => {
                        error_message = Some(String::from("command encoder state is ended"));
                    }
                }
            }
            CommandEncoderAction::EndComputePass { pass } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Compute { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    let Some(OpenPassResource::Compute {
                        operations,
                        timestamp_writes,
                        valid,
                        debug_group_depth,
                        ..
                    }) = encoder.pass.take()
                    else {
                        unreachable!("compute pass checked above");
                    };
                    // Step 3 (Device timeline): Set this.[[state]] to "ended".
                    // Step 4 (Device timeline): Set parentEncoder.[[state]] to "open".
                    encoder.state = CommandEncoderState::Open;
                    // Step 6 (Device timeline): If any of the following requirements are unmet, invalidate parentEncoder and return.
                    if !valid || debug_group_depth != 0 {
                        encoder.valid = false;
                    }
                    // Step 7 (Device timeline): Extend parentEncoder.[[commands]] with this.[[commands]].
                    encoder.operations.push(EncoderOp::ComputePass {
                        operations,
                        timestamp_query_set: timestamp_writes.map(|writes| writes.query_set),
                    });
                } else {
                    error_message = Some(String::from("compute pass encoder has already ended"));
                }
            }
            CommandEncoderAction::EndRenderPass { pass } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Render { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    let Some(OpenPassResource::Render {
                        descriptor,
                        operations,
                        valid,
                        debug_group_depth,
                        usage_scope,
                        ..
                    }) = encoder.pass.take()
                    else {
                        unreachable!("render pass checked above");
                    };
                    let usage_passes = usage_scope.passes_validation();
                    usage_scope_trace = Some((usage_scope, usage_passes));
                    // Step 3 (Device timeline): Set this.[[state]] to "ended".
                    // Step 4 (Device timeline): Set parentEncoder.[[state]] to "open".
                    encoder.state = CommandEncoderState::Open;
                    // Step 6 (Device timeline): If any of the following requirements are unmet, invalidate parentEncoder and return.
                    if !valid || debug_group_depth != 0 || !usage_passes {
                        encoder.valid = false;
                    }
                    // Step 7 (Device timeline): Extend parentEncoder.[[commands]] with this.[[commands]].
                    encoder.operations.push(EncoderOp::RenderPass {
                        descriptor,
                        operations,
                    });
                } else {
                    error_message = Some(String::from("render pass encoder has already ended"));
                }
            }
            CommandEncoderAction::ComputeOp { pass, op } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Compute { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    if let Some(OpenPassResource::Compute {
                        operations,
                        valid,
                        bind_groups,
                        ..
                    }) = encoder.pass.as_mut()
                    {
                        if matches!(&op, ComputeOp::SetBindGroup { index, .. } if *index >= max_bind_groups)
                        {
                            *valid = false;
                        } else {
                            match &op {
                                ComputeOp::SetBindGroup { index, .. } => {
                                    let slot = *index as usize;
                                    if slot >= bind_groups.len() {
                                        bind_groups.resize(slot + 1, UsageScope::default());
                                    }
                                    bind_groups[slot] = compute_group_usage
                                        .as_ref()
                                        .map(|(_, scope)| scope.clone())
                                        .unwrap_or_default();
                                    operations.push(op);
                                }
                                ComputeOp::Dispatch { .. } | ComputeOp::DispatchIndirect { .. } => {
                                    let mut scope = UsageScope::default();
                                    for group_scope in bind_groups.iter() {
                                        scope.merge(group_scope);
                                    }
                                    if let ComputeOp::DispatchIndirect { buffer, .. } = &op {
                                        scope.add(Subresource::Buffer(*buffer), Usage::Input);
                                    }
                                    let usage_passes = scope.passes_validation();
                                    if usage_passes {
                                        operations.push(op);
                                    } else {
                                        *valid = false;
                                    }
                                    usage_scope_trace = Some((scope, usage_passes));
                                }
                                _ => operations.push(op),
                            }
                        }
                    }
                } else {
                    error_message = Some(String::from("compute pass encoder has ended"));
                }
            }
            CommandEncoderAction::RenderOp { pass, op } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Render { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    if let Some(OpenPassResource::Render {
                        operations,
                        valid,
                        usage_scope,
                        ..
                    }) = encoder.pass.as_mut()
                    {
                        if matches!(&op, RenderOp::SetBindGroup { index, .. } if *index >= max_bind_groups)
                        {
                            *valid = false;
                        } else {
                            usage_scope.merge(&render_op_usage);
                            operations.push(op);
                        }
                    }
                } else {
                    error_message = Some(String::from("render pass encoder has ended"));
                }
            }
            CommandEncoderAction::RecordOp(op) => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => encoder.operations.push(op),
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::PushDebugGroup => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => encoder.debug_group_depth += 1,
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::PopDebugGroup => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => {
                    if encoder.debug_group_depth == 0 {
                        encoder.valid = false;
                    } else {
                        encoder.debug_group_depth -= 1;
                    }
                }
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::InsertDebugMarker => {
                if let EncoderStateCheck::Ended = check_encoder_state(encoder) {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            }
            CommandEncoderAction::PassDebugGroup { pass, action } => {
                let active = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Compute { id, .. }) if *id == pass
                ) && encoder.state == CommandEncoderState::Locked;
                let active_render = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Render { id, .. }) if *id == pass
                ) && encoder.state == CommandEncoderState::Locked;
                if active || active_render {
                    let (debug_group_depth, valid) = match encoder.pass.as_mut() {
                        Some(OpenPassResource::Compute {
                            debug_group_depth,
                            valid,
                            ..
                        })
                        | Some(OpenPassResource::Render {
                            debug_group_depth,
                            valid,
                            ..
                        }) => (debug_group_depth, valid),
                        None => unreachable!("pass checked above"),
                    };
                    match action {
                        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
                        DebugGroupAction::Push => *debug_group_depth += 1,
                        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
                        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
                        DebugGroupAction::Pop => {
                            if *debug_group_depth == 0 {
                                *valid = false;
                            } else {
                                *debug_group_depth -= 1;
                            }
                        }
                        DebugGroupAction::Insert => {}
                    }
                } else {
                    error_message = Some(String::from("pass encoder has ended"));
                }
            }
        }
    }
    if let Some((scope, passed)) = usage_scope_trace {
        let scope_id = next_usage_scope_id(client);
        log_usage_scope(client, &scope_id, &scope, passed);
    }
    if let Some(message) = error_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderbundleencoder>
fn handle_create_render_bundle_encoder(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    encoder_id: ObjectId,
    descriptor: RenderBundleEncoderDescriptorData,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate e and return.
    let (lost, limits) = {
        let state = state.borrow();
        (state.lost, state.webgpu_limits.clone())
    };
    let mut validation_message = if lost {
        Some(String::from("device is lost"))
    } else if descriptor.color_formats.len() as u32 > limits.max_color_attachments {
        Some(String::from(
            "render bundle encoder colorFormats exceed maxColorAttachments",
        ))
    } else if descriptor
        .color_formats
        .iter()
        .flatten()
        .any(|format| !texture_format_is_color_renderable(*format))
    {
        Some(String::from(
            "render bundle encoder colorFormat is not color renderable",
        ))
    } else if color_attachment_bytes_per_sample(&descriptor.color_formats)
        > limits.max_color_attachment_bytes_per_sample
    {
        Some(String::from(
            "render bundle encoder exceeds maxColorAttachmentBytesPerSample",
        ))
    } else if descriptor
        .depth_stencil_format
        .is_some_and(|format| !format.is_depth_stencil_format())
    {
        Some(String::from(
            "render bundle encoder depthStencilFormat is not a depth or stencil format",
        ))
    } else if descriptor.color_formats.iter().all(Option::is_none)
        && descriptor.depth_stencil_format.is_none()
    {
        Some(String::from("render bundle encoder has no attachments"))
    } else {
        None
    };
    if let Some(message) = validation_message.take() {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    }
    // Step 2 (Device timeline): Set e.[[layout]] to a copy of descriptor’s included GPURenderPassLayout interface.
    // Step 3 (Device timeline): Set e.[[depthReadOnly]] to descriptor.depthReadOnly.
    // Step 4 (Device timeline): Set e.[[stencilReadOnly]] to descriptor.stencilReadOnly.
    // Step 5 (Device timeline): Set e.[[state]] to "open".
    // Step 6 (Device timeline): Set e.[[drawCount]] to 0.
    client.objects.insert(
        encoder_id,
        Resource::RenderBundleEncoder(RenderBundleEncoderResource {
            device: device_id,
            operations: Vec::new(),
            finished: false,
            valid: true,
            debug_group_depth: 0,
            color_formats: descriptor.color_formats,
            depth_stencil_format: descriptor.depth_stencil_format,
            sample_count: descriptor.sample_count,
            depth_read_only: descriptor.depth_read_only,
            stencil_read_only: descriptor.stencil_read_only,
            usage_scope: UsageScope::default(),
        }),
    );
}

fn handle_render_bundle_encoder_action(
    client: &mut ContentTimeline,
    encoder_id: ObjectId,
    action: RenderBundleEncoderAction,
) {
    let Some(device_id) = (match client.objects.get(&encoder_id) {
        Some(Resource::RenderBundleEncoder(encoder)) => Some(encoder.device),
        _ => None,
    }) else {
        return;
    };
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    let limits = state.borrow().webgpu_limits.clone();
    let op_usage_scope = match &action {
        RenderBundleEncoderAction::Record(op) => render_op_usage_scope(client, op),
        RenderBundleEncoderAction::DebugGroup(_) => UsageScope::default(),
    };
    let mut error_message = None;
    {
        let Some(Resource::RenderBundleEncoder(encoder)) = client.objects.get_mut(&encoder_id)
        else {
            return;
        };
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        if encoder.finished {
            error_message = Some(String::from("render bundle encoder has finished"));
        } else {
            match action {
                RenderBundleEncoderAction::Record(op) => match &op {
                    RenderOp::SetBindGroup { index, .. } if *index >= limits.max_bind_groups => {
                        // Step 3 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
                        encoder.valid = false;
                    }
                    RenderOp::SetVertexBuffer { slot, .. }
                        if *slot >= limits.max_vertex_buffers =>
                    {
                        // Step 4 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
                        encoder.valid = false;
                    }
                    RenderOp::SetImmediates { offset, data } => {
                        let end = u64::from(*offset).saturating_add(data.len() as u64);
                        if !offset.is_multiple_of(4)
                            || !data.len().is_multiple_of(4)
                            || end > u64::from(limits.max_immediate_size)
                        {
                            encoder.valid = false;
                        } else {
                            encoder.operations.push(op.clone());
                        }
                    }
                    _ => {
                        encoder.usage_scope.merge(&op_usage_scope);
                        encoder.operations.push(op);
                    }
                },
                RenderBundleEncoderAction::DebugGroup(action) => match action {
                    DebugGroupAction::Push => {
                        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
                        if encoder.valid {
                            encoder.debug_group_depth += 1;
                        }
                    }
                    DebugGroupAction::Pop => {
                        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
                        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
                        if encoder.valid {
                            if encoder.debug_group_depth == 0 {
                                encoder.valid = false;
                            } else {
                                encoder.debug_group_depth -= 1;
                            }
                        }
                    }
                    DebugGroupAction::Insert => {}
                },
            }
        }
    }
    if let Some(message) = error_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpurenderbundleencoder-finish>
fn handle_finish_render_bundle(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    encoder_id: ObjectId,
    bundle_id: ObjectId,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(bundle_id, Resource::Invalid);
        return;
    };
    let mut validation_error = None;
    let mut bundle_resource = None;
    let mut usage_scope_trace = None;
    match client.objects.get_mut(&encoder_id) {
        Some(Resource::RenderBundleEncoder(encoder)) if encoder.device == device_id => {
            // Step 1 (Device timeline): Let validationSucceeded be true if all of the following requirements are met, and false otherwise.
            let was_finished = encoder.finished;
            let usage_passes = encoder.usage_scope.passes_validation();
            usage_scope_trace = Some((encoder.usage_scope.clone(), usage_passes));
            let validation_succeeded =
                !was_finished && encoder.valid && encoder.debug_group_depth == 0 && usage_passes;
            // Step 2 (Device timeline): Set this.[[state]] to "ended".
            encoder.finished = true;
            if validation_succeeded {
                // Step 4 (Device timeline): Set renderBundle.[[command_list]] to this.[[commands]].
                // Step 5 (Device timeline): Set renderBundle.[[used_bind_groups]] to this.[[used_bind_groups]].
                // Step 6 (Device timeline): Set renderBundle.[[usage scope]] to this.[[usage scope]].
                // Step 7 (Device timeline): Set renderBundle.[[drawCount]] to this.[[drawCount]].
                bundle_resource = Some(RenderBundleResource {
                    device: device_id,
                    operations: std::mem::take(&mut encoder.operations),
                    color_formats: encoder.color_formats.clone(),
                    depth_stencil_format: encoder.depth_stencil_format,
                    sample_count: encoder.sample_count,
                    depth_read_only: encoder.depth_read_only,
                    stencil_read_only: encoder.stencil_read_only,
                    usage_scope: encoder.usage_scope.clone(),
                });
            } else {
                // Step 3 (Device timeline): If validationSucceeded is false, then:
                // Step 3.1 (Device timeline): Generate a validation error.
                // Step 3.2 (Device timeline): Return an invalidated GPURenderBundle.
                validation_error = Some(String::from("render bundle encoder is invalid"));
            }
        }
        _ => {
            validation_error = Some(String::from("render bundle encoder is invalid"));
        }
    }
    if let Some((scope, passed)) = usage_scope_trace {
        let scope_id = next_usage_scope_id(client);
        log_usage_scope(client, &scope_id, &scope, passed);
    }
    if let Some(bundle) = bundle_resource {
        client
            .objects
            .insert(bundle_id, Resource::RenderBundle(bundle));
    } else {
        if let Some(message) = validation_error {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message,
                },
            );
        }
        client.objects.insert(bundle_id, Resource::Invalid);
    }
}

#[derive(Clone)]
struct ImmediateReplayState {
    data: Vec<u8>,
    slots: u64,
}

impl ImmediateReplayState {
    fn new(max_size: u32) -> Self {
        Self {
            data: vec![0u8; max_size as usize],
            slots: 0,
        }
    }

    fn reset_slots(&mut self) {
        self.slots = 0;
        self.data.fill(0);
    }

    fn validate_and_record(
        &mut self,
        offset: u32,
        data: &[u8],
        max_size: u32,
    ) -> Result<(), String> {
        if !offset.is_multiple_of(4) || !data.len().is_multiple_of(4) {
            return Err(String::from("setImmediates range is not 4-byte aligned"));
        }
        let end = u64::from(offset).saturating_add(data.len() as u64);
        if end > u64::from(max_size) {
            return Err(String::from("setImmediates range exceeds maxImmediateSize"));
        }
        let start = offset as usize;
        let end = start + data.len();
        if end > self.data.len() {
            return Err(String::from("setImmediates range exceeds maxImmediateSize"));
        }
        self.data[start..end].copy_from_slice(data);
        let first_slot = offset / 4;
        let slot_count = data.len() / 4;
        for index in 0..slot_count {
            let slot = first_slot + index as u32;
            if slot >= 64 {
                return Err(String::from("setImmediates range exceeds maxImmediateSize"));
            }
            self.slots |= 1u64 << slot;
        }
        Ok(())
    }

    fn contains(&self, required: naga::valid::ImmediateSlots) -> bool {
        naga::valid::ImmediateSlots::from_raw(self.slots).contains(required)
    }

    fn apply_to(&self, layout_immediate_size: u32, mut apply: impl FnMut(u32, &[u8])) {
        let slot_limit = (layout_immediate_size / 4).min(64);
        let mut slot = 0u32;
        while slot < slot_limit {
            if self.slots & (1u64 << slot) == 0 {
                slot += 1;
                continue;
            }
            let start_slot = slot;
            while slot < slot_limit && self.slots & (1u64 << slot) != 0 {
                slot += 1;
            }
            let start = (start_slot * 4) as usize;
            let end = (slot * 4) as usize;
            if start < self.data.len() {
                let end = end.min(self.data.len());
                if end > start {
                    apply(start_slot * 4, &self.data[start..end]);
                }
            }
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
fn handle_finish(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    command_buffer_id: ObjectId,
    encoder_id: ObjectId,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(command_buffer_id, Resource::Invalid);
        return;
    };
    let device = state.borrow().device.clone();
    if state.borrow().lost {
        client.objects.insert(command_buffer_id, Resource::Invalid);
        return;
    }
    let (validation_succeeded, operations, validation_error) =
        match client.objects.get_mut(&encoder_id) {
            Some(Resource::CommandEncoder(encoder)) if encoder.device == device_id => {
                // Step 1 (Device timeline): Let validationSucceeded be true if all of the following requirements are met, and false otherwise.
                let validation_succeeded = encoder.valid
                    && encoder.state == CommandEncoderState::Open
                    && encoder.debug_group_depth == 0;
                // Step 2 (Device timeline): Set this.[[state]] to "ended".
                encoder.state = CommandEncoderState::Ended;
                encoder.pass = None;
                let operations = if validation_succeeded {
                    std::mem::take(&mut encoder.operations)
                } else {
                    Vec::new()
                };
                (
                    validation_succeeded,
                    operations,
                    (!validation_succeeded).then(|| String::from("command encoder is invalid")),
                )
            }
            _ => (
                false,
                Vec::new(),
                Some(String::from("command encoder is invalid")),
            ),
        };
    if !validation_succeeded {
        if let Some(message) = validation_error {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message,
                },
            );
        }
        client.objects.insert(command_buffer_id, Resource::Invalid);
        return;
    }
    // Step 3 (Device timeline): If validationSucceeded is false, then: Generate a validation error. Return an invalidated GPUCommandBuffer.
    // Step 4 (Device timeline): Set commandBuffer.[[command_list]] to this.[[commands]].
    // Note: the recorded operations are encoded into a wgpu command buffer;
    // any error generated here leaves the command buffer invalid
    // (graphics/README.md).
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut resources = CommandBufferResources::default();
    for operation in operations {
        match operation {
            EncoderOp::ComputePass {
                operations: ops,
                timestamp_query_set,
            } => {
                if let Some(query_set) = timestamp_query_set {
                    match client.objects.get(&query_set) {
                        Some(Resource::QuerySet(_)) => resources.record_query_set(query_set),
                        _ => dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from(
                                    "compute pass timestamp query set is invalid",
                                ),
                            },
                        ),
                    }
                }
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let mut immediate_state =
                    ImmediateReplayState::new(state.borrow().webgpu_limits.max_immediate_size);
                let mut current_pipeline: Option<(naga::valid::ImmediateSlots, u32)> = None;
                let mut wgpu_immediate_dirty = false;
                for op in ops {
                    match op {
                        ComputeOp::SetPipeline(pipeline_id) => {
                            match client.objects.get(&pipeline_id) {
                                Some(Resource::ComputePipeline(pipeline)) => {
                                    pass.set_pipeline(&pipeline.pipeline);
                                    current_pipeline = Some((
                                        pipeline.immediate_slots_used,
                                        pipeline.immediate_size,
                                    ));
                                    wgpu_immediate_dirty = true;
                                }
                                _ => {
                                    current_pipeline = None;
                                    dispatch_one_error(
                                        client,
                                        device_id,
                                        &state,
                                        GpuErrorData {
                                            kind: GpuErrorKind::Validation,
                                            message: String::from("compute pipeline is invalid"),
                                        },
                                    );
                                }
                            }
                        }
                        ComputeOp::SetImmediates { offset, data } => {
                            let max_size = state.borrow().webgpu_limits.max_immediate_size;
                            if let Err(message) =
                                immediate_state.validate_and_record(offset, &data, max_size)
                            {
                                dispatch_one_error(
                                    client,
                                    device_id,
                                    &state,
                                    GpuErrorData {
                                        kind: GpuErrorKind::Validation,
                                        message,
                                    },
                                );
                            }
                            wgpu_immediate_dirty = true;
                        }
                        ComputeOp::SetBindGroup {
                            index,
                            group,
                            offsets,
                        } => {
                            let bind_group =
                                group.and_then(|group_id| match client.objects.get(&group_id) {
                                    Some(Resource::BindGroup(group, _, used_resources, _)) => {
                                        for resource in used_resources {
                                            resources.record(*resource);
                                        }
                                        Some(group.clone())
                                    }
                                    _ => {
                                        dispatch_one_error(
                                            client,
                                            device_id,
                                            &state,
                                            GpuErrorData {
                                                kind: GpuErrorKind::Validation,
                                                message: String::from(
                                                    "compute bind group is invalid",
                                                ),
                                            },
                                        );
                                        None
                                    }
                                });
                            pass.set_bind_group(index, bind_group.as_ref(), &offsets);
                        }
                        ComputeOp::Dispatch { x, y, z } => {
                            if let Some((required, immediate_size)) = current_pipeline {
                                if !immediate_state.contains(required) {
                                    dispatch_one_error(
                                        client,
                                        device_id,
                                        &state,
                                        GpuErrorData {
                                            kind: GpuErrorKind::Validation,
                                            message: String::from(
                                                "required immediate data has not been set",
                                            ),
                                        },
                                    );
                                    continue;
                                }
                                if wgpu_immediate_dirty {
                                    immediate_state.apply_to(immediate_size, |offset, data| {
                                        pass.set_immediates(offset, data);
                                    });
                                    wgpu_immediate_dirty = false;
                                }
                            }
                            pass.dispatch_workgroups(x, y, z);
                        }
                        ComputeOp::DispatchIndirect { buffer, offset } => {
                            if let Some((required, immediate_size)) = current_pipeline {
                                if !immediate_state.contains(required) {
                                    dispatch_one_error(
                                        client,
                                        device_id,
                                        &state,
                                        GpuErrorData {
                                            kind: GpuErrorKind::Validation,
                                            message: String::from(
                                                "required immediate data has not been set",
                                            ),
                                        },
                                    );
                                    continue;
                                }
                                if wgpu_immediate_dirty {
                                    immediate_state.apply_to(immediate_size, |offset, data| {
                                        pass.set_immediates(offset, data);
                                    });
                                    wgpu_immediate_dirty = false;
                                }
                            }
                            let Some(Resource::Buffer(buffer_resource)) =
                                client.objects.get(&buffer)
                            else {
                                dispatch_one_error(
                                    client,
                                    device_id,
                                    &state,
                                    GpuErrorData {
                                        kind: GpuErrorKind::Validation,
                                        message: String::from(
                                            "indirect dispatch buffer is invalid",
                                        ),
                                    },
                                );
                                continue;
                            };
                            if !offset.is_multiple_of(4)
                                || offset
                                    .checked_add(12)
                                    .is_none_or(|end| end > buffer_resource.size)
                            {
                                dispatch_one_error(
                                    client,
                                    device_id,
                                    &state,
                                    GpuErrorData {
                                        kind: GpuErrorKind::Validation,
                                        message: String::from(
                                            "indirect dispatch buffer range is invalid",
                                        ),
                                    },
                                );
                                continue;
                            }
                            resources.record_buffer(buffer);
                            pass.dispatch_workgroups_indirect(&buffer_resource.buffer, offset);
                        }
                    }
                }
                drop(pass);
            }
            EncoderOp::RenderPass {
                descriptor,
                operations,
            } => {
                handle_render_pass(
                    client,
                    device_id,
                    &state,
                    &mut encoder,
                    descriptor,
                    operations,
                    &mut resources,
                );
            }
            EncoderOp::CopyBufferToBuffer {
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            } => {
                let source_resource = match client.objects.get(&source) {
                    Some(Resource::Buffer(buffer_resource))
                        if buffer_resource.device == device_id =>
                    {
                        Some((
                            buffer_resource.buffer.clone(),
                            buffer_resource.size,
                            buffer_resource.usage,
                        ))
                    }
                    _ => None,
                };
                let destination_resource = match client.objects.get(&destination) {
                    Some(Resource::Buffer(buffer_resource))
                        if buffer_resource.device == device_id =>
                    {
                        Some((
                            buffer_resource.buffer.clone(),
                            buffer_resource.size,
                            buffer_resource.usage,
                        ))
                    }
                    _ => None,
                };
                let (
                    Some((source_buffer, source_size, source_usage)),
                    Some((destination_buffer, destination_size, destination_usage)),
                ) = (source_resource, destination_resource)
                else {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("copy buffer is invalid"),
                        },
                    );
                    continue;
                };
                let size = size.unwrap_or_else(|| source_size.saturating_sub(source_offset));
                let valid = source_usage.contains(wgpu::BufferUsages::COPY_SRC)
                    && destination_usage.contains(wgpu::BufferUsages::COPY_DST)
                    && source_offset.is_multiple_of(4)
                    && destination_offset.is_multiple_of(4)
                    && size.is_multiple_of(4)
                    && source_offset
                        .checked_add(size)
                        .is_some_and(|end| end <= source_size)
                    && destination_offset
                        .checked_add(size)
                        .is_some_and(|end| end <= destination_size)
                    && source != destination;
                if !valid {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("copyBufferToBuffer range is invalid"),
                        },
                    );
                    continue;
                }
                resources.record_buffer(source);
                resources.record_buffer(destination);
                encoder.copy_buffer_to_buffer(
                    &source_buffer,
                    source_offset,
                    &destination_buffer,
                    destination_offset,
                    Some(size),
                );
            }
            EncoderOp::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            } => {
                let src_buffer = match client.objects.get(&source.buffer) {
                    Some(Resource::Buffer(buffer_resource)) => Some(buffer_resource.buffer.clone()),
                    _ => None,
                };
                let dst_texture = match client.objects.get(&destination.texture) {
                    Some(Resource::Texture(texture_resource)) => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                match (src_buffer, dst_texture) {
                    (Some(src_buffer), Some(dst_texture)) => {
                        resources.record_buffer(source.buffer);
                        resources.record_texture(destination.texture);
                        encoder.copy_buffer_to_texture(
                            wgpu::TexelCopyBufferInfo {
                                buffer: &src_buffer,
                                layout: source.layout,
                            },
                            wgpu::TexelCopyTextureInfo {
                                texture: &dst_texture,
                                mip_level: destination.mip_level,
                                origin: destination.origin,
                                aspect: destination.aspect,
                            },
                            copy_size,
                        );
                    }
                    _ => dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("copyBufferToTexture resource is invalid"),
                        },
                    ),
                }
            }
            EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            } => {
                let src_texture = match client.objects.get(&source.texture) {
                    Some(Resource::Texture(texture_resource)) => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                let dst_buffer = match client.objects.get(&destination.buffer) {
                    Some(Resource::Buffer(buffer_resource)) => Some(buffer_resource.buffer.clone()),
                    _ => None,
                };
                match (src_texture, dst_buffer) {
                    (Some(src_texture), Some(dst_buffer)) => {
                        resources.record_texture(source.texture);
                        resources.record_buffer(destination.buffer);
                        encoder.copy_texture_to_buffer(
                            wgpu::TexelCopyTextureInfo {
                                texture: &src_texture,
                                mip_level: source.mip_level,
                                origin: source.origin,
                                aspect: source.aspect,
                            },
                            wgpu::TexelCopyBufferInfo {
                                buffer: &dst_buffer,
                                layout: destination.layout,
                            },
                            copy_size,
                        );
                    }
                    _ => dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("copyTextureToBuffer resource is invalid"),
                        },
                    ),
                }
            }
            EncoderOp::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            } => {
                let src_texture = match client.objects.get(&source.texture) {
                    Some(Resource::Texture(texture_resource)) => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                let dst_texture = match client.objects.get(&destination.texture) {
                    Some(Resource::Texture(texture_resource)) => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                match (src_texture, dst_texture) {
                    (Some(src_texture), Some(dst_texture)) => {
                        resources.record_texture(source.texture);
                        resources.record_texture(destination.texture);
                        encoder.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &src_texture,
                                mip_level: source.mip_level,
                                origin: source.origin,
                                aspect: source.aspect,
                            },
                            wgpu::TexelCopyTextureInfo {
                                texture: &dst_texture,
                                mip_level: destination.mip_level,
                                origin: destination.origin,
                                aspect: destination.aspect,
                            },
                            copy_size,
                        );
                    }
                    _ => dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("copyTextureToTexture resource is invalid"),
                        },
                    ),
                }
            }
            EncoderOp::ClearBuffer {
                buffer,
                offset,
                size,
            } => {
                let buffer_resource = match client.objects.get(&buffer) {
                    Some(Resource::Buffer(buffer_resource)) => {
                        Some((buffer_resource.buffer.clone(), buffer_resource.size))
                    }
                    _ => None,
                };
                let Some((buffer_handle, buffer_size)) = buffer_resource else {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("clearBuffer buffer is invalid"),
                        },
                    );
                    continue;
                };
                let size = size.unwrap_or_else(|| buffer_size.saturating_sub(offset));
                let valid = offset.is_multiple_of(4)
                    && size.is_multiple_of(4)
                    && offset
                        .checked_add(size)
                        .is_some_and(|end| end <= buffer_size);
                if !valid {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("clearBuffer range is invalid"),
                        },
                    );
                    continue;
                }
                resources.record_buffer(buffer);
                encoder.clear_buffer(&buffer_handle, offset, Some(size));
            }
            EncoderOp::ResolveQuerySet {
                query_set,
                first_query,
                query_count,
                destination,
                destination_offset,
            } => {
                let query_set_handle = match client.objects.get(&query_set) {
                    Some(Resource::QuerySet(resource)) => Some(resource.query_set.clone()),
                    _ => None,
                };
                let destination_handle = match client.objects.get(&destination) {
                    Some(Resource::Buffer(buffer)) => Some(buffer.buffer.clone()),
                    _ => None,
                };
                match (query_set_handle, destination_handle) {
                    (Some(query_set_handle), Some(destination_handle)) => {
                        resources.record_query_set(query_set);
                        resources.record_buffer(destination);
                        encoder.resolve_query_set(
                            &query_set_handle,
                            first_query..first_query.saturating_add(query_count),
                            &destination_handle,
                            destination_offset,
                        )
                    }
                    _ => dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("resolveQuerySet resource is invalid"),
                        },
                    ),
                }
            }
        }
    }
    if client.error_generated.get() {
        client.objects.insert(command_buffer_id, Resource::Invalid);
        return;
    }
    let command_buffer = encoder.finish();
    // Step 5 (Device timeline): Set commandBuffer.[[used_bind_groups]] to this.[[used_bind_groups]].
    // Note: the resources the command buffer uses are checked for availability
    // at submit, not here.
    client.objects.insert(
        command_buffer_id,
        Resource::CommandBuffer {
            device: device_id,
            buffer: Some(command_buffer),
            resources,
        },
    );
}

/// Encodes the recorded render pass operations into the wgpu command encoder
/// for step 4 of <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>.
#[allow(clippy::too_many_arguments)]
fn handle_render_pass(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    state: &Rc<RefCell<DeviceState>>,
    encoder: &mut wgpu::CommandEncoder,
    descriptor: RenderPassDescriptorData,
    operations: Vec<RenderOp>,
    resources: &mut CommandBufferResources,
) {
    struct ResolvedColor {
        view: wgpu::TextureView,
        resolve_target: Option<wgpu::TextureView>,
        depth_slice: Option<u32>,
        clear_value: Color,
        load_op: LoadOp<()>,
        store_op: StoreOp,
    }
    let mut pass_color_formats: Vec<Option<TextureFormat>> =
        Vec::with_capacity(descriptor.color_attachments.len());
    let mut pass_sample_count: Option<u32> = None;
    for attachment in &descriptor.color_attachments {
        let info =
            attachment
                .as_ref()
                .and_then(|attachment| match client.objects.get(&attachment.view) {
                    Some(Resource::TextureView(view)) => Some((view.format, view.sample_count)),
                    _ => None,
                });
        match info {
            Some((format, sample_count)) => {
                pass_color_formats.push(Some(format));
                pass_sample_count.get_or_insert(sample_count);
            }
            None => pass_color_formats.push(None),
        }
    }
    let mut pass_depth_stencil_format = None;
    let mut pass_depth_read_only = false;
    let mut pass_stencil_read_only = false;
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        pass_depth_read_only = attachment.depth_read_only;
        pass_stencil_read_only = attachment.stencil_read_only;
        if let Some(Resource::TextureView(view)) = client.objects.get(&attachment.view) {
            pass_depth_stencil_format = Some(view.format);
            pass_sample_count.get_or_insert(view.sample_count);
        }
    }
    let pass_sample_count = pass_sample_count.unwrap_or(1);
    let mut colors: Vec<Option<ResolvedColor>> =
        Vec::with_capacity(descriptor.color_attachments.len());
    for attachment in &descriptor.color_attachments {
        let Some(attachment) = attachment else {
            colors.push(None);
            continue;
        };
        let view = match client.objects.get(&attachment.view) {
            Some(Resource::TextureView(view)) => {
                resources.record_texture(view.texture);
                Some(view.view.clone())
            }
            _ => None,
        };
        let resolve_target =
            attachment
                .resolve_target
                .and_then(|target| match client.objects.get(&target) {
                    Some(Resource::TextureView(view)) => {
                        resources.record_texture(view.texture);
                        Some(view.view.clone())
                    }
                    _ => {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("render pass resolve target is invalid"),
                            },
                        );
                        None
                    }
                });
        match view {
            Some(view) => colors.push(Some(ResolvedColor {
                view,
                resolve_target,
                depth_slice: attachment.depth_slice,
                clear_value: attachment.clear_value,
                load_op: attachment.load_op,
                store_op: attachment.store_op,
            })),
            None => {
                dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render pass color attachment view is invalid"),
                    },
                );
                colors.push(None);
            }
        }
    }
    struct ResolvedDepthStencil {
        view: wgpu::TextureView,
        depth_clear: f32,
        stencil_clear: u32,
        depth_load: Option<LoadOp<()>>,
        depth_store: Option<StoreOp>,
        stencil_load: Option<LoadOp<()>>,
        stencil_store: Option<StoreOp>,
    }
    let mut depth_stencil: Option<ResolvedDepthStencil> = None;
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        match client.objects.get(&attachment.view) {
            Some(Resource::TextureView(view)) => {
                resources.record_texture(view.texture);
                let (has_depth, has_stencil) = match view.aspect {
                    TextureAspect::DepthOnly => (true, false),
                    TextureAspect::StencilOnly => (false, true),
                    TextureAspect::All => (
                        view.format.has_depth_aspect(),
                        view.format.has_stencil_aspect(),
                    ),
                    TextureAspect::Plane0 | TextureAspect::Plane1 | TextureAspect::Plane2 => {
                        (false, false)
                    }
                };
                let depth_ops_ok = if has_depth && !attachment.depth_read_only {
                    attachment.depth_load_op.is_some() && attachment.depth_store_op.is_some()
                } else {
                    attachment.depth_load_op.is_none() && attachment.depth_store_op.is_none()
                };
                let stencil_ops_ok = if has_stencil && !attachment.stencil_read_only {
                    attachment.stencil_load_op.is_some() && attachment.stencil_store_op.is_some()
                } else {
                    attachment.stencil_load_op.is_none() && attachment.stencil_store_op.is_none()
                };
                let transient_ok = !view.usage.contains(TextureUsages::TRANSIENT_ATTACHMENT)
                    || ((!has_depth
                        || (attachment.depth_load_op == Some(LoadOp::Clear(()))
                            && attachment.depth_store_op == Some(StoreOp::Discard)))
                        && (!has_stencil
                            || (attachment.stencil_load_op == Some(LoadOp::Clear(()))
                                && attachment.stencil_store_op == Some(StoreOp::Discard))));
                if !depth_ops_ok || !stencil_ops_ok || !transient_ok {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("depth/stencil attachment settings are invalid"),
                        },
                    );
                }
                depth_stencil = Some(ResolvedDepthStencil {
                    view: view.view.clone(),
                    depth_clear: attachment.depth_clear_value,
                    stencil_clear: attachment.stencil_clear_value,
                    depth_load: attachment.depth_load_op,
                    depth_store: attachment.depth_store_op,
                    stencil_load: attachment.stencil_load_op,
                    stencil_store: attachment.stencil_store_op,
                });
            }
            _ => dispatch_one_error(
                client,
                device_id,
                state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("render pass depth attachment view is invalid"),
                },
            ),
        }
    }
    let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = colors
        .iter()
        .map(|attachment| {
            attachment
                .as_ref()
                .map(|attachment| wgpu::RenderPassColorAttachment {
                    view: &attachment.view,
                    depth_slice: attachment.depth_slice,
                    resolve_target: attachment.resolve_target.as_ref(),
                    ops: wgpu::Operations {
                        load: match attachment.load_op {
                            LoadOp::Load => wgpu::LoadOp::Load,
                            LoadOp::Clear(()) => wgpu::LoadOp::Clear(attachment.clear_value),
                            LoadOp::DontCare(token) => wgpu::LoadOp::DontCare(token),
                        },
                        store: attachment.store_op,
                    },
                })
        })
        .collect();
    let depth_attachment =
        depth_stencil
            .as_ref()
            .map(|ds| wgpu::RenderPassDepthStencilAttachment {
                view: &ds.view,
                depth_ops: depth_load_store(ds.depth_load, ds.depth_store, ds.depth_clear),
                stencil_ops: depth_load_store(ds.stencil_load, ds.stencil_store, ds.stencil_clear),
            });
    let occlusion_query_set =
        descriptor
            .occlusion_query_set
            .and_then(|id| match client.objects.get(&id) {
                Some(Resource::QuerySet(resource)) => {
                    resources.record_query_set(id);
                    Some(resource.query_set.clone())
                }
                _ => {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("render pass occlusion query set is invalid"),
                        },
                    );
                    None
                }
            });
    let timestamp_query_set = descriptor
        .timestamp_writes
        .as_ref()
        .and_then(|writes| match client.objects.get(&writes.query_set) {
            Some(Resource::QuerySet(resource)) => {
                resources.record_query_set(writes.query_set);
                Some(resource.query_set.clone())
            }
            _ => {
                dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render pass timestamp query set is invalid"),
                    },
                );
                None
            }
        });
    let timestamp_writes = descriptor.timestamp_writes.as_ref().and_then(|writes| {
        timestamp_query_set
            .as_ref()
            .map(|query_set| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                end_of_pass_write_index: writes.end_of_pass_write_index,
            })
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(descriptor.label.as_str()),
        color_attachments: &color_attachments,
        depth_stencil_attachment: depth_attachment,
        timestamp_writes,
        occlusion_query_set: occlusion_query_set.as_ref(),
        multiview_mask: None,
    });
    let empty_vertex_buffer = state.borrow().empty_vertex_buffer.clone();
    let mut current_index_buffer: Option<(u64, u64)> = None;
    let mut current_vertex_buffers: Vec<Option<VertexBufferLayoutData>> = Vec::new();
    let mut bound_vertex_buffers: HashMap<u32, u64> = HashMap::new();
    let mut draw_count: u64 = 0;
    let max_immediate_size = state.borrow().webgpu_limits.max_immediate_size;
    let mut immediate_state = ImmediateReplayState::new(max_immediate_size);
    let mut current_pipeline: Option<(naga::valid::ImmediateSlots, u32)> = None;
    let mut wgpu_immediate_dirty = false;
    enum RenderReplayOp {
        Op(RenderOp),
        ResetImmediateState,
    }
    let mut pending: std::collections::VecDeque<RenderReplayOp> =
        operations.into_iter().map(RenderReplayOp::Op).collect();
    while let Some(replay_op) = pending.pop_front() {
        let operation = match replay_op {
            RenderReplayOp::ResetImmediateState => {
                immediate_state.reset_slots();
                wgpu_immediate_dirty = true;
                continue;
            }
            RenderReplayOp::Op(operation) => operation,
        };
        match operation {
            RenderOp::ExecuteBundle(bundle_id) => match client.objects.get(&bundle_id) {
                Some(Resource::RenderBundle(bundle)) => {
                    let compatible = bundle.device == device_id
                        && render_pass_layouts_equal(
                            &pass_color_formats,
                            &bundle.color_formats,
                            pass_depth_stencil_format == bundle.depth_stencil_format,
                            pass_sample_count == bundle.sample_count,
                        )
                        && (!pass_depth_read_only || bundle.depth_read_only)
                        && (!pass_stencil_read_only || bundle.stencil_read_only);
                    if compatible {
                        pending.push_front(RenderReplayOp::ResetImmediateState);
                        for op in bundle.operations.iter().rev() {
                            pending.push_front(RenderReplayOp::Op(op.clone()));
                        }
                        pending.push_front(RenderReplayOp::ResetImmediateState);
                    } else {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from(
                                    "render bundle is not compatible with the render pass",
                                ),
                            },
                        );
                    }
                }
                _ => dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render bundle is invalid"),
                    },
                ),
            },
            RenderOp::BeginOcclusionQuery(query_index) => {
                pass.begin_occlusion_query(query_index);
            }
            RenderOp::EndOcclusionQuery => {
                pass.end_occlusion_query();
            }
            RenderOp::SetPipeline(pipeline_id) => match client.objects.get(&pipeline_id) {
                Some(Resource::RenderPipeline(pipeline)) => {
                    pass.set_pipeline(&pipeline.pipeline);
                    current_vertex_buffers = pipeline.vertex_buffers.clone();
                    current_pipeline =
                        Some((pipeline.immediate_slots_used, pipeline.immediate_size));
                    wgpu_immediate_dirty = true;
                }
                _ => {
                    current_pipeline = None;
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("render pipeline is invalid"),
                        },
                    );
                }
            },
            RenderOp::SetImmediates { offset, data } => {
                if let Err(message) =
                    immediate_state.validate_and_record(offset, &data, max_immediate_size)
                {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message,
                        },
                    );
                }
                wgpu_immediate_dirty = true;
            }
            RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            } => {
                let bind_group = group.and_then(|group_id| match client.objects.get(&group_id) {
                    Some(Resource::BindGroup(group, _, used_resources, _)) => {
                        for resource in used_resources {
                            resources.record(*resource);
                        }
                        Some(group.clone())
                    }
                    _ => {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("render bind group is invalid"),
                            },
                        );
                        None
                    }
                });
                pass.set_bind_group(index, bind_group.as_ref(), &offsets);
            }
            RenderOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                bound_vertex_buffers.remove(&slot);
                if let Some(buffer_id) = buffer
                    && let Some(slice_size) = with_buffer_slice(
                        client,
                        state,
                        device_id,
                        buffer_id,
                        offset,
                        size,
                        4,
                        resources,
                        |slice| match slice {
                            Some(slice) => pass.set_vertex_buffer(slot, slice),
                            None => pass.set_vertex_buffer(slot, empty_vertex_buffer.slice(0..4)),
                        },
                    )
                {
                    bound_vertex_buffers.insert(slot, slice_size);
                }
            }
            RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => {
                let index_size = match format {
                    IndexFormat::Uint16 => 2,
                    IndexFormat::Uint32 => 4,
                };
                if let Some(slice_size) = with_buffer_slice(
                    client,
                    state,
                    device_id,
                    buffer,
                    offset,
                    size,
                    index_size,
                    resources,
                    |slice| {
                        if let Some(slice) = slice {
                            pass.set_index_buffer(slice, format);
                        }
                    },
                ) {
                    current_index_buffer = Some((slice_size, index_size));
                }
            }
            RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if vertex_buffers_out_of_bounds(
                    &current_vertex_buffers,
                    &bound_vertex_buffers,
                    true,
                    first_vertex as u64 + vertex_count as u64,
                    first_instance as u64 + instance_count as u64,
                ) {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("vertex buffer is out of bounds"),
                        },
                    );
                    continue;
                }
                draw_count += 1;
                pass.draw(
                    first_vertex..first_vertex.saturating_add(vertex_count),
                    first_instance..first_instance.saturating_add(instance_count),
                );
            }
            RenderOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if let Some((buffer_size, index_size)) = current_index_buffer {
                    let required = (first_index as u64)
                        .checked_add(index_count as u64)
                        .and_then(|count| count.checked_mul(index_size));
                    if required.is_none_or(|end| end > buffer_size) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("drawIndexed range exceeds index buffer"),
                            },
                        );
                        continue;
                    }
                    if buffer_size == 0 {
                        continue;
                    }
                }
                if vertex_buffers_out_of_bounds(
                    &current_vertex_buffers,
                    &bound_vertex_buffers,
                    false,
                    0,
                    first_instance as u64 + instance_count as u64,
                ) {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("instance vertex buffer is out of bounds"),
                        },
                    );
                    continue;
                }
                draw_count += 1;
                pass.draw_indexed(
                    first_index..first_index.saturating_add(index_count),
                    base_vertex,
                    first_instance..first_instance.saturating_add(instance_count),
                );
            }
            RenderOp::DrawIndirect { buffer, offset } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 16, resources)
                {
                    draw_count += 1;
                    pass.draw_indirect(&buffer, offset);
                }
            }
            RenderOp::DrawIndexedIndirect { buffer, offset } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 20, resources)
                {
                    draw_count += 1;
                    pass.draw_indexed_indirect(&buffer, offset);
                }
            }
            RenderOp::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => {
                pass.set_viewport(x, y, width, height, min_depth, max_depth);
            }
            RenderOp::SetScissorRect {
                x,
                y,
                width,
                height,
            } => {
                pass.set_scissor_rect(x, y, width, height);
            }
            RenderOp::SetBlendConstant(color) => {
                pass.set_blend_constant(wgpu::Color {
                    r: color[0],
                    g: color[1],
                    b: color[2],
                    a: color[3],
                });
            }
            RenderOp::SetStencilReference(reference) => {
                pass.set_stencil_reference(reference);
            }
        }
    }
    if draw_count > descriptor.max_draw_count {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("render pass draw count exceeds maxDrawCount"),
            },
        );
    }
}

fn render_pass_layouts_equal(
    pass_colors: &[Option<TextureFormat>],
    bundle_colors: &[Option<TextureFormat>],
    same_depth_stencil_format: bool,
    same_sample_count: bool,
) -> bool {
    if !same_depth_stencil_format || !same_sample_count {
        return false;
    }
    let trimmed = |formats: &[Option<TextureFormat>]| {
        let mut end = formats.len();
        while end > 0 && formats[end - 1].is_none() {
            end -= 1;
        }
        formats[..end].to_vec()
    };
    trimmed(pass_colors) == trimmed(bundle_colors)
}

fn vertex_buffers_out_of_bounds(
    vertex_buffers: &[Option<VertexBufferLayoutData>],
    bound_sizes: &HashMap<u32, u64>,
    validate_vertex_step: bool,
    vertex_stride_count: u64,
    instance_stride_count: u64,
) -> bool {
    for (slot, layout) in vertex_buffers.iter().enumerate() {
        let Some(layout) = layout else {
            continue;
        };
        let stride_count = match layout.step_mode {
            wgpu::VertexStepMode::Vertex if !validate_vertex_step => continue,
            wgpu::VertexStepMode::Vertex => vertex_stride_count,
            wgpu::VertexStepMode::Instance => instance_stride_count,
        };
        if stride_count == 0 {
            continue;
        }
        let Some(buffer_size) = bound_sizes.get(&(slot as u32)) else {
            continue;
        };
        let last_stride = layout
            .attributes
            .iter()
            .map(|attribute| attribute.offset + attribute.format.size())
            .max()
            .unwrap_or(0);
        let required = (stride_count - 1)
            .saturating_mul(layout.array_stride)
            .saturating_add(last_stride);
        if required > *buffer_size {
            return true;
        }
    }
    false
}

fn depth_load_store<T: Copy>(
    load: Option<LoadOp<()>>,
    store: Option<StoreOp>,
    clear: T,
) -> Option<wgpu::Operations<T>> {
    if load.is_none() && store.is_none() {
        return None;
    }
    Some(wgpu::Operations {
        load: match load.unwrap_or(LoadOp::Load) {
            LoadOp::Load => wgpu::LoadOp::Load,
            LoadOp::Clear(()) => wgpu::LoadOp::Clear(clear),
            LoadOp::DontCare(token) => wgpu::LoadOp::DontCare(token),
        },
        store: store.unwrap_or(StoreOp::Store),
    })
}

#[allow(clippy::too_many_arguments)]
fn with_buffer_slice(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    size: Option<u64>,
    offset_alignment: u64,
    resources: &mut CommandBufferResources,
    f: impl FnOnce(Option<wgpu::BufferSlice<'_>>),
) -> Option<u64> {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex/index buffer is invalid"),
            },
        );
        return None;
    };
    let end = size
        .map(|size| offset.saturating_add(size))
        .unwrap_or(buffer_resource.size);
    if offset > buffer_resource.size
        || end > buffer_resource.size
        || offset > end
        || !offset.is_multiple_of(offset_alignment)
    {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex/index buffer range is invalid"),
            },
        );
        return None;
    }
    resources.record_buffer(buffer_id);
    let buffer = buffer_resource.buffer.clone();
    let slice_size = end - offset;
    let slice = (slice_size > 0).then(|| buffer.slice(offset..end));
    f(slice);
    Some(slice_size)
}

fn buffer_for_indirect(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    size: u64,
    resources: &mut CommandBufferResources,
) -> Option<(wgpu::Buffer, u64)> {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("indirect buffer is invalid"),
            },
        );
        return None;
    };
    if !offset.is_multiple_of(4)
        || offset
            .checked_add(size)
            .is_none_or(|end| end > buffer_resource.size)
    {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("indirect buffer range is invalid"),
            },
        );
        return None;
    }
    resources.record_buffer(buffer_id);
    Some((buffer_resource.buffer.clone(), offset))
}

fn resource_use_is_available(
    client: &ContentTimeline,
    resource: ResourceUse,
    device_id: ObjectId,
) -> bool {
    match resource {
        ResourceUse::Buffer(buffer_id) => matches!(
            client.objects.get(&buffer_id),
            Some(Resource::Buffer(buffer))
                if buffer.device == device_id
                    && !buffer.destroyed
                    && !buffer.mapped
                    && buffer.current_map.is_none()
        ),
        ResourceUse::Texture(texture_id) => matches!(
            client.objects.get(&texture_id),
            Some(Resource::Texture(texture))
                if texture.device == device_id && !texture.destroyed
        ),
        ResourceUse::QuerySet(query_set_id) => matches!(
            client.objects.get(&query_set_id),
            Some(Resource::QuerySet(query_set))
                if query_set.device == device_id && !query_set.destroyed
        ),
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
fn handle_submit(client: &mut ContentTimeline, queue_id: ObjectId, command_buffers: Vec<ObjectId>) {
    let Some(device_id) = (match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => Some(*device),
        _ => None,
    }) else {
        return;
    };
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    if state.borrow().lost {
        return;
    }
    // Step 1 (Device timeline): If any of the following requirements are unmet, generate a validation error, invalidate each GPUCommandBuffer in commandBuffers and return.
    // Note: the [[used_bind_groups]] resource-availability check covers every
    // buffer, texture and query set the command buffer uses, evaluated against
    // the resource state at submit.
    let mut seen = std::collections::HashSet::new();
    let mut validation_message = None;
    for command_buffer_id in &command_buffers {
        if !seen.insert(*command_buffer_id) {
            validation_message.get_or_insert("command buffer is listed more than once");
            continue;
        }
        match client.objects.get(command_buffer_id) {
            Some(Resource::CommandBuffer {
                device,
                buffer,
                resources,
            }) if *device == device_id && buffer.is_some() => {
                if validation_message.is_none()
                    && resources
                        .uses
                        .iter()
                        .any(|resource| !resource_use_is_available(client, *resource, device_id))
                {
                    validation_message = Some("command buffer resource is not available");
                }
            }
            _ => {
                validation_message.get_or_insert("command buffer is invalid");
            }
        }
    }
    if let Some(message) = validation_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from(message),
            },
        );
        for command_buffer_id in command_buffers {
            if let Some(Resource::CommandBuffer {
                buffer, resources, ..
            }) = client.objects.get_mut(&command_buffer_id)
            {
                buffer.take();
                resources.uses.clear();
            }
        }
        return;
    }
    // Step 2 (Device timeline): For each commandBuffer in commandBuffers:
    // Step 2.1 (Device timeline): Invalidate commandBuffer.
    let mut taken = Vec::with_capacity(command_buffers.len());
    for command_buffer_id in command_buffers {
        if let Some(Resource::CommandBuffer {
            buffer, resources, ..
        }) = client.objects.get_mut(&command_buffer_id)
        {
            if let Some(buffer) = buffer.take() {
                taken.push(buffer);
            }
            resources.uses.clear();
        }
    }
    // Step 3 (Device timeline): Issue the subsequent steps on the Queue timeline of this:
    // Note: the queue-timeline steps run in flush_device, which passes the held
    // wgpu command buffers to wgpu::Queue::submit.
    state.borrow_mut().held.extend(taken);
}

/// Passes the held wgpu command buffers to `wgpu::Queue::submit`, running the
/// queue-timeline steps of <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>.
fn flush_device(state: &Rc<RefCell<DeviceState>>) {
    let mut state = state.borrow_mut();
    if state.lost {
        state.held.clear();
        return;
    }
    let held: Vec<wgpu::CommandBuffer> = state.held.drain(..).collect();
    state.queue.submit(held);
}

fn flush_all_devices(client: &ContentTimeline) {
    let mut states = Vec::new();
    for resource in client.objects.values() {
        if let Resource::Device(state) = resource {
            states.push(Rc::clone(state));
        }
    }
    for state in states {
        flush_device(&state);
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
fn handle_on_submitted_work_done(
    event_tx: &Sender<BackendEvent>,
    client: &mut ContentTimeline,
    queue_id: ObjectId,
    request: RequestId,
) {
    let Some(device_id) = (match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => Some(*device),
        _ => None,
    }) else {
        return;
    };
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    flush_device(&state);
    trace_event(
        client,
        "OnSubmittedWorkDoneDevice",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
        ],
    );
    let client_id = client.client;
    let steps_sender = client.steps_sender();
    // Step 1 (Device timeline): Let event occur upon the completion of all currently-enqueued operations.
    // Note: on a lost device the listener's lost condition completes the
    // event without waiting on the queue.
    if !state.borrow().lost {
        let queue = state.borrow().queue.clone();
        let callback_tx = event_tx.clone();
        queue.on_submitted_work_done(move || {
            if let Err(send_error) = callback_tx.send(BackendEvent::TimelineEvent {
                client: client_id,
                device: device_id,
                event: request,
                data: TimelineEventData::WorkDone,
            }) {
                error!("[webgpu] failed to report submitted work done event: {send_error}");
            }
        });
    }
    // Step 2 (Device timeline): Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
    // Note: content resolves the promise (content-timeline step 1) when it
    // receives the WorkDone reply.
    listen_for_timeline_event(
        &state,
        request,
        Box::new(move |outcome| {
            match outcome {
                TimelineEventOutcome::Completed(TimelineEventData::WorkDone)
                | TimelineEventOutcome::DeviceLost => {}
                _ => unreachable!("work done listener received another timeline event"),
            }
            steps_sender.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::WorkDone { request },
            );
        }),
    );
    if !state.borrow().lost {
        send_poll_request(&state, event_tx);
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
fn handle_push_error_scope(client: &mut ContentTimeline, device_id: ObjectId, filter: ErrorFilter) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    flush_device(&state);
    // Step 1 (Device timeline): Let scope be a new GPU error scope.
    // Step 2 (Device timeline): Set scope.[[filter]] to filter.
    // Step 3 (Device timeline): Push scope onto this.[[errorScopeStack]].
    state.borrow_mut().error_scopes.push(BackendErrorScope {
        filter,
        errors: Vec::new(),
    });
    trace_event(
        client,
        "PushErrorScope",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(error_filter_name(filter)),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
fn handle_pop_error_scope(client: &mut ContentTimeline, device_id: ObjectId, request: RequestId) {
    let Some(state) = device_state(client, device_id) else {
        trace_event(
            client,
            "PopErrorScope",
            vec![
                trace::trace_id(client.client, device_id),
                String::from("operation-error"),
                trace::request_id(client.client, request),
            ],
        );
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::ErrorScope {
                request,
                result: ErrorScopeResult::OperationError,
            },
        );
        return;
    };
    flush_device(&state);
    // Step 1 (Device timeline): If this is lost:
    // Step 1.1.1 (Content timeline): Resolve promise with null.
    // Note: content resolves the promise with null when it receives Error(None).
    if state.borrow().lost {
        trace_event(
            client,
            "PopErrorScope",
            vec![
                trace::trace_id(client.client, device_id),
                String::from("null"),
                trace::request_id(client.client, request),
            ],
        );
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::ErrorScope {
                request,
                result: ErrorScopeResult::Error(None),
            },
        );
        return;
    }
    // Step 2 (Device timeline): If any of the following requirements are unmet: this.[[errorScopeStack]].size must be > 0. Then issue the following steps on contentTimeline and return:
    // Step 2.1 (Content timeline): Reject promise with an OperationError.
    // Step 3 (Device timeline): Let scope be the result of popping an item off of this.[[errorScopeStack]].
    let popped = state.borrow_mut().error_scopes.pop();
    let Some(scope) = popped else {
        trace_event(
            client,
            "PopErrorScope",
            vec![
                trace::trace_id(client.client, device_id),
                String::from("operation-error"),
                trace::request_id(client.client, request),
            ],
        );
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::ErrorScope {
                request,
                result: ErrorScopeResult::OperationError,
            },
        );
        return;
    };
    // Step 4 (Device timeline): Let error be any one of the items in scope.[[errors]], or null if there are none.
    // Step 5 (Device timeline): At an unspecified point now or in the future, issue the subsequent steps on contentTimeline.
    // Step 1 (Content timeline): Resolve promise with error.
    // Note: the first recorded error is selected; content creates the
    // GPUError object and resolves the promise from this reply.
    let error = scope.errors.into_iter().next();
    let result_name = match &error {
        Some(data) => gpu_error_kind_name(data.kind),
        None => "null",
    };
    trace_event(
        client,
        "PopErrorScope",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(result_name),
            trace::request_id(client.client, request),
        ],
    );
    client.queue_global_task_for_gpudevice(
        device_id,
        ContentTimelineSteps::ErrorScope {
            request,
            result: ErrorScopeResult::Error(error),
        },
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-destroy>
fn handle_destroy_device(client: &mut ContentTimeline, device_id: ObjectId) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    flush_device(&state);
    let device = state.borrow().device.clone();
    // Step 1 (Device timeline): Lose the device(this.[[device]], "destroyed").
    // Note: content unmaps the device's buffers (content-timeline step 1)
    // before sending this call.
    client.lose_device(device_id, DeviceLostReason::Destroyed, String::new());
    device.destroy();
}

impl ContentTimeline {
    /// <https://www.w3.org/TR/webgpu/#lose-the-device>
    fn lose_device(&mut self, device_id: ObjectId, reason: DeviceLostReason, message: String) {
        // Note: This runs the Device timeline steps of lose the device and issues the content timeline steps of step 2.
        let Some(state) = device_state(self, device_id) else {
            return;
        };
        // Step 1 (Device timeline): Invalidate device.
        let listeners = {
            let mut state = state.borrow_mut();
            if state.lost {
                return;
            }
            state.lost = true;
            state.held.clear();
            std::mem::take(&mut state.timeline_listeners)
        };
        let reason_name = match reason {
            DeviceLostReason::Destroyed => "destroyed",
            DeviceLostReason::Unknown => "unknown",
        };
        trace_event(
            self,
            "LoseDevice",
            vec![
                trace::trace_id(self.client, device_id),
                String::from(reason_name),
            ],
        );
        // Step 2 (Device timeline): Issue the following steps on the content timeline of device.[[content device]]:
        // Step 2.1 (Content timeline): Resolve device.lost with a new GPUDeviceLostInfo with reason set to reason and message set to an implementation-defined value.
        // Note: content resolves device.lost from this DeviceLost reply.
        self.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::DeviceLost {
                device: device_id,
                reason,
                message,
            },
        );
        // Step 3 (Device timeline): Complete any outstanding steps that are waiting until device becomes lost.
        // Note: each pending timeline-event listener issues its steps with the
        // device-lost outcome, in registration order.
        for (_, listener) in listeners {
            listener(TimelineEventOutcome::DeviceLost);
        }
    }

    fn dispatch_all_errors(&self) {
        let mut states = Vec::new();
        for (device_id, resource) in &self.objects {
            if let Resource::Device(state) = resource {
                states.push((*device_id, Rc::clone(state)));
            }
        }
        for (device_id, state) in states {
            let errors = drain_wgpu_errors(&state);
            for error in errors {
                dispatch_one_error(self, device_id, &state, describe_wgpu_error(error));
            }
        }
    }
}

/// Whether a live command buffer, open encoder or render bundle still
/// references resources that cannot be looked up again once removed from the
/// object table. An object already in `pending_releases` does not block its
/// own release: its content-side wrapper is gone, so no further command can
/// use it.
fn has_blocking_command_work(client: &ContentTimeline, pending: &[ObjectId]) -> bool {
    client.objects.iter().any(|(id, resource)| {
        !pending.contains(id)
            && match resource {
                Resource::CommandEncoder(encoder) => encoder.state == CommandEncoderState::Open,
                Resource::RenderBundleEncoder(encoder) => !encoder.finished,
                Resource::CommandBuffer { buffer, .. } => buffer.is_some(),
                Resource::RenderBundle(_) => true,
                _ => false,
            }
    })
}

fn flush_pending_releases(client: &mut ContentTimeline) {
    if client.pending_releases.is_empty() {
        return;
    }
    let pending = std::mem::take(&mut client.pending_releases);
    if has_blocking_command_work(client, &pending) {
        client.pending_releases = pending;
        return;
    }
    for object in pending {
        if matches!(
            client.objects.get(&object),
            None | Some(Resource::Device(_) | Resource::Queue { .. })
        ) {
            continue;
        }
        if let Some(Resource::BindGroup(group, external_textures, _, _)) =
            client.objects.remove(&object)
        {
            drop(group);
            drop(external_textures);
        }
    }
}

fn drain_wgpu_errors(state: &Rc<RefCell<DeviceState>>) -> Vec<wgpu::Error> {
    let state = state.borrow();
    let mut errors = Vec::new();
    while let Ok(error) = state.uncaptured_errors_rx.try_recv() {
        errors.push(error);
    }
    errors
}

fn describe_wgpu_error(error: wgpu::Error) -> GpuErrorData {
    let kind = match error {
        wgpu::Error::OutOfMemory { .. } => GpuErrorKind::OutOfMemory,
        wgpu::Error::Validation { .. } => GpuErrorKind::Validation,
        wgpu::Error::Internal { .. } => GpuErrorKind::Internal,
    };
    GpuErrorData {
        kind,
        message: error.to_string(),
    }
}

fn error_kind_matches_filter(kind: GpuErrorKind, filter: ErrorFilter) -> bool {
    matches!(
        (kind, filter),
        (GpuErrorKind::Validation, ErrorFilter::Validation)
            | (GpuErrorKind::OutOfMemory, ErrorFilter::OutOfMemory)
            | (GpuErrorKind::Internal, ErrorFilter::Internal)
    )
}

fn dispatch_one_error(
    client: &ContentTimeline,
    device_id: ObjectId,
    state: &Rc<RefCell<DeviceState>>,
    error: GpuErrorData,
) {
    if state.borrow().lost {
        return;
    }
    client.error_generated.set(true);
    let kind_name = gpu_error_kind_name(error.kind);
    let captured = {
        let mut state = state.borrow_mut();
        let position = state
            .error_scopes
            .iter()
            .rposition(|scope| error_kind_matches_filter(error.kind, scope.filter));
        if let Some(position) = position {
            state.error_scopes[position].errors.push(error.clone());
            true
        } else {
            false
        }
    };
    trace_event(
        client,
        "DispatchError",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(kind_name),
            String::from(if captured { "captured" } else { "uncaptured" }),
        ],
    );
    if !captured {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::UncapturedError {
                device: device_id,
                error,
            },
        );
    }
}

fn send_poll_request(state: &Rc<RefCell<DeviceState>>, event_tx: &Sender<BackendEvent>) {
    send_poll_request_with_done(state, event_tx, None);
}

fn send_poll_request_with_done(
    state: &Rc<RefCell<DeviceState>>,
    event_tx: &Sender<BackendEvent>,
    done: Option<DevicePollDone>,
) {
    let (sender, device) = {
        let state = state.borrow();
        (state.poll_request_tx.clone(), state.device.clone())
    };
    if let Some(sender) = sender
        && let Err(send_error) = sender.send(WebGpuPollRequest {
            device,
            event_tx: event_tx.clone(),
            done,
        })
    {
        error!("[webgpu] failed to request a device poll: {send_error}");
    }
}
