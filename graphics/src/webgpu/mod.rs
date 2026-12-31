//! WebGPU backend: the WebGPU thread, its per-client object tables, error
//! scopes, buffer mapping and command replay on top of `wgpu`.

mod buffer;
mod encoder;
mod limits;
mod pipeline;
mod presentation;
mod shader_validation;
mod trace;
mod usage;

use buffer::{
    BufferResource, handle_create_buffer, handle_destroy_buffer, handle_map_async, handle_unmap,
    handle_write_buffer,
};
use encoder::{
    handle_command_encoder_action, handle_create_command_encoder,
    handle_create_render_bundle_encoder, handle_finish, handle_finish_render_bundle,
    handle_render_bundle_encoder_action, resource_use_is_available,
};
use pipeline::{
    handle_create_bind_group, handle_create_bind_group_layout, handle_create_compute_pipeline,
    handle_create_compute_pipeline_async, handle_create_pipeline_layout,
    handle_create_render_pipeline, handle_create_render_pipeline_async, handle_create_sampler,
    handle_create_shader_module, handle_get_bind_group_layout, handle_get_compilation_info,
    texture_view_format_compatible,
};
#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
use presentation::CanvasSurfaces;
use presentation::{BlitPipelines, handle_present};

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, unbounded};
use ipc::{IpcSender, IpcSharedRegion};
use ipc_messages::content::CanvasId;
use ipc_messages::webgpu::{
    AdapterOptions, AdapterReply, CanvasAlphaMode, ClientId, CompilationMessageData, ComputeOp,
    ContentTimelineSteps, DeviceRequestError, DeviceTimeline, EncoderOp, ErrorFilter,
    ErrorScopeResult, GpuErrorData, GpuErrorKind, ObjectId, RenderOp, RenderPassDescriptorData,
    RenderPassTimestampWritesData, RequestId, VertexBufferLayoutData, WebGpuCommand, WebGpuReply,
};
use log::{error, info};
use usage::{Subresource, Usage, UsageScope};
use verification::TraceSender;
use wgpu::naga;
use wgpu::{
    Backends, ExternalTexture, Features, Instance, InstanceDescriptor, InstanceFlags, MapMode,
    PollType, RequestAdapterOptions, TextureAspect, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDimension,
};
use wgpu_types::{
    DeviceLostReason, DownlevelFlags, Limits, QuerySetDescriptor, QueryType, TexelCopyTextureInfo,
    TextureDescriptor, TextureViewDescriptor,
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

/// A request to the WebGPU GPU poll thread to poll a WebGPU device and
/// deliver its pending presentation completion, if any.
struct WebGpuPollRequest {
    /// The device to poll.
    device: wgpu::Device,
    /// The WebGPU thread's backend event sender.
    event_tx: Sender<BackendEvent>,
    /// The presentation completion delivered after the poll.
    done: Option<DevicePollDone>,
}

impl WebGpuPollRequest {
    /// Blocks in `device.poll(Wait)` on the WebGPU poll thread and sends the
    /// presentation completion to the WebGPU thread.
    fn poll(self) {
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
    /// Whether the WebGPU thread is still accepting work.
    enabled: Cell<bool>,
    /// The thread handle for joining on shutdown.
    join: Option<JoinHandle<()>>,
    /// The WebGPU device poll thread handle.
    poll_join: Option<JoinHandle<()>>,
}

impl WebGpuRuntime {
    pub fn start() -> Self {
        let (sender, receiver) = unbounded();
        let (presentation_tx, presentation_rx) = unbounded();
        let (poll_request_tx, poll_request_rx) = unbounded::<WebGpuPollRequest>();
        let poll_join = match std::thread::Builder::new()
            .name(String::from("formal-web:webgpu-poll"))
            .spawn(move || {
                while let Ok(request) = poll_request_rx.recv() {
                    let outcome = catch_unwind(AssertUnwindSafe(|| request.poll()));
                    if let Err(panic_payload) = outcome {
                        error!(
                            "[webgpu] panic polling WebGPU device: {}",
                            panic_message(&panic_payload)
                        );
                    }
                }
            }) {
            Ok(join) => Some(join),
            Err(spawn_error) => {
                error!("[webgpu] failed to spawn WebGPU poll thread: {spawn_error}");
                None
            }
        };
        let join = if poll_join.is_some() {
            match std::thread::Builder::new()
                .name(String::from("formal-web:webgpu"))
                .spawn(move || run_webgpu_thread(receiver, presentation_tx, poll_request_tx))
            {
                Ok(join) => Some(join),
                Err(spawn_error) => {
                    error!("[webgpu] failed to spawn WebGPU thread: {spawn_error}");
                    None
                }
            }
        } else {
            drop(presentation_tx);
            drop(poll_request_tx);
            None
        };
        let enabled = Cell::new(join.is_some());
        Self {
            sender,
            presentation_rx,
            enabled,
            join,
            poll_join,
        }
    }

    pub fn presentation_receiver(&self) -> &Receiver<WebGpuPresentationEvent> {
        &self.presentation_rx
    }

    pub fn send(&self, command: WebGpuCommand, shmem_regions: HashMap<usize, IpcSharedRegion>) {
        if !self.enabled.get() {
            return;
        }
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
        if !self.enabled.get() {
            return;
        }
        if let Err(send_error) = self.sender.send(WebGpuInput::SetTraceSender(trace_sender)) {
            error!("[webgpu] failed to forward the trace sender to WebGPU thread: {send_error}");
        }
    }

    pub fn disable(&self) {
        self.enabled.set(false);
    }

    pub fn shutdown(&mut self) {
        self.enabled.set(false);
        let (placeholder_sender, _) = unbounded();
        let sender = std::mem::replace(&mut self.sender, placeholder_sender);
        drop(sender);
        if let Some(join) = self.join.take()
            && let Err(join_error) = join.join()
        {
            error!("[webgpu] WebGPU thread panicked: {join_error:?}");
        }
        if let Some(join) = self.poll_join.take()
            && let Err(join_error) = join.join()
        {
            error!("[webgpu] WebGPU poll thread panicked: {join_error:?}");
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
    /// The device whose device-timeline call is currently being traced.
    current_operation_device: Cell<Option<ObjectId>>,
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    /// The per-canvas presentation surfaces.
    canvas_surfaces: HashMap<CanvasId, CanvasSurfaces>,
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    /// The next texture id assigned to a presentation surface.
    next_presentation_texture_id: u64,
}

impl ContentTimeline {
    fn record_operation_error(&self, device_id: ObjectId) {
        if self.current_operation_device.get() == Some(device_id) {
            self.error_generated.set(true);
        }
    }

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

struct BackendErrorScope {
    /// The error filter this scope observes.
    filter: ErrorFilter,
    /// The errors observed by this scope.
    errors: Vec<GpuErrorData>,
}

enum PendingQueueStep {
    Submit(wgpu::CommandBuffer),
    WriteBuffer {
        buffer: wgpu::Buffer,
        offset: u64,
        data: Vec<u8>,
    },
    WriteTexture {
        texture: wgpu::Texture,
        mip_level: u32,
        origin: wgpu::Origin3d,
        aspect: wgpu::TextureAspect,
        layout: wgpu::TexelCopyBufferLayout,
        size: wgpu::Extent3d,
        data: Vec<u8>,
    },
    Unmap {
        buffer: wgpu::Buffer,
    },
    Map {
        buffer: wgpu::Buffer,
        buffer_id: ObjectId,
        request: RequestId,
        mode_flags: u32,
        offset: u64,
        size: u64,
    },
    WorkDone {
        request: RequestId,
    },
}

struct DeviceState {
    /// The backend device object id.
    device_id: ObjectId,
    /// The backend device.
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
    /// Queue-timeline steps accumulated for the next SubmitQueues batch.
    pending_queue_steps: Vec<PendingQueueStep>,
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
        self.pending_queue_steps.clear();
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
                    if let Some(client_id) = client_id {
                        recover_client(&mut clients, client_id, message);
                    }
                }
            }
            recv(event_rx) -> event => {
                let Ok(event) = event else { break };
                let client_id = event_client_id(&event);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    handle_backend_event(
                        &event_tx,
                        &mut clients,
                        &poll_request_tx,
                        event,
                        &presentation_tx,
                    );
                }));
                if let Err(panic_payload) = result {
                    let message = panic_message(&panic_payload);
                    error!("[webgpu] panic handling backend event for client {client_id:?}: {message}");
                    if let Some(client_id) = client_id {
                        recover_client(&mut clients, client_id, message);
                    }
                }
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
        WebGpuCommand::ReleaseCanvas { .. } | WebGpuCommand::ReleaseClientsForEventLoop { .. } => {
            return None;
        }
    })
}

fn event_client_id(event: &BackendEvent) -> Option<ClientId> {
    Some(match event {
        BackendEvent::Map { client, .. } => *client,
        BackendEvent::DeviceLost { client, .. } => *client,
        BackendEvent::Errors { client } => *client,
        BackendEvent::AdapterReady { client, .. } => *client,
        BackendEvent::DeviceReady { client, .. } => *client,
        BackendEvent::TimelineEvent { client, .. } => *client,
        BackendEvent::PresentationDone(_) => return None,
        #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
        BackendEvent::PresentationPixels { .. } => return None,
        #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
        BackendEvent::PresentationFailed { .. } => return None,
    })
}

fn release_client(clients: &mut HashMap<ClientId, ContentTimeline>, client: ClientId) {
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

/// Loses the client's devices and drops its object table after a caught panic;
/// the client stays registered so later calls still settle their promises.
fn recover_client(
    clients: &mut HashMap<ClientId, ContentTimeline>,
    client_id: ClientId,
    message: String,
) {
    if let Some(client) = clients.get_mut(&client_id) {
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
        client.pending_releases.clear();
        #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
        client.canvas_surfaces.clear();
    }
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
                    current_operation_device: Cell::new(None),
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
            release_client(clients, client);
        }
        WebGpuCommand::ReleaseClientsForEventLoop { event_loop } => {
            let client_ids: Vec<ClientId> = clients
                .keys()
                .filter(|client| client.event_loop == event_loop)
                .copied()
                .collect();
            for client in client_ids {
                info!("[webgpu] release client {client:?} for event loop {event_loop:?}");
                release_client(clients, client);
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
            content_timeline.dispatch_all_errors();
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
            content_timeline.current_operation_device.set(None);
            flush_pending_releases(content_timeline);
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
    /// Device timeline steps:
    fn handle_adapter_ready(
        &mut self,
        request: RequestId,
        adapter_id: ObjectId,
        force_fallback_adapter: bool,
        result: Option<wgpu::Adapter>,
    ) {
        // Step 3: Set adapter to either:
        // Step 4: Issue the resolution steps on contentTimeline.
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
    /// Device timeline steps:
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
        // Step 3.4: Let device be the result of creating a new device from adapter with descriptor.
        // Step 3.5: Set adapter.[[adapter]].[[state]] to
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
    /// Device timeline steps:
    fn handle_work_done_complete(&self, device: ObjectId, event: RequestId) {
        // Step 1: Let event occur upon the completion of all currently-enqueued operations.
        // Step 2: Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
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
    /// Device timeline steps:
    fn handle_compilation_info_complete(
        &self,
        device: ObjectId,
        event: RequestId,
        messages: Vec<CompilationMessageData>,
    ) {
        // Step 1: Let event occur upon the (successful or unsuccessful) completion of shader module creation for this.
        // Step 2: Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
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
        DeviceTimeline::SubmitQueues => submit_all_queues(client, event_tx),
        DeviceTimeline::SubmitQueuesForQueue { queue } => {
            if let Some(state) = queue_device(client, queue) {
                submit_queues(client, &state, event_tx);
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
/// Device timeline steps:
fn handle_request_adapter(
    instance: &Instance,
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ContentTimeline,
    request: RequestId,
    adapter_id: ObjectId,
    options: AdapterOptions,
) {
    // Step 1.1: options.featureLevel must be a feature level string.
    // Step 1.2: Let adapter be null, issue the resolution steps on contentTimeline, and return.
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
        // Step 3: Set adapter to either: A new adapter object chosen according to the rules in § 4.2.2 Adapter Selection and the criteria in options, adhering to § 4.2.1 Adapter Capability Guarantees, with the capabilities determined in an implementation-defined way by the user agent. null, if the user agent is unable to return an adapter, or makes an implementation-defined choice not to return an adapter.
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
/// Device timeline steps:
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

    // Step 1: If any of the following requirements are unmet: The set of values in descriptor.requiredFeatures must be a subset of those in adapter.[[features]]. Then issue the following steps on contentTimeline and return:
    // Step 1.1: Reject promise with a TypeError.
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
    // Step 2: All of the requirements in the following steps must be met.
    // Step 2.1: adapter.[[state]] must not be "consumed".
    // Step 2.3: Reject promise with an OperationError.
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
    // Step 2.2: For each [key, value] in descriptor.requiredLimits for which value is not undefined:
    let mut device_limits = Limits::defaults();
    if raw_features.contains(Features::IMMEDIATES) && raw_limits.max_immediate_size > 0 {
        device_limits.max_immediate_size =
            limits::WEBGPU_DEFAULT_MAX_IMMEDIATE_SIZE.min(raw_limits.max_immediate_size);
    }
    for (name, requested_value) in &required_limits {
        // Step 2.2.1: key must be the name of a member of supported limits.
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
        // Step 2.2.3: If key’s class is alignment, value must be a power of 2 less than 2^32.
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
        // Step 2.2.2: value must be no better than adapter.[[limits]][key].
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
        // Step 3.4: Let device be the result of creating a new device from adapter with descriptor.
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
        device_id,
        device,
        queue,
        webgpu_limits,
        webgpu_features,
        internal_features,
        downlevel_flags,
        pending_queue_steps: Vec::new(),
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

/// Runs one Device timeline operation with wgpu errors attributed to
/// `device_id`, then reports whether the operation generated a `GPUError`.
fn run_device_operation(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    operation: impl FnOnce(&mut ContentTimeline),
) -> bool {
    client.current_operation_device.set(Some(device_id));
    operation(client);
    client.dispatch_all_errors();
    client.current_operation_device.set(None);
    client.error_generated.get()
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

fn queue_device(client: &ContentTimeline, queue_id: ObjectId) -> Option<Rc<RefCell<DeviceState>>> {
    match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => device_state(client, *device),
        _ => None,
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createtexture>
/// Device timeline steps:
fn handle_create_texture(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    texture_id: ObjectId,
    descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    canvas: Option<(CanvasId, CanvasAlphaMode)>,
) {
    let errored = run_device_operation(client, device_id, |client| {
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
                != wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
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
            if !size.width.is_multiple_of(block_width) || !size.height.is_multiple_of(block_height)
            {
                validation_message =
                    Some(String::from("compressed texture size is not block aligned"));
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
        // Step 1: If any of the following conditions are unsatisfied generate a validation error, invalidate t and return.
        // Step 2: Set t.[[viewFormats]] to descriptor.viewFormats.
        // Step 3: Create a device allocation for t where each block has an equivalent texel representation to a block with a bit representation of zero. If the allocation fails without side-effects, generate an out-of-memory error, invalidate t, and return.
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
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, texture_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("texture"),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
/// Device timeline steps:
fn handle_destroy_texture(client: &mut ContentTimeline, texture_id: ObjectId) {
    let destroyed = match client.objects.get_mut(&texture_id) {
        Some(Resource::Texture(texture)) if !texture.destroyed => {
            // Step 1: Set this.[[destroyed]] to true.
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
/// Device timeline steps:
fn handle_create_texture_view(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    texture_id: ObjectId,
    view_id: ObjectId,
    descriptor: TextureViewDescriptor<String>,
    swizzle: String,
) {
    let errored = run_device_operation(client, device_id, |client| {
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
            // Step 1: Set descriptor to the result of resolving GPUTextureViewDescriptor defaults for this with descriptor.
            // Step 2: If any of the following conditions are unsatisfied generate a validation error, invalidate view and return.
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
            // Step 3: Let view be a new GPUTextureView object.
            // Step 4: Set view.[[texture]] to this.
            // Step 5: Set view.[[descriptor]] to descriptor.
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
            // Step 6: If descriptor.usage contains RENDER_ATTACHMENT: Let renderExtent be compute render extent([this.width, this.height, this.depthOrArrayLayers], descriptor.baseMipLevel). Set view.[[renderExtent]] to renderExtent.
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
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, view_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("textureView"),
            trace::trace_id(client.client, texture_id),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-configure>
/// Device timeline steps:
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
    // Step 1: If any of the following requirements are unmet, generate a validation error and return.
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

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createqueryset>
/// Device timeline steps:
fn handle_create_query_set(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    query_set_id: ObjectId,
    descriptor: QuerySetDescriptor<String>,
) {
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(query_set_id, Resource::Invalid);
            return;
        };
        // Step 1: If any of the following requirements are unmet, generate a validation error, invalidate q and return.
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
        // Step 2: Create a device allocation for q where each entry in the query set is zero. If the allocation fails without side-effects, generate an out-of-memory error, invalidate q, and return.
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
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, query_set_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("querySet"),
        ],
    );
}

#[allow(clippy::too_many_arguments)]
/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
/// Device timeline steps:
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
    let texture_id = destination.texture;
    let device_id = match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => *device,
        _ => return,
    };
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = queue_device(client, queue_id) else {
            return;
        };
        if state.borrow().lost {
            return;
        }
        // Step 1: Let aligned be false.
        // Step 2: Let dataLength be dataBytes.length.
        // Step 3: If any of the following conditions are unsatisfied, generate a validation error and return. destination.texture.[[destroyed]] is false. validating texture buffer copy(destination, dataLayout, dataLength, size, COPY_DST, aligned) returns true.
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
        // Step 4: Issue the subsequent steps on the Queue timeline of this.
        // Step 1: Let blockWidth be the texel block width of destination.texture.
        // Step 2: Let blockHeight be the texel block height of destination.texture.
        // Step 3: Let dstOrigin be destination.origin;
        // Step 4: Let dstBlockOriginX be (dstOrigin.x ÷ blockWidth).
        // Step 5: Let dstBlockOriginY be (dstOrigin.y ÷ blockHeight).
        // Step 6: Let blockColumns be (copySize.width ÷ blockWidth).
        // Step 7: Let blockRows be (copySize.height ÷ blockHeight).
        // Step 8: Assert that dstBlockOriginX, dstBlockOriginY, blockColumns, and blockRows are integers.
        // Step 9: For each z in the range [0, copySize.depthOrArrayLayers − 1]: ... Set texel block ... to be an equivalent texel representation to the texel block described by dataBytes at offset blockOffset.
        // Note: wgpu::Queue::write_texture performs these queue-timeline texel
        // copies once submit_queues runs the batch.
        let has_pending = !state.borrow().pending_queue_steps.is_empty();
        if has_pending {
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::WriteTexture {
                    texture: texture.texture.clone(),
                    mip_level: destination.mip_level,
                    origin: destination.origin,
                    aspect: destination.aspect,
                    layout,
                    size,
                    data: bytes[..data_len].to_vec(),
                });
        } else {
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
    });
    trace_event(
        client,
        "WriteTexture",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            trace::trace_id(client.client, texture_id),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
/// Device timeline steps:
fn handle_submit(client: &mut ContentTimeline, queue_id: ObjectId, command_buffers: Vec<ObjectId>) {
    let Some(device_id) = (match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => Some(*device),
        _ => None,
    }) else {
        return;
    };
    let submit_dependencies = command_buffers.clone();
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            return;
        };
        if state.borrow().lost {
            return;
        }
        // Step 1: If any of the following requirements are unmet, generate a validation error, invalidate each GPUCommandBuffer in commandBuffers and return.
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
                        && resources.uses.iter().any(|resource| {
                            !resource_use_is_available(client, *resource, device_id)
                        })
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
        // Step 2: For each commandBuffer in commandBuffers:
        // Step 2.1: Invalidate commandBuffer.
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
        // Step 3: Issue the subsequent steps on the Queue timeline of this:
        // Note: the Queue-timeline steps are batched in pending_queue_steps and
        // run by submit_queues.
        let mut state_ref = state.borrow_mut();
        for command_buffer in taken {
            state_ref
                .pending_queue_steps
                .push(PendingQueueStep::Submit(command_buffer));
        }
    });
    let mut args = vec![
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
    ];
    args.extend(
        submit_dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Submit", args);
}

/// Runs the batched Queue timeline steps in order, performing
/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit> step 3:
/// "Issue the subsequent steps on the Queue timeline of this:".
fn submit_queues(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    event_tx: &Sender<BackendEvent>,
) {
    let mut state_ref = state.borrow_mut();
    if state_ref.lost {
        state_ref.pending_queue_steps.clear();
        return;
    }
    if state_ref.pending_queue_steps.is_empty() {
        return;
    }
    let device_id = state_ref.device_id;
    trace_event(
        client,
        "SubmitQueues",
        vec![trace::trace_id(client.client, device_id)],
    );
    let steps = std::mem::take(&mut state_ref.pending_queue_steps);
    let queue = state_ref.queue.clone();
    let client_id = client.client;
    let mut needs_poll = false;
    let mut command_buffers = Vec::new();
    for step in steps {
        match step {
            PendingQueueStep::Submit(command_buffer) => command_buffers.push(command_buffer),
            PendingQueueStep::WriteBuffer {
                buffer,
                offset,
                data,
            } => {
                if !command_buffers.is_empty() {
                    queue.submit(command_buffers.drain(..));
                }
                queue.write_buffer(&buffer, offset, &data);
            }
            PendingQueueStep::WriteTexture {
                texture,
                mip_level,
                origin,
                aspect,
                layout,
                size,
                data,
            } => {
                if !command_buffers.is_empty() {
                    queue.submit(command_buffers.drain(..));
                }
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level,
                        origin,
                        aspect,
                    },
                    &data,
                    layout,
                    size,
                );
            }
            PendingQueueStep::Unmap { buffer } => {
                if !command_buffers.is_empty() {
                    queue.submit(command_buffers.drain(..));
                }
                buffer.unmap();
            }
            PendingQueueStep::Map {
                buffer,
                buffer_id,
                request,
                mode_flags,
                offset,
                size,
            } => {
                if !command_buffers.is_empty() {
                    queue.submit(command_buffers.drain(..));
                }
                start_map_async(
                    event_tx, client_id, device_id, buffer, buffer_id, request, mode_flags, offset,
                    size,
                );
                needs_poll = true;
            }
            PendingQueueStep::WorkDone { request } => {
                if !command_buffers.is_empty() {
                    queue.submit(command_buffers.drain(..));
                }
                register_work_done_callback(event_tx, client_id, device_id, &queue, request);
                needs_poll = true;
            }
        }
    }
    if !command_buffers.is_empty() {
        queue.submit(command_buffers);
    }
    drop(state_ref);
    if needs_poll {
        send_poll_request(state, event_tx);
    }
}

fn submit_all_queues(client: &ContentTimeline, event_tx: &Sender<BackendEvent>) {
    let mut states = Vec::new();
    for resource in client.objects.values() {
        if let Resource::Device(state) = resource {
            states.push(Rc::clone(state));
        }
    }
    for state in states {
        submit_queues(client, &state, event_tx);
    }
}

#[allow(clippy::too_many_arguments)]
fn start_map_async(
    event_tx: &Sender<BackendEvent>,
    client_id: ClientId,
    device_id: ObjectId,
    buffer: wgpu::Buffer,
    buffer_id: ObjectId,
    request: RequestId,
    mode_flags: u32,
    offset: u64,
    size: u64,
) {
    let map_mode = if mode_flags == 0x1 {
        MapMode::Read
    } else {
        MapMode::Write
    };
    let callback_tx = event_tx.clone();
    buffer
        .slice(offset..offset + size)
        .map_async(map_mode, move |result| {
            if let Err(send_error) = callback_tx.send(BackendEvent::Map {
                client: client_id,
                device: device_id,
                buffer: buffer_id,
                request,
                success: result.is_ok(),
            }) {
                error!("[webgpu] failed to report map result: {send_error}");
            }
        });
}

fn register_work_done_callback(
    event_tx: &Sender<BackendEvent>,
    client_id: ClientId,
    device_id: ObjectId,
    queue: &wgpu::Queue,
    request: RequestId,
) {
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

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
/// Device timeline steps:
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
    // Step 1: Let event occur upon the completion of all currently-enqueued operations.
    // Note: on a lost device the listener's lost condition completes the
    // event without waiting on the queue.
    let mut needs_poll = false;
    if !state.borrow().lost {
        if state.borrow().pending_queue_steps.is_empty() {
            let queue = state.borrow().queue.clone();
            register_work_done_callback(event_tx, client_id, device_id, &queue, request);
            needs_poll = true;
        } else {
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::WorkDone { request });
        }
    }
    // Step 2: Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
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
    if needs_poll {
        send_poll_request(&state, event_tx);
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
/// Device timeline steps:
fn handle_push_error_scope(client: &mut ContentTimeline, device_id: ObjectId, filter: ErrorFilter) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    // Step 1: Let scope be a new GPU error scope.
    // Step 2: Set scope.[[filter]] to filter.
    // Step 3: Push scope onto this.[[errorScopeStack]].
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
/// Device timeline steps:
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
    // Step 1: If this is lost:
    // Step 1.1.1: Resolve promise with null.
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
    // Step 2: If any of the following requirements are unmet: this.[[errorScopeStack]].size must be > 0. Then issue the following steps on contentTimeline and return:
    // Step 2.1: Reject promise with an OperationError.
    // Step 3: Let scope be the result of popping an item off of this.[[errorScopeStack]].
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
    // Step 4: Let error be any one of the items in scope.[[errors]], or null if there are none.
    // Step 5: At an unspecified point now or in the future, issue the subsequent steps on contentTimeline.
    // Step 1: Resolve promise with error.
    // Note: the first recorded error is selected.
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
/// Device timeline steps:
fn handle_destroy_device(client: &mut ContentTimeline, device_id: ObjectId) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    let device = state.borrow().device.clone();
    // Step 1: Lose the device(this.[[device]], "destroyed").
    // Note: content unmaps the device's buffers (content-timeline step 1)
    // before sending this call.
    client.lose_device(device_id, DeviceLostReason::Destroyed, String::new());
    device.destroy();
}

impl ContentTimeline {
    /// <https://www.w3.org/TR/webgpu/#lose-the-device>
    /// Device timeline steps:
    fn lose_device(&mut self, device_id: ObjectId, reason: DeviceLostReason, message: String) {
        let Some(state) = device_state(self, device_id) else {
            return;
        };
        // Step 1: Invalidate device.
        let listeners = {
            let mut state = state.borrow_mut();
            if state.lost {
                return;
            }
            state.lost = true;
            state.pending_queue_steps.clear();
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
        // Step 2: Issue the following steps on the content timeline of device.[[content device]]:
        // Step 2.1: Resolve device.lost with a new GPUDeviceLostInfo with reason set to reason and message set to an implementation-defined value.
        self.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::DeviceLost {
                device: device_id,
                reason,
                message,
            },
        );
        // Step 3: Complete any outstanding steps that are waiting until device becomes lost.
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
    client.record_operation_error(device_id);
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
