//! WebGPU backend: the WebGPU thread, its per-client object tables, error
//! scopes, buffer mapping and command replay on top of `wgpu`.

mod trace;

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::Arc;
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, unbounded};
use ipc::{IpcSender, IpcSharedRegion, SharedBytes};
use ipc_messages::content::CanvasId;
use ipc_messages::webgpu::{
    AdapterOptions, AdapterReply, BindGroupDescriptor, BindGroupLayoutDescriptor,
    BindGroupResourceDescriptor, Call, CanvasAlphaMode, CanvasPresentationData, ClientId,
    CompilationMessageData, CompilationMessageKind, ComputeOp, ComputePipelineDescriptor,
    ComputePipelineResult, DeviceRequestError, EncoderOp, ErrorFilter, ErrorScopeResult,
    GpuErrorData, GpuErrorKind, MapResult, ObjectId, PipelineLayoutDescriptor, RenderOp,
    RenderPassDescriptorData, RenderPipelineDescriptor, RenderPipelineResult, RequestId,
    ShaderModuleDescriptor, WebGpuCommand, WebGpuReply, WebGpuReplyBody,
};
use log::{error, info};
use verification::TraceSender;
use wgpu::{
    Backends, BindingType, ExternalTexture, ExternalTextureDescriptor, ExternalTextureFormat,
    ExternalTextureTransferFunction, Features, Instance, InstanceDescriptor, InstanceFlags,
    MapMode, PipelineCompilationOptions, PollType, RequestAdapterOptions, TextureAspect,
    TextureDimension, TextureFormat, TextureUsages, TextureViewDimension,
};
use wgpu_types::{
    BufferDescriptor, Color, DeviceDescriptor as WgpuDeviceDescriptor, DeviceLostReason, Limits,
    LoadOp, QuerySetDescriptor, SamplerDescriptor, StoreOp, TexelCopyTextureInfo,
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
    Command(WebGpuIncoming),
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
        if let Err(send_error) = self.sender.send(WebGpuInput::Command(WebGpuIncoming {
            command,
            shmem_regions,
        })) {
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

struct ClientState {
    /// The WebGPU client this entry belongs to.
    client: ClientId,
    /// The channel replies are sent on.
    reply: IpcSender<WebGpuReply>,
    /// The per-client backend object table.
    objects: HashMap<ObjectId, Resource>,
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

impl ClientState {
    fn reply(&self, body: WebGpuReplyBody) {
        self.reply_sender().send(body);
    }

    fn reply_sender(&self) -> ClientReply {
        ClientReply {
            client: self.client,
            reply: self.reply.clone(),
        }
    }
}

/// A cloned reply channel for a client, carried by timeline-event steps.
struct ClientReply {
    /// The WebGPU client this reply belongs to.
    client: ClientId,
    /// The client's reply sender.
    reply: IpcSender<WebGpuReply>,
}

impl ClientReply {
    fn send(&self, body: WebGpuReplyBody) {
        if let Err(send_error) = self.reply.send(WebGpuReply {
            client: self.client,
            body,
        }) {
            error!("[webgpu] failed to send reply: {send_error}");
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
    Adapter(AdapterResource),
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
    BindGroup(wgpu::BindGroup, Vec<ExternalTexture>, Vec<ResourceUse>),
    ComputePipeline(wgpu::ComputePipeline),
    RenderPipeline(wgpu::RenderPipeline),
    QuerySet(QuerySetResource),
    RenderBundle(Vec<RenderOp>),
    CommandBuffer {
        /// The backend device object id.
        device: ObjectId,
        /// The backend buffer.
        buffer: Option<wgpu::CommandBuffer>,
        /// The resources the command buffer uses, checked at submit.
        resources: CommandBufferResources,
    },
}

struct QuerySetResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend query set.
    query_set: wgpu::QuerySet,
    /// Whether the resource was destroyed.
    destroyed: bool,
}

struct ShaderModuleResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend shader module.
    module: wgpu::ShaderModule,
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
    /// The binding indices that are external textures.
    external_texture_bindings: Vec<u32>,
}

struct PipelineLayoutResource {
    /// The backend device object id.
    device: ObjectId,
    /// The backend pipeline layout.
    layout: wgpu::PipelineLayout,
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
    /// The adapter features.
    features: Features,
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
    /// The device limits.
    limits: Limits,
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
        flags: InstanceFlags::default() | InstanceFlags::STRICT_WEBGPU_COMPLIANCE,
        ..InstanceDescriptor::new_without_display_handle()
    });
    let (event_tx, event_rx) = unbounded::<BackendEvent>();
    let future_pool = FuturePool::new(2);
    let mut clients: HashMap<ClientId, ClientState> = HashMap::new();
    let mut trace_sender: Option<TraceSender> = None;

    loop {
        crossbeam_channel::select! {
            recv(command_rx) -> incoming => {
                let Ok(input) = incoming else { break };
                let incoming = match input {
                    WebGpuInput::Command(incoming) => incoming,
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
                            lose_device(&client, device_id, DeviceLostReason::Unknown, message.clone());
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
    for client in clients.values() {
        dispatch_all_errors(client);
    }
    clients.clear();
}

fn command_client_id(command: &WebGpuCommand) -> Option<ClientId> {
    Some(match command {
        WebGpuCommand::RegisterClient { client, .. } => *client,
        WebGpuCommand::ReleaseClient { client } => *client,
        WebGpuCommand::ReleaseObjects { client, .. } => *client,
        WebGpuCommand::Call { client, .. } => *client,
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
    clients: &mut HashMap<ClientId, ClientState>,
    trace_sender: &Option<TraceSender>,
    incoming: WebGpuIncoming,
) {
    match incoming.command {
        WebGpuCommand::RegisterClient { client, reply } => {
            info!("[webgpu] register client {client:?}");
            clients.insert(
                client,
                ClientState {
                    client,
                    reply,
                    objects: HashMap::new(),
                    trace_sender: trace_sender.clone(),
                    error_generated: Cell::new(false),
                    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
                    canvas_surfaces: HashMap::new(),
                    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
                    next_presentation_texture_id: 1,
                },
            );
        }
        WebGpuCommand::ReleaseCanvas { canvas_id } => {
            #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
            for client in clients.values_mut() {
                client.canvas_surfaces.remove(&canvas_id);
            }
            #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
            let _ = canvas_id;
        }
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
                    lose_device(
                        &released,
                        device_id,
                        DeviceLostReason::Unknown,
                        String::new(),
                    );
                }
                released.objects.clear();
            }
        }
        WebGpuCommand::ReleaseObjects { client, objects } => {
            if let Some(client_state) = clients.get_mut(&client) {
                for object in objects {
                    if let Some(Resource::BindGroup(group, external_textures, _)) =
                        client_state.objects.remove(&object)
                    {
                        drop(group);
                        drop(external_textures);
                    }
                }
            }
        }
        WebGpuCommand::Call { client, call } => {
            let Some(client_state) = clients.get_mut(&client) else {
                error!("[webgpu] call for unregistered client {client:?}");
                return;
            };
            let finish_resources = match &call {
                Call::Finish { operations, .. } => Some(collect_command_buffer_resources(
                    &client_state.objects,
                    operations,
                )),
                _ => None,
            };
            let mapped_at_creation_buffer = match &call {
                Call::CreateBuffer {
                    buffer, descriptor, ..
                } if descriptor.mapped_at_creation => Some(*buffer),
                _ => None,
            };
            let map_async_request = match &call {
                Call::MapAsync {
                    buffer, request, ..
                } => Some((*buffer, *request)),
                _ => None,
            };
            let mut traced = client_state.trace_sender.as_ref().and_then(|_| {
                trace::traced_operation(&call, |queue| match client_state.objects.get(&queue) {
                    Some(Resource::Queue { device }) => Some(*device),
                    _ => None,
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
            client_state.error_generated.set(false);
            handle_call(
                instance,
                event_tx,
                future_pool,
                presentation_tx,
                client_state,
                call,
                &incoming.shmem_regions,
            );
            dispatch_all_errors(client_state);
            if let Some(sender) = &client_state.trace_sender
                && let Some(operation) = traced
            {
                trace::log_operation(
                    sender,
                    client_state.client,
                    operation,
                    client_state.error_generated.get(),
                );
            }
            if let Some(buffer) = mapped_at_creation_buffer
                && matches!(client_state.objects.get(&buffer), Some(Resource::Buffer(_)))
            {
                trace_event(
                    client_state,
                    "State",
                    vec![
                        trace::trace_id(client_state.client, buffer),
                        String::from("unavailable"),
                    ],
                );
            }
            if let Some((buffer, request)) = map_async_request
                && matches!(
                    client_state.objects.get(&buffer),
                    Some(Resource::Buffer(resource))
                        if resource.current_map == Some(request)
                )
            {
                trace_event(
                    client_state,
                    "State",
                    vec![
                        trace::trace_id(client_state.client, buffer),
                        String::from("unavailable"),
                    ],
                );
            }
        }
    }
}

fn handle_backend_event(
    event_tx: &Sender<BackendEvent>,
    clients: &mut HashMap<ClientId, ClientState>,
    poll_request_tx: &Sender<WebGpuPollRequest>,
    event: BackendEvent,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
) {
    match event {
        BackendEvent::Map {
            client,
            buffer,
            request,
            success,
        } => {
            if let Some(client_state) = clients.get_mut(&client) {
                handle_map_callback(client_state, buffer, request, success);
            }
        }
        BackendEvent::DeviceLost {
            client,
            device,
            reason,
            message,
        } => {
            if let Some(client_state) = clients.get_mut(&client) {
                lose_device(client_state, device, reason, message);
            }
        }
        BackendEvent::Errors { client } => {
            if let Some(client_state) = clients.get(&client) {
                dispatch_all_errors(client_state);
            }
        }
        BackendEvent::AdapterReady {
            client,
            request,
            adapter_id,
            force_fallback_adapter,
            result,
        } => {
            if let Some(client_state) = clients.get_mut(&client) {
                let Some(adapter) = result else {
                    trace_event(
                        client_state,
                        "AdapterReady",
                        vec![
                            trace::request_id(client_state.client, request),
                            String::from("null"),
                        ],
                    );
                    client_state.reply(WebGpuReplyBody::Adapter {
                        request,
                        adapter: None,
                    });
                    return;
                };
                let features = adapter.features() & Features::all_webgpu_mask();
                let limits = adapter.limits();
                let info = adapter.get_info();
                let is_fallback_adapter =
                    info.device_type == wgpu::DeviceType::Cpu || force_fallback_adapter;
                let reply = AdapterReply {
                    features,
                    limits,
                    info,
                    is_fallback_adapter,
                };
                client_state.objects.insert(
                    adapter_id,
                    Resource::Adapter(AdapterResource {
                        adapter,
                        consumed: false,
                        features,
                    }),
                );
                trace_event(
                    client_state,
                    "AdapterReady",
                    vec![
                        trace::request_id(client_state.client, request),
                        String::from("adapter"),
                    ],
                );
                client_state.reply(WebGpuReplyBody::Adapter {
                    request,
                    adapter: Some(Box::new(reply)),
                });
            }
        }
        BackendEvent::DeviceReady {
            client,
            request,
            adapter_id,
            device_id,
            queue_id,
            limits,
            result,
        } => {
            if let Some(client_state) = clients.get_mut(&client) {
                let limits = *limits;
                let outcome = if result.is_ok() {
                    "created"
                } else {
                    "operation-error"
                };
                trace_event(
                    client_state,
                    "DeviceReady",
                    vec![
                        trace::request_id(client_state.client, request),
                        trace::trace_id(client_state.client, device_id),
                        String::from(outcome),
                    ],
                );
                match result {
                    Ok(device_and_queue) => {
                        let (device, queue) = *device_and_queue;
                        if let Some(Resource::Adapter(adapter_resource)) =
                            client_state.objects.get_mut(&adapter_id)
                        {
                            adapter_resource.consumed = true;
                        }
                        let state = create_device_state(
                            event_tx,
                            poll_request_tx.clone(),
                            client,
                            device_id,
                            device,
                            queue,
                            limits.clone(),
                        );
                        client_state
                            .objects
                            .insert(device_id, Resource::Device(Rc::new(RefCell::new(state))));
                        client_state
                            .objects
                            .insert(queue_id, Resource::Queue { device: device_id });
                        client_state.reply(WebGpuReplyBody::Device {
                            request,
                            device: device_id,
                            queue: queue_id,
                            result: Ok(Box::new(limits)),
                        });
                    }
                    Err(message) => {
                        client_state.reply(WebGpuReplyBody::Device {
                            request,
                            device: device_id,
                            queue: queue_id,
                            result: Err(DeviceRequestError::OperationError(message)),
                        });
                    }
                }
            }
        }
        BackendEvent::TimelineEvent {
            client,
            device,
            event,
            data,
        } => {
            if let Some(client_state) = clients.get(&client)
                && let Some(state) = device_state(client_state, device)
            {
                let listener_pending = state
                    .borrow()
                    .timeline_listeners
                    .iter()
                    .any(|(listener_event, _)| *listener_event == event);
                if listener_pending {
                    let event_name = match &data {
                        TimelineEventData::WorkDone => "WorkDoneComplete",
                        TimelineEventData::CompilationInfo(_) => "CompilationInfoComplete",
                    };
                    trace_event(
                        client_state,
                        event_name,
                        vec![
                            trace::request_id(client_state.client, event),
                            trace::trace_id(client_state.client, device),
                        ],
                    );
                }
                complete_timeline_event(&state, event, data);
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
    client: &mut ClientState,
    call: Call,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    match call {
        Call::RequestAdapter {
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
        Call::RequestDevice {
            request,
            adapter,
            device,
            queue,
            descriptor,
        } => handle_request_device(
            event_tx,
            future_pool,
            client,
            request,
            adapter,
            device,
            queue,
            &descriptor,
        ),
        Call::CreateBuffer {
            device,
            buffer,
            descriptor,
            invalid_usage,
        } => handle_create_buffer(client, device, buffer, descriptor, invalid_usage),
        Call::DestroyBuffer { buffer } => handle_destroy_buffer(client, buffer),
        Call::MapAsync {
            device,
            buffer,
            request,
            mode_flags,
            offset,
            size,
        } => handle_map_async(
            event_tx, client, device, buffer, request, mode_flags, offset, size,
        ),
        Call::Unmap {
            buffer,
            data_shmem_key,
            data_len,
        } => handle_unmap(client, buffer, data_shmem_key, data_len, shmem_regions),
        Call::WriteBuffer {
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
        Call::CreateShaderModule {
            device,
            module,
            descriptor,
        } => handle_create_shader_module(client, device, module, descriptor),
        Call::GetCompilationInfo { module, request } => {
            handle_get_compilation_info(event_tx, future_pool, client, module, request)
        }
        Call::CreateComputePipeline {
            device,
            pipeline,
            descriptor,
        } => handle_create_compute_pipeline(client, device, pipeline, descriptor),
        Call::CreateComputePipelineAsync {
            device,
            pipeline,
            request,
            descriptor,
        } => handle_create_compute_pipeline_async(client, device, pipeline, request, descriptor),
        Call::GetBindGroupLayout {
            device,
            pipeline,
            layout,
            index,
        } => handle_get_bind_group_layout(client, device, pipeline, layout, index),
        Call::CreateBindGroup {
            device,
            group,
            descriptor,
        } => handle_create_bind_group(client, device, group, descriptor),
        Call::Finish {
            device,
            command_buffer,
            operations,
        } => handle_finish(client, device, command_buffer, operations),
        Call::Submit {
            queue,
            command_buffers,
        } => handle_submit(client, queue, command_buffers),
        Call::OnSubmittedWorkDone { queue, request } => {
            handle_on_submitted_work_done(event_tx, client, queue, request)
        }
        Call::PushErrorScope { device, filter } => handle_push_error_scope(client, device, filter),
        Call::PopErrorScope { device, request } => handle_pop_error_scope(client, device, request),
        Call::DestroyDevice { device } => handle_destroy_device(client, device),
        Call::ReportValidationError { device, message } => {
            if let Some(state) = device_state(client, device) {
                dispatch_one_error(
                    client,
                    device,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message,
                    },
                );
            }
        }
        Call::Flush => flush_all_devices(client),
        Call::FlushQueue { queue } => {
            if let Some(state) = queue_device(client, queue) {
                flush_device(&state);
            }
        }
        Call::CreateTexture {
            device,
            texture,
            descriptor,
            invalid_usage,
        } => handle_create_texture(client, device, texture, descriptor, invalid_usage, None),
        Call::DestroyTexture { texture } => handle_destroy_texture(client, texture),
        Call::CreateTextureView {
            device,
            texture,
            view,
            descriptor,
        } => handle_create_texture_view(client, device, texture, view, descriptor),
        Call::CreateSampler {
            device,
            sampler,
            descriptor,
        } => handle_create_sampler(client, device, sampler, descriptor),
        Call::CreateBindGroupLayout {
            device,
            layout,
            descriptor,
        } => handle_create_bind_group_layout(client, device, layout, descriptor),
        Call::CreatePipelineLayout {
            device,
            layout,
            descriptor,
        } => handle_create_pipeline_layout(client, device, layout, descriptor),
        Call::CreateRenderPipeline {
            device,
            pipeline,
            descriptor,
        } => handle_create_render_pipeline(client, device, pipeline, descriptor),
        Call::CreateRenderPipelineAsync {
            device,
            pipeline,
            request,
            descriptor,
        } => handle_create_render_pipeline_async(client, device, pipeline, request, descriptor),
        Call::WriteTexture {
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
        Call::CreateCanvasTexture {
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
            false,
            Some((canvas_id, alpha_mode)),
        ),
        Call::Present { presentations } => {
            handle_present(event_tx, presentation_tx, client, presentations)
        }
        Call::CreateQuerySet {
            device,
            query_set,
            descriptor,
        } => handle_create_query_set(client, device, query_set, descriptor),
        Call::DestroyQuerySet { query_set } => {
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
                    "State",
                    vec![
                        trace::trace_id(client.client, query_set),
                        String::from("destroyed"),
                    ],
                );
            }
        }
        Call::CreateRenderBundle {
            device,
            bundle,
            operations,
        } => {
            if device_state(client, device).is_some() {
                client
                    .objects
                    .insert(bundle, Resource::RenderBundle(operations));
            } else {
                client.objects.insert(bundle, Resource::Invalid);
            }
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
fn handle_request_adapter(
    instance: &Instance,
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ClientState,
    request: RequestId,
    adapter_id: ObjectId,
    options: AdapterOptions,
) {
    // Step 1.1 (Device timeline): options.featureLevel must be a feature level string.
    // Step 1.2 (Device timeline): Let adapter be null, issue the resolution steps on contentTimeline, and return.
    // Note: the resolution steps run in content when it receives this empty
    // Adapter reply.
    if options.feature_level.is_none() {
        client.reply(WebGpuReplyBody::Adapter {
            request,
            adapter: None,
        });
        return;
    }
    // Note: step 2 (optionally downgrading options.featureLevel to "core") is
    // not implemented; the converted feature level is not applied to adapter
    // selection.
    let adapter_options = RequestAdapterOptions {
        power_preference: options.power_preference.unwrap_or_default(),
        force_fallback_adapter: options.force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: true,
    };
    let client_id = client.client;
    let force_fallback_adapter = options.force_fallback_adapter;
    let instance = instance.clone();
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        // Step 3 (Device timeline): Set adapter to either: A new adapter object chosen according to the rules in § 4.2.2 Adapter Selection and the criteria in options, adhering to § 4.2.1 Adapter Capability Guarantees, with the capabilities determined in an implementation-defined way by the user agent. null, if the user agent is unable to return an adapter, or makes an implementation-defined choice not to return an adapter.
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options)).ok();
        // Step 4 (Device timeline): Issue the resolution steps on contentTimeline.
        // Note: steps 3.1-3.4 (adapter properties) and the content-timeline
        // resolution run in content from this BackendEvent::AdapterReady reply;
        // handle_backend_event computes features, limits, info and
        // is_fallback_adapter.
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
    client: &mut ClientState,
    request: RequestId,
    adapter_id: ObjectId,
    device_id: ObjectId,
    queue_id: ObjectId,
    descriptor: &WgpuDeviceDescriptor<String>,
) {
    let Some(Resource::Adapter(adapter_resource)) = client.objects.get(&adapter_id) else {
        client.reply(WebGpuReplyBody::Device {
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
    let consumed = adapter_resource.consumed;

    // Step 1 (Device timeline): If any of the following requirements are unmet: The set of values in descriptor.requiredFeatures must be a subset of those in adapter.[[features]]. Then issue the following steps on contentTimeline and return:
    // Step 1.1 (Content timeline): Reject promise with a TypeError.
    if !adapter_features.contains(descriptor.required_features) {
        client.reply(WebGpuReplyBody::Device {
            request,
            device: device_id,
            queue: queue_id,
            result: Err(DeviceRequestError::TypeError(String::from(
                "adapter does not support a required feature",
            ))),
        });
        return;
    }
    // Step 2.1 (Device timeline): adapter.[[state]] must not be "consumed".
    // Step 2.3 (Device timeline): Reject promise with an OperationError.
    // Note: step 2.2 (requiredLimits validation) runs in content before the
    // request reaches the backend.
    if consumed {
        client.reply(WebGpuReplyBody::Device {
            request,
            device: device_id,
            queue: queue_id,
            result: Err(DeviceRequestError::OperationError(String::from(
                "adapter is already consumed",
            ))),
        });
        return;
    }

    let external_texture_feature = if adapter.features().contains(Features::EXTERNAL_TEXTURE) {
        Features::EXTERNAL_TEXTURE
    } else {
        Features::empty()
    };
    let device_limits = descriptor.required_limits.clone();
    let label = descriptor.label.clone();
    let required_features = descriptor.required_features | external_texture_feature;
    let client_id = client.client;
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        // Step 3.4 (Device timeline): Let device be the result of creating a new device from adapter with descriptor.
        let device_descriptor = wgpu::DeviceDescriptor {
            label: Some(label.as_str()),
            required_features,
            required_limits: device_limits.clone(),
            ..Default::default()
        };
        let result = pollster::block_on(adapter.request_device(&device_descriptor))
            .map(Box::new)
            .map_err(|device_error| format!("requestDevice failed: {device_error}"));
        // Step 3.5 (Device timeline): Set adapter.[[adapter]].[[state]] to "consumed".
        // Note: the state update and the content-timeline device creation steps
        // run in handle_backend_event::DeviceReady from this reply.
        if let Err(send_error) = event_tx.send(BackendEvent::DeviceReady {
            client: client_id,
            request,
            adapter_id,
            device_id,
            queue_id,
            limits: Box::new(device_limits),
            result,
        }) {
            error!("[webgpu] failed to deliver device result: {send_error}");
        }
    });
}

fn create_device_state(
    event_tx: &Sender<BackendEvent>,
    poll_request_tx: Sender<WebGpuPollRequest>,
    client: ClientId,
    device_id: ObjectId,
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: Limits,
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

    DeviceState {
        device,
        queue,
        limits,
        held: Vec::new(),
        timeline_listeners: Vec::new(),
        error_scopes: Vec::new(),
        uncaptured_errors_rx,
        lost: false,
        poll_request_tx: Some(poll_request_tx),
        blit: None,
    }
}

fn device_state(client: &ClientState, device_id: ObjectId) -> Option<Rc<RefCell<DeviceState>>> {
    match client.objects.get(&device_id) {
        Some(Resource::Device(state)) => Some(Rc::clone(state)),
        _ => None,
    }
}

fn trace_event(client: &ClientState, event: &str, args: Vec<String>) {
    if let Some(sender) = &client.trace_sender {
        trace::log_event(sender, event, args);
    }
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
            && let Some(Resource::BindGroup(_, _, used_resources)) = objects.get(&group_id)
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
                    if let Some(Resource::RenderBundle(ops)) = objects.get(&bundle_id) {
                        for op in ops.iter().rev() {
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

fn queue_device(client: &ClientState, queue_id: ObjectId) -> Option<Rc<RefCell<DeviceState>>> {
    match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => device_state(client, *device),
        _ => None,
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
fn handle_create_buffer(
    client: &mut ClientState,
    device_id: ObjectId,
    buffer_id: ObjectId,
    descriptor: BufferDescriptor<String>,
    invalid_usage: bool,
) {
    // Step 1 (Device timeline): If any of the following requirements are unmet, generate a validation error, invalidate b and return.
    // Note: content checks the usage requirements and passes the result as
    // invalid_usage; the maxBufferSize limit is not checked in this handler.
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(buffer_id, Resource::Invalid);
        return;
    };
    if invalid_usage {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("buffer usage is invalid"),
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
fn handle_destroy_buffer(client: &mut ClientState, buffer_id: ObjectId) {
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
            "State",
            vec![
                trace::trace_id(client.client, buffer_id),
                String::from("destroyed"),
            ],
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
#[allow(clippy::too_many_arguments)]
fn handle_map_async(
    event_tx: &Sender<BackendEvent>,
    client: &mut ClientState,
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
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
        return;
    };
    if state.borrow().lost {
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: true },
        });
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
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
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
            client.reply(WebGpuReplyBody::Map {
                request,
                result: MapResult::Failed { aborted: false },
            });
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
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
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
    let callback_buffer = buffer_id;
    buffer_handle
        .slice(offset..offset + size)
        .map_async(map_mode, move |result| {
            if let Err(send_error) = callback_tx.send(BackendEvent::Map {
                client: callback_client,
                buffer: callback_buffer,
                request,
                success: result.is_ok(),
            }) {
                error!("[webgpu] failed to report map result: {send_error}");
            }
        });
    send_poll_request(&state, event_tx);
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
fn handle_map_callback(
    client: &mut ClientState,
    buffer_id: ObjectId,
    request: RequestId,
    success: bool,
) {
    // Note: this is the device-timeline completion continuation of step 5 of
    // GPUBuffer.mapAsync: the map success and map failure content-timeline
    // steps run in content when it receives the Map reply.
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: true },
        });
        return;
    };
    let device_id = buffer_resource.device;
    let Some(state) = device_state(client, device_id) else {
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: true },
        });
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
    // Note: the device-lost check already returned; a map cancelled by unmap()
    // or a destroyed buffer reports an aborted failure to content instead of
    // running the success steps.
    if current != Some(request) || destroyed {
        trace_event(
            client,
            "MapComplete",
            vec![
                trace::request_id(client.client, request),
                trace::trace_id(client.client, device_id),
                trace::trace_id(client.client, buffer_id),
                String::from("aborted"),
            ],
        );
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: true },
        });
        return;
    }
    if !success {
        if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
            buffer_resource.current_map = None;
            buffer_resource.mapped = false;
        }
        if !destroyed {
            trace_event(
                client,
                "State",
                vec![
                    trace::trace_id(client.client, buffer_id),
                    String::from("available"),
                ],
            );
        }
        trace_event(
            client,
            "MapComplete",
            vec![
                trace::request_id(client.client, request),
                trace::trace_id(client.client, device_id),
                trace::trace_id(client.client, buffer_id),
                String::from("failed"),
            ],
        );
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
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
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: format!("failed to read mapped range: {map_error}"),
                    },
                );
                if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id)
                {
                    buffer_resource.current_map = None;
                    buffer_resource.mapped = false;
                }
                if !destroyed {
                    trace_event(
                        client,
                        "State",
                        vec![
                            trace::trace_id(client.client, buffer_id),
                            String::from("available"),
                        ],
                    );
                }
                trace_event(
                    client,
                    "MapComplete",
                    vec![
                        trace::request_id(client.client, request),
                        trace::trace_id(client.client, device_id),
                        trace::trace_id(client.client, buffer_id),
                        String::from("failed"),
                    ],
                );
                client.reply(WebGpuReplyBody::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                });
                return;
            }
        }
    } else {
        None
    };
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
        buffer_resource.mapped = true;
    }
    trace_event(
        client,
        "MapComplete",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            trace::trace_id(client.client, buffer_id),
            String::from("mapped"),
        ],
    );
    client.reply(WebGpuReplyBody::Map {
        request,
        result: MapResult::Mapped { bytes },
    });
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
fn handle_unmap(
    client: &mut ClientState,
    buffer_id: ObjectId,
    data_shmem_key: Option<usize>,
    data_len: usize,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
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
    if !destroyed && had_mapping {
        trace_event(
            client,
            "State",
            vec![
                trace::trace_id(client.client, buffer_id),
                String::from("available"),
            ],
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
fn handle_write_buffer(
    client: &mut ClientState,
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
    client: &mut ClientState,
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
    // Note: wgpu compiles the WGSL source and surfaces creation errors as
    // device errors / getCompilationInfo messages; this handler does not
    // invalidate the module on a shader-creation error here.
    let device = state.borrow().device.clone();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(descriptor.label.as_str()),
        source: wgpu::ShaderSource::Wgsl(descriptor.code.into()),
    });
    client.objects.insert(
        module_id,
        Resource::ShaderModule(ShaderModuleResource {
            device: device_id,
            module,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
fn handle_get_compilation_info(
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ClientState,
    module_id: ObjectId,
    request: RequestId,
) {
    let Some(Resource::ShaderModule(module_resource)) = client.objects.get(&module_id) else {
        client.reply(WebGpuReplyBody::CompilationInfo {
            request,
            messages: Vec::new(),
        });
        return;
    };
    let device_id = module_resource.device;
    let module = module_resource.module.clone();
    let Some(state) = device_state(client, device_id) else {
        client.reply(WebGpuReplyBody::CompilationInfo {
            request,
            messages: Vec::new(),
        });
        return;
    };
    let client_id = client.client;
    let reply = client.reply_sender();
    // Step 1 (Device timeline): Let event occur upon the (successful or unsuccessful) completion of shader module creation for this.
    // Note: the future worker waits for compilation and sends the completion
    // through BackendEvent::TimelineEvent.
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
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
            reply.send(WebGpuReplyBody::CompilationInfo { request, messages });
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipeline>
fn handle_create_compute_pipeline(
    client: &mut ClientState,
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
    // Note: the module and layout validity checks below cover part of step 2;
    // the workgroup storage limit of step 2.4 is not checked when overridden
    // constants raise it (see graphics/README.md), and wgpu validates the
    // pipeline descriptor and reports errors through the device error handler.
    let device = state.borrow().device.clone();
    let Some(Resource::ShaderModule(module_resource)) = client.objects.get(&descriptor.module)
    else {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("pipeline shader module is invalid"),
            },
        );
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    if module_resource.device != device_id {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("pipeline shader module belongs to another device"),
            },
        );
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    }
    let module = &module_resource.module;
    let layout = match descriptor.layout {
        Some(layout_id) => match client.objects.get(&layout_id) {
            Some(Resource::PipelineLayout(layout)) if layout.device == device_id => {
                Some(layout.layout.clone())
            }
            _ => {
                dispatch_one_error(
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("pipeline layout is invalid"),
                    },
                );
                client.objects.insert(pipeline_id, Resource::Invalid);
                return;
            }
        },
        None => None,
    };
    let module = module.clone();
    let constants: Vec<(&str, f64)> = descriptor
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: layout.as_ref(),
        module: &module,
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
    client
        .objects
        .insert(pipeline_id, Resource::ComputePipeline(pipeline));
}

/// Creates the wgpu compute pipeline for device-timeline step 1 of
/// GPUDevice.createComputePipelineAsync, capturing validation errors instead of
/// dispatching them to the device.
fn create_compute_pipeline_capturing_error(
    client: &ClientState,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &ComputePipelineDescriptor,
) -> Result<wgpu::ComputePipeline, ComputePipelineResult> {
    if state.borrow().lost {
        return Err(ComputePipelineResult::Lost);
    }
    let device = state.borrow().device.clone();
    let module = match client.objects.get(&descriptor.module) {
        Some(Resource::ShaderModule(module_resource)) => {
            if module_resource.device != device_id {
                return Err(ComputePipelineResult::ValidationError(GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline shader module belongs to another device"),
                }));
            }
            module_resource.module.clone()
        }
        _ => {
            return Err(ComputePipelineResult::ValidationError(GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("pipeline shader module is invalid"),
            }));
        }
    };
    let layout = match descriptor.layout {
        Some(layout_id) => match client.objects.get(&layout_id) {
            Some(Resource::PipelineLayout(layout)) if layout.device == device_id => {
                Some(layout.layout.clone())
            }
            _ => {
                return Err(ComputePipelineResult::ValidationError(GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline layout is invalid"),
                }));
            }
        },
        None => None,
    };
    let constants: Vec<(&str, f64)> = descriptor
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: layout.as_ref(),
        module: &module,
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
    Ok(pipeline)
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
fn handle_create_compute_pipeline_async(
    client: &mut ClientState,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    request: RequestId,
    descriptor: ComputePipelineDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.reply(WebGpuReplyBody::ComputePipeline {
            request,
            result: ComputePipelineResult::Lost,
        });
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
    client.reply(WebGpuReplyBody::ComputePipeline { request, result });
}

/// <https://www.w3.org/TR/webgpu/#dom-gpupipelinebase-getbindgrouplayout>
fn handle_get_bind_group_layout(
    client: &mut ClientState,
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
        Some(Resource::ComputePipeline(pipeline)) => Some(pipeline.get_bind_group_layout(index)),
        Some(Resource::RenderPipeline(pipeline)) => Some(pipeline.get_bind_group_layout(index)),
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
            external_texture_bindings: Vec::new(),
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
    client: &mut ClientState,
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
    let (layout, external_texture_bindings) = match client.objects.get(&descriptor.layout) {
        Some(Resource::BindGroupLayout(layout)) if layout.device == device_id => (
            layout.layout.clone(),
            layout.external_texture_bindings.clone(),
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
        Resource::BindGroup(group, external_textures, used_resources),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createtexture>
fn handle_create_texture(
    client: &mut ClientState,
    device_id: ObjectId,
    texture_id: ObjectId,
    descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    invalid_usage: bool,
    canvas: Option<(CanvasId, CanvasAlphaMode)>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(texture_id, Resource::Invalid);
        return;
    };
    if invalid_usage {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("texture usage is invalid"),
            },
        );
        client.objects.insert(texture_id, Resource::Invalid);
        return;
    }
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate t and return.
    // Step 2 (Device timeline): Set t.[[viewFormats]] to descriptor.viewFormats.
    // Step 3 (Device timeline): Create a device allocation for t where each block has an equivalent texel representation to a block with a bit representation of zero. If the allocation fails without side-effects, generate an out-of-memory error, invalidate t, and return.
    // Note: content checks the usage rules and passes invalid_usage; the
    // remaining GPUTextureDescriptor validation is delegated to wgpu, whose
    // validation and out-of-memory errors surface through the device error
    // handler.
    let device = state.borrow().device.clone();
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(descriptor.label.as_str()),
        size: descriptor.size,
        mip_level_count: descriptor.mip_level_count,
        sample_count: descriptor.sample_count,
        dimension: descriptor.dimension,
        format: descriptor.format,
        usage: descriptor.usage,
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
fn handle_destroy_texture(client: &mut ClientState, texture_id: ObjectId) {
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
            "State",
            vec![
                trace::trace_id(client.client, texture_id),
                String::from("destroyed"),
            ],
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gputexture-createview>
fn handle_create_texture_view(
    client: &mut ClientState,
    device_id: ObjectId,
    texture_id: ObjectId,
    view_id: ObjectId,
    descriptor: TextureViewDescriptor<String>,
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
        // and checks the usage subset; the remaining step 2 checks (aspect,
        // format/viewFormats, dimension/array-layer rules) are left to wgpu's
        // texture-view validation.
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

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createsampler>
fn handle_create_sampler(
    client: &mut ClientState,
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
    client: &mut ClientState,
    device_id: ObjectId,
    layout_id: ObjectId,
    descriptor: BindGroupLayoutDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following conditions are unsatisfied generate a validation error, invalidate layout and return.
    // Note: content computes the "exactly one of buffer, sampler, texture,
    // storageTexture, and externalTexture is provided" check and passes it as
    // validation_error; the remaining step 1 checks are validated by
    // wgpu::Device::create_bind_group_layout and surface through the device
    // error handler.
    if let Some(message) = descriptor.validation_error {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(layout_id, Resource::Invalid);
        return;
    }
    let external_texture_bindings = descriptor
        .entries
        .iter()
        .filter(|entry| matches!(entry.ty, BindingType::ExternalTexture))
        .map(|entry| entry.binding)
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
        entries: &descriptor.entries,
    });
    client.objects.insert(
        layout_id,
        Resource::BindGroupLayout(BindGroupLayoutResource {
            device: device_id,
            layout,
            external_texture_bindings,
        }),
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createpipelinelayout>
fn handle_create_pipeline_layout(
    client: &mut ClientState,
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
    let max_bind_groups = state.borrow().limits.max_bind_groups as usize;
    let max_immediate_size = state.borrow().limits.max_immediate_size;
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
        immediate_size: 0,
    });
    client.objects.insert(
        layout_id,
        Resource::PipelineLayout(PipelineLayoutResource {
            device: device_id,
            layout,
        }),
    );
}

/// Builds the wgpu render pipeline for device-timeline steps 1-2 of
/// GPUDevice.createRenderPipeline and device-timeline step 1 of
/// GPUDevice.createRenderPipelineAsync, returning validation errors instead of
/// dispatching them.
fn build_render_pipeline(
    client: &ClientState,
    device_id: ObjectId,
    device: &wgpu::Device,
    descriptor: &RenderPipelineDescriptor,
) -> Result<wgpu::RenderPipeline, GpuErrorData> {
    if descriptor.multisample.alpha_to_coverage_enabled {
        if descriptor.multisample.count <= 1 {
            return Err(GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("alphaToCoverage requires multisample.count greater than 1"),
            });
        }
        let has_first_target = descriptor
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.targets.first())
            .is_some_and(Option::is_some);
        if !has_first_target {
            return Err(GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from(
                    "alphaToCoverage requires a fragment stage with a first color target",
                ),
            });
        }
        if let Some(format) = descriptor
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.targets.first())
            .and_then(|target| target.as_ref())
            .map(|target| target.format)
        {
            let blendable = format
                .guaranteed_format_features(device.features())
                .flags
                .contains(TextureFormatFeatureFlags::BLENDABLE);
            let has_alpha = matches!(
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
            );
            if !blendable || !has_alpha {
                return Err(GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from(
                        "alphaToCoverage requires a blendable first target format with alpha",
                    ),
                });
            }
        }
    }
    let module = match client.objects.get(&descriptor.vertex.module) {
        Some(Resource::ShaderModule(module_resource)) => {
            if module_resource.device != device_id {
                return Err(GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("vertex shader module belongs to another device"),
                });
            }
            module_resource.module.clone()
        }
        _ => {
            return Err(GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex shader module is invalid"),
            });
        }
    };
    let fragment_module = match &descriptor.fragment {
        Some(fragment) => match client.objects.get(&fragment.module) {
            Some(Resource::ShaderModule(module_resource)) => {
                if module_resource.device != device_id {
                    return Err(GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("fragment shader module belongs to another device"),
                    });
                }
                Some(module_resource.module.clone())
            }
            _ => {
                return Err(GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("fragment shader module is invalid"),
                });
            }
        },
        None => None,
    };
    let layout = match descriptor.layout {
        Some(layout_id) => match client.objects.get(&layout_id) {
            Some(Resource::PipelineLayout(layout)) if layout.device == device_id => {
                Some(layout.layout.clone())
            }
            _ => {
                return Err(GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline layout is invalid"),
                });
            }
        },
        None => None,
    };
    let vertex_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = descriptor
        .vertex
        .buffers
        .iter()
        .map(|buffer| {
            Some(wgpu::VertexBufferLayout {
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
    let fragment = descriptor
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
    Ok(
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(descriptor.label.as_str()),
            layout: layout.as_ref(),
            vertex: wgpu::VertexState {
                module: &module,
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
            fragment,
            multiview_mask: None,
            cache: None,
        }),
    )
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipeline>
fn handle_create_render_pipeline(
    client: &mut ClientState,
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
    // Note: the module and layout validity checks below cover part of step 2;
    // step 2.4 (bind groups + vertex buffers ≤ maxBindGroupsPlusVertexBuffers)
    // is not checked here, and wgpu validates the pipeline descriptor and
    // reports errors through the device error handler.
    let device = state.borrow().device.clone();
    let pipeline = match build_render_pipeline(client, device_id, &device, &descriptor) {
        Ok(pipeline) => pipeline,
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
    client
        .objects
        .insert(pipeline_id, Resource::RenderPipeline(pipeline));
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
fn handle_create_render_pipeline_async(
    client: &mut ClientState,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    request: RequestId,
    descriptor: Box<RenderPipelineDescriptor>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.reply(WebGpuReplyBody::RenderPipeline {
            request,
            result: RenderPipelineResult::Lost,
        });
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
        let device = state.borrow().device.clone();
        match build_render_pipeline(client, device_id, &device, &descriptor) {
            Ok(pipeline) => {
                let errors = drain_wgpu_errors(&state);
                match errors.into_iter().next() {
                    Some(first) => Err(RenderPipelineResult::ValidationError(describe_wgpu_error(
                        first,
                    ))),
                    None => Ok(pipeline),
                }
            }
            Err(error) => Err(RenderPipelineResult::ValidationError(error)),
        }
    };
    let (resource, result) = match creation {
        Ok(pipeline) => (
            Resource::RenderPipeline(pipeline),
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
    client.reply(WebGpuReplyBody::RenderPipeline { request, result });
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createqueryset>
fn handle_create_query_set(
    client: &mut ClientState,
    device_id: ObjectId,
    query_set_id: ObjectId,
    descriptor: QuerySetDescriptor<String>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(query_set_id, Resource::Invalid);
        return;
    };
    // Step 1 (Device timeline): If any of the following requirements are unmet, generate a validation error, invalidate q and return.
    // Step 2 (Device timeline): Create a device allocation for q where each entry in the query set is zero. If the allocation fails without side-effects, generate an out-of-memory error, invalidate q, and return.
    // Note: content records whether descriptor.count ≤ 4096; this handler clamps
    // the wgpu query count to at least 1 and leaves allocation errors to wgpu's
    // device error handler.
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
            destroyed: false,
        }),
    );
}

#[allow(clippy::too_many_arguments)]
/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
fn handle_write_texture(
    client: &mut ClientState,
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
    client: &mut ClientState,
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
                        let Some(created) = crate::iosurface::create_iosurface_texture_for_device(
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
                            let _ = callback_tx.send(BackendEvent::PresentationFailed {
                                canvas_id,
                                presentation,
                            });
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
                        let _ = callback_tx.send(BackendEvent::PresentationPixels {
                            canvas_id,
                            presentation,
                            width,
                            height,
                            bytes: std::sync::Arc::from(pixels),
                        });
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

/// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
fn handle_finish(
    client: &mut ClientState,
    device_id: ObjectId,
    command_buffer_id: ObjectId,
    operations: Vec<EncoderOp>,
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
    // Step 4 (Device timeline): Set commandBuffer.[[command_list]] to this.[[commands]].
    // Note: content runs the content-timeline steps and device-timeline steps
    // 1-3 (validationSucceeded, state ended, validation error) and sends
    // Call::Finish only when validation succeeded there. This handler encodes
    // the recorded operations into a wgpu command buffer; command validation
    // that would happen at recording time is performed here, and an error
    // generated here leaves the command buffer invalid (graphics/README.md).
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
                for op in ops {
                    match op {
                        ComputeOp::SetPipeline(pipeline_id) => {
                            match client.objects.get(&pipeline_id) {
                                Some(Resource::ComputePipeline(pipeline)) => {
                                    pass.set_pipeline(pipeline);
                                }
                                _ => dispatch_one_error(
                                    client,
                                    device_id,
                                    &state,
                                    GpuErrorData {
                                        kind: GpuErrorKind::Validation,
                                        message: String::from("compute pipeline is invalid"),
                                    },
                                ),
                            }
                        }
                        ComputeOp::SetBindGroup {
                            index,
                            group,
                            offsets,
                        } => {
                            let bind_group =
                                group.and_then(|group_id| match client.objects.get(&group_id) {
                                    Some(Resource::BindGroup(group, _, used_resources)) => {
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
                            pass.dispatch_workgroups(x, y, z);
                        }
                        ComputeOp::DispatchIndirect { buffer, offset } => {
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
                let source_buffer = match client.objects.get(&source) {
                    Some(Resource::Buffer(buffer_resource)) => {
                        Some((buffer_resource.buffer.clone(), buffer_resource.size))
                    }
                    _ => None,
                };
                let destination_buffer = match client.objects.get(&destination) {
                    Some(Resource::Buffer(buffer_resource)) => {
                        Some((buffer_resource.buffer.clone(), buffer_resource.size))
                    }
                    _ => None,
                };
                let (
                    Some((source_buffer, source_size)),
                    Some((destination_buffer, destination_size)),
                ) = (source_buffer, destination_buffer)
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
                let valid = source_offset.is_multiple_of(4)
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
                let size = size
                    .unwrap_or_else(|| buffer_size.saturating_sub(offset))
                    .min(buffer_size.saturating_sub(offset));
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
    client: &mut ClientState,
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
    let mut pending: std::collections::VecDeque<RenderOp> = operations.into();
    while let Some(operation) = pending.pop_front() {
        match operation {
            RenderOp::ExecuteBundle(bundle_id) => match client.objects.get(&bundle_id) {
                Some(Resource::RenderBundle(ops)) => {
                    for op in ops.iter().rev() {
                        pending.push_front(op.clone());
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
                Some(Resource::RenderPipeline(pipeline)) => pass.set_pipeline(pipeline),
                _ => dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render pipeline is invalid"),
                    },
                ),
            },
            RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            } => {
                let bind_group = group.and_then(|group_id| match client.objects.get(&group_id) {
                    Some(Resource::BindGroup(group, _, used_resources)) => {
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
                if let Some(buffer_id) = buffer {
                    with_buffer_slice(
                        client,
                        state,
                        device_id,
                        buffer_id,
                        offset,
                        size,
                        resources,
                        |slice| {
                            pass.set_vertex_buffer(slot, slice);
                        },
                    );
                }
            }
            RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => {
                with_buffer_slice(
                    client,
                    state,
                    device_id,
                    buffer,
                    offset,
                    size,
                    resources,
                    |slice| {
                        pass.set_index_buffer(slice, format);
                    },
                );
            }
            RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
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
                pass.draw_indexed(
                    first_index..first_index.saturating_add(index_count),
                    base_vertex,
                    first_instance..first_instance.saturating_add(instance_count),
                );
            }
            RenderOp::DrawIndirect { buffer, offset } => {
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 16, resources)
                {
                    pass.draw_indirect(&buffer, offset);
                }
            }
            RenderOp::DrawIndexedIndirect { buffer, offset } => {
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 20, resources)
                {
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
    client: &ClientState,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    size: Option<u64>,
    resources: &mut CommandBufferResources,
    f: impl FnOnce(wgpu::BufferSlice<'_>),
) -> bool {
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
        return false;
    };
    let end = size
        .map(|size| offset.saturating_add(size))
        .unwrap_or(buffer_resource.size);
    if offset > buffer_resource.size
        || end > buffer_resource.size
        || offset > end
        || !offset.is_multiple_of(4)
        || size.is_some_and(|size| !size.is_multiple_of(4))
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
        return false;
    }
    resources.record_buffer(buffer_id);
    let buffer = buffer_resource.buffer.clone();
    f(buffer.slice(offset..end));
    true
}

fn buffer_for_indirect(
    client: &ClientState,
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
    client: &ClientState,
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
fn handle_submit(client: &mut ClientState, queue_id: ObjectId, command_buffers: Vec<ObjectId>) {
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

fn flush_all_devices(client: &ClientState) {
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
    client: &mut ClientState,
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
    let client_id = client.client;
    let reply = client.reply_sender();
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
            reply.send(WebGpuReplyBody::WorkDone { request });
        }),
    );
    if !state.borrow().lost {
        send_poll_request(&state, event_tx);
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
fn handle_push_error_scope(client: &mut ClientState, device_id: ObjectId, filter: ErrorFilter) {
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
fn handle_pop_error_scope(client: &mut ClientState, device_id: ObjectId, request: RequestId) {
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
        client.reply(WebGpuReplyBody::ErrorScope {
            request,
            result: ErrorScopeResult::OperationError,
        });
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
        client.reply(WebGpuReplyBody::ErrorScope {
            request,
            result: ErrorScopeResult::Error(None),
        });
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
        client.reply(WebGpuReplyBody::ErrorScope {
            request,
            result: ErrorScopeResult::OperationError,
        });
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
    client.reply(WebGpuReplyBody::ErrorScope {
        request,
        result: ErrorScopeResult::Error(error),
    });
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-destroy>
fn handle_destroy_device(client: &mut ClientState, device_id: ObjectId) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    flush_device(&state);
    let device = state.borrow().device.clone();
    // Step 1 (Device timeline): Lose the device(this.[[device]], "destroyed").
    // Note: content unmaps the device's buffers (content-timeline step 1)
    // before sending this call.
    lose_device(
        client,
        device_id,
        DeviceLostReason::Destroyed,
        String::new(),
    );
    device.destroy();
}

/// <https://www.w3.org/TR/webgpu/#lose-the-device>
fn lose_device(
    client: &ClientState,
    device_id: ObjectId,
    reason: DeviceLostReason,
    message: String,
) {
    let Some(state) = device_state(client, device_id) else {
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
    trace_event(
        client,
        "LoseDevice",
        vec![trace::trace_id(client.client, device_id)],
    );
    // Step 2 (Device timeline): Issue the following steps on the content timeline of device.[[content device]]:
    // Step 2.1 (Content timeline): Resolve device.lost with a new GPUDeviceLostInfo with reason set to reason and message set to an implementation-defined value.
    // Note: content resolves device.lost from this DeviceLost reply.
    client.reply(WebGpuReplyBody::DeviceLost {
        device: device_id,
        reason,
        message,
    });
    // Step 3 (Device timeline): Complete any outstanding steps that are waiting until device becomes lost.
    // Note: each pending timeline-event listener issues its steps with the
    // device-lost outcome, in registration order.
    for (_, listener) in listeners {
        listener(TimelineEventOutcome::DeviceLost);
    }
}

fn dispatch_all_errors(client: &ClientState) {
    let mut states = Vec::new();
    for (device_id, resource) in &client.objects {
        if let Resource::Device(state) = resource {
            states.push((*device_id, Rc::clone(state)));
        }
    }
    for (device_id, state) in states {
        let errors = drain_wgpu_errors(&state);
        for error in errors {
            dispatch_one_error(client, device_id, &state, describe_wgpu_error(error));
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
    client: &ClientState,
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
        "Error",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(kind_name),
            String::from(if captured { "captured" } else { "uncaptured" }),
        ],
    );
    if !captured {
        client.reply(WebGpuReplyBody::UncapturedError {
            device: device_id,
            error,
        });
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
