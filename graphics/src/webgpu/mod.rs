//! WebGPU backend: the WebGPU thread, its per-client object tables, error
//! scopes, buffer mapping and command replay on top of `wgpu`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crossbeam_channel::{Receiver, Sender, unbounded};
use ipc::{IpcSender, IpcSharedRegion, SharedBytes};
use ipc_messages::content::CanvasId;
use ipc_messages::webgpu::{
    AdapterOptions, AdapterReply, BindGroupDescriptor, BindGroupLayoutDescriptor,
    BindGroupResourceDescriptor, BufferMapMode, Call, CanvasAlphaMode, CanvasPresentationData,
    ClientId, CompilationMessageData, CompilationMessageKind, ComputeOp, ComputePipelineDescriptor,
    ComputePipelineResult, DeviceLostReason, DeviceRequestError, EncoderOp, ErrorFilter,
    ErrorScopeResult, GpuErrorData, GpuErrorKind, MapResult, ObjectId, PipelineLayoutDescriptor,
    PowerPreference, RenderLoadOp, RenderOp, RenderPassDescriptorData, RenderPipelineDescriptor,
    RenderPipelineResult, RenderStoreOp, RequestId, ShaderModuleDescriptor, WebGpuCommand,
    WebGpuReply, WebGpuReplyBody,
};
use log::{error, info};
use wgpu::{
    Backends, BindingType, DeviceLostReason as WgpuDeviceLostReason, ExternalTexture,
    ExternalTextureDescriptor, ExternalTextureFormat, ExternalTextureTransferFunction, Features,
    Instance, InstanceDescriptor, InstanceFlags, MapMode, PipelineCompilationOptions, PollType,
    PowerPreference as WgpuPowerPreference, RequestAdapterOptions, TextureAspect, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDimension,
};
use wgpu_types::{
    BufferDescriptor, DeviceDescriptor as WgpuDeviceDescriptor, Limits, QuerySetDescriptor,
    SamplerDescriptor, TexelCopyTextureInfo, TextureDescriptor, TextureViewDescriptor,
};

pub struct WebGpuIncoming {
    pub command: WebGpuCommand,
    pub shmem_regions: HashMap<usize, IpcSharedRegion>,
}

/// A presentation surface the WebGPU backend delivers to the compositor.
pub enum PresentationSurface {
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    SharedTexture {
        texture_id: u64,
        surface_id: u32,
        port: ipc_channel::platform::OsMachPort,
        width: u32,
        height: u32,
    },
    Pixels {
        width: u32,
        height: u32,
        bytes: std::sync::Arc<[u8]>,
    },
}

/// A WebGPU canvas presentation completion event delivered to the graphics
/// event loop.
pub struct WebGpuPresentationEvent {
    pub canvas_id: CanvasId,
    pub presentation: u64,
    pub surface: Option<PresentationSurface>,
}

struct DevicePollDone {
    presentations: Vec<(CanvasId, u64, Option<PresentationSurface>)>,
}

enum DevicePollRequest {
    Poll { done: Option<DevicePollDone> },
}

enum BackendEvent {
    Map {
        client: ClientId,
        buffer: ObjectId,
        request: RequestId,
        success: bool,
    },
    WorkDone {
        client: ClientId,
        request: RequestId,
    },
    DeviceLost {
        client: ClientId,
        device: ObjectId,
        reason: DeviceLostReason,
        message: String,
    },
    Errors {
        client: ClientId,
    },
    AdapterReady {
        client: ClientId,
        request: RequestId,
        adapter_id: ObjectId,
        force_fallback_adapter: bool,
        result: Option<wgpu::Adapter>,
    },
    DeviceReady {
        client: ClientId,
        request: RequestId,
        adapter_id: ObjectId,
        device_id: ObjectId,
        queue_id: ObjectId,
        limits: Box<Limits>,
        result: Result<Box<(wgpu::Device, wgpu::Queue)>, String>,
    },
    CompilationInfoReady {
        client: ClientId,
        request: RequestId,
        messages: Vec<CompilationMessageData>,
    },
    PresentationDone(DevicePollDone),
    #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
    PresentationPixels {
        canvas_id: CanvasId,
        presentation: u64,
        width: u32,
        height: u32,
        bytes: std::sync::Arc<[u8]>,
    },
    #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
    PresentationFailed {
        canvas_id: CanvasId,
        presentation: u64,
    },
}

struct FuturePool {
    sender: Option<Sender<Box<dyn FnOnce() + Send>>>,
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
    sender: Sender<WebGpuIncoming>,
    presentation_rx: Receiver<WebGpuPresentationEvent>,
    join: Option<JoinHandle<()>>,
}

impl WebGpuRuntime {
    pub fn start() -> Self {
        let (sender, receiver) = unbounded();
        let (presentation_tx, presentation_rx) = unbounded();
        let join = match std::thread::Builder::new()
            .name(String::from("formal-web:webgpu"))
            .spawn(move || run_webgpu_thread(receiver, presentation_tx))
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
            join,
        }
    }

    pub fn presentation_receiver(&self) -> &Receiver<WebGpuPresentationEvent> {
        &self.presentation_rx
    }

    pub fn send(&self, command: WebGpuCommand, shmem_regions: HashMap<usize, IpcSharedRegion>) {
        if let Err(send_error) = self.sender.send(WebGpuIncoming {
            command,
            shmem_regions,
        }) {
            error!("[webgpu] failed to forward command to WebGPU thread: {send_error}");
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
    client: ClientId,
    reply: IpcSender<WebGpuReply>,
    objects: HashMap<ObjectId, Resource>,
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    canvas_surfaces: HashMap<CanvasId, CanvasSurfaces>,
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    next_presentation_texture_id: u64,
}

impl ClientState {
    fn reply(&self, body: WebGpuReplyBody) {
        if let Err(send_error) = self.reply.send(WebGpuReply {
            client: self.client,
            body,
        }) {
            error!("[webgpu] failed to send reply: {send_error}");
        }
    }
}

enum Resource {
    Invalid,
    Adapter(AdapterResource),
    Device(Rc<RefCell<DeviceState>>),
    Queue {
        device: ObjectId,
    },
    Buffer(BufferResource),
    Texture(TextureResource),
    TextureView(TextureViewResource),
    Sampler(wgpu::Sampler),
    ShaderModule(wgpu::ShaderModule),
    BindGroupLayout(BindGroupLayoutResource),
    PipelineLayout(wgpu::PipelineLayout),
    BindGroup(wgpu::BindGroup, Vec<ExternalTexture>),
    ComputePipeline(wgpu::ComputePipeline),
    RenderPipeline(wgpu::RenderPipeline),
    QuerySet(wgpu::QuerySet),
    RenderBundle(Vec<RenderOp>),
    CommandBuffer {
        device: ObjectId,
        buffer: Option<wgpu::CommandBuffer>,
    },
}

struct TextureResource {
    device: ObjectId,
    texture: wgpu::Texture,
    descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    destroyed: bool,
    canvas: Option<(CanvasId, CanvasAlphaMode)>,
}

#[derive(Clone)]
struct TextureViewResource {
    view: wgpu::TextureView,
    format: TextureFormat,
    aspect: TextureAspect,
    dimension: TextureViewDimension,
    mip_level_count: u32,
    sample_count: u32,
    usage: TextureUsages,
    width: u32,
    height: u32,
}

#[derive(Clone)]
struct BindGroupLayoutResource {
    layout: wgpu::BindGroupLayout,
    external_texture_bindings: Vec<u32>,
}

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
struct CanvasSurfaces {
    device: ObjectId,
    width: u32,
    height: u32,
    next_index: usize,
    surfaces: Vec<PipelineCanvasSurface>,
}

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
struct PipelineCanvasSurface {
    texture: wgpu::Texture,
    texture_id: u64,
    surface_id: u32,
    port: ipc_channel::platform::OsMachPort,
}

struct BlitPipelines {
    bind_group_layout: wgpu::BindGroupLayout,
    opaque: wgpu::RenderPipeline,
    premultiplied: wgpu::RenderPipeline,
    unpremultiplied: wgpu::RenderPipeline,
}

struct AdapterResource {
    adapter: wgpu::Adapter,
    consumed: bool,
    features: Features,
}

struct BufferResource {
    device: ObjectId,
    buffer: wgpu::Buffer,
    size: u64,
    usage: wgpu::BufferUsages,
    destroyed: bool,
    mapped: bool,
    map_mode: Option<BufferMapMode>,
    map_offset: u64,
    map_size: u64,
    current_map: Option<RequestId>,
}

struct BackendErrorScope {
    filter: ErrorFilter,
    errors: Vec<GpuErrorData>,
}

struct DeviceState {
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: Limits,
    held: Vec<wgpu::CommandBuffer>,
    outstanding_work_done: Vec<RequestId>,
    error_scopes: Vec<BackendErrorScope>,
    raised: Arc<Mutex<Vec<wgpu::Error>>>,
    lost: bool,
    poll_tx: Option<Sender<DevicePollRequest>>,
    poll_join: Option<JoinHandle<()>>,
    blit: Option<BlitPipelines>,
}

impl Drop for DeviceState {
    fn drop(&mut self) {
        self.held.clear();
        self.poll_tx.take();
        if let Some(join) = self.poll_join.take()
            && let Err(join_error) = join.join()
        {
            error!("[webgpu] device poll thread panicked: {join_error:?}");
        }
    }
}

fn run_webgpu_thread(
    command_rx: Receiver<WebGpuIncoming>,
    presentation_tx: Sender<WebGpuPresentationEvent>,
) {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::all(),
        flags: InstanceFlags::default() | InstanceFlags::STRICT_WEBGPU_COMPLIANCE,
        ..InstanceDescriptor::new_without_display_handle()
    });
    let (event_tx, event_rx) = unbounded::<BackendEvent>();
    let future_pool = FuturePool::new(2);
    let mut clients: HashMap<ClientId, ClientState> = HashMap::new();

    loop {
        crossbeam_channel::select! {
            recv(command_rx) -> incoming => {
                let Ok(incoming) = incoming else { break };
                let client_id = command_client_id(&incoming.command);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    handle_incoming(
                        &instance,
                        &event_tx,
                        &future_pool,
                        &presentation_tx,
                        &mut clients,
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
                handle_backend_event(&event_tx, &mut clients, event, &presentation_tx);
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
                    if let Some(Resource::BindGroup(group, external_textures)) =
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
        }
    }
}

fn handle_backend_event(
    event_tx: &Sender<BackendEvent>,
    clients: &mut HashMap<ClientId, ClientState>,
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
        BackendEvent::WorkDone { client, request } => {
            if let Some(client_state) = clients.get_mut(&client) {
                client_state.reply(WebGpuReplyBody::WorkDone { request });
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
        BackendEvent::CompilationInfoReady {
            client,
            request,
            messages,
        } => {
            if let Some(client_state) = clients.get_mut(&client) {
                client_state.reply(WebGpuReplyBody::CompilationInfo { request, messages });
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
            buffer,
            request,
            mode_flags,
            offset,
            size,
        } => handle_map_async(event_tx, client, buffer, request, mode_flags, offset, size),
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
        } => handle_create_render_pipeline(client, device, pipeline, descriptor, None),
        Call::CreateRenderPipelineAsync {
            device,
            pipeline,
            request,
            descriptor,
        } => handle_create_render_pipeline(client, device, pipeline, descriptor, Some(request)),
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
            if let Some(Resource::QuerySet(query_set)) = client.objects.remove(&query_set) {
                query_set.destroy();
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
    // Device timeline initialization steps:
    // options.featureLevel must be a feature level string; otherwise adapter
    // is null and the resolution steps run with null.
    if options.feature_level != "core" && options.feature_level != "compatibility" {
        client.reply(WebGpuReplyBody::Adapter {
            request,
            adapter: None,
        });
        return;
    }
    let power_preference = match options.power_preference {
        Some(PowerPreference::LowPower) => WgpuPowerPreference::LowPower,
        Some(PowerPreference::HighPerformance) => WgpuPowerPreference::HighPerformance,
        None => WgpuPowerPreference::None,
    };
    let adapter_options = RequestAdapterOptions {
        power_preference,
        force_fallback_adapter: options.force_fallback_adapter,
        compatible_surface: None,
        apply_limit_buckets: true,
    };
    let client_id = client.client;
    let force_fallback_adapter = options.force_fallback_adapter;
    let instance = instance.clone();
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        // Device timeline initialization step: set adapter to a new adapter
        // object chosen according to the adapter selection rules (or null).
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

    // Device timeline initialization steps: requiredFeatures must be a subset
    // of adapter.[[features]]; requiredLimits validation runs in content
    // against adapter.[[limits]] before the request reaches the backend.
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
        // Device timeline initialization step: creating a new device from
        // adapter with descriptor.
        let device_descriptor = wgpu::DeviceDescriptor {
            label: Some(label.as_str()),
            required_features,
            required_limits: device_limits.clone(),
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
            result,
        }) {
            error!("[webgpu] failed to deliver device result: {send_error}");
        }
    });
}

fn create_device_state(
    event_tx: &Sender<BackendEvent>,
    client: ClientId,
    device_id: ObjectId,
    device: wgpu::Device,
    queue: wgpu::Queue,
    limits: Limits,
) -> DeviceState {
    let raised = Arc::new(Mutex::new(Vec::new()));
    let raised_for_errors = Arc::clone(&raised);
    let errors_tx = event_tx.clone();
    device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
        if let Ok(mut list) = raised_for_errors.lock() {
            list.push(error);
        }
        if let Err(send_error) = errors_tx.send(BackendEvent::Errors { client }) {
            error!("[webgpu] failed to report device error: {send_error}");
        }
    }));

    let lost_tx = event_tx.clone();
    device.set_device_lost_callback(move |reason, message| {
        let reason = match reason {
            WgpuDeviceLostReason::Destroyed => DeviceLostReason::Destroyed,
            WgpuDeviceLostReason::Unknown => DeviceLostReason::Unknown,
        };
        if let Err(send_error) = lost_tx.send(BackendEvent::DeviceLost {
            client,
            device: device_id,
            reason,
            message,
        }) {
            error!("[webgpu] failed to report device loss: {send_error}");
        }
    });

    let (poll_tx, poll_rx) = unbounded::<DevicePollRequest>();
    let poll_device = device.clone();
    let poll_event_tx = event_tx.clone();
    let poll_join = match std::thread::Builder::new()
        .name(String::from("formal-web:webgpu-poll"))
        .spawn(move || {
            while let Ok(request) = poll_rx.recv() {
                if let Err(poll_error) = poll_device.poll(PollType::Wait {
                    submission_index: None,
                    timeout: None,
                }) {
                    error!("[webgpu] device poll failed: {poll_error:?}");
                }
                if let DevicePollRequest::Poll { done } = request
                    && let Some(done) = done
                    && let Err(send_error) =
                        poll_event_tx.send(BackendEvent::PresentationDone(done))
                {
                    error!("[webgpu] failed to deliver presentation done: {send_error}");
                }
            }
        }) {
        Ok(join) => Some(join),
        Err(spawn_error) => {
            error!("[webgpu] failed to spawn device poll thread: {spawn_error}");
            None
        }
    };

    DeviceState {
        device,
        queue,
        limits,
        held: Vec::new(),
        outstanding_work_done: Vec::new(),
        error_scopes: Vec::new(),
        raised,
        lost: false,
        poll_tx: Some(poll_tx),
        poll_join,
        blit: None,
    }
}

fn device_state(client: &ClientState, device_id: ObjectId) -> Option<Rc<RefCell<DeviceState>>> {
    match client.objects.get(&device_id) {
        Some(Resource::Device(state)) => Some(Rc::clone(state)),
        _ => None,
    }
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
            map_mode: descriptor
                .mapped_at_creation
                .then_some(BufferMapMode::Write),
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
        flush_device(&state);
    }
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id)
        && !buffer_resource.destroyed
    {
        buffer_resource.destroyed = true;
        buffer_resource.mapped = false;
        buffer_resource.current_map = None;
        // Note: wgpu rejects bind groups referencing a destroyed buffer, while
        // WebGPU keeps a destroyed buffer valid to use with its device. The
        // wgpu buffer stays alive until the object is released; operations
        // that invalidate on a destroyed buffer check `destroyed` here.
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
fn handle_map_async(
    event_tx: &Sender<BackendEvent>,
    client: &mut ClientState,
    buffer_id: ObjectId,
    request: RequestId,
    mode_flags: u32,
    offset: u64,
    size: u64,
) {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
        return;
    };
    let device_id = buffer_resource.device;
    let Some(state) = device_state(client, device_id) else {
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
        return;
    };
    flush_device(&state);
    if state.borrow().lost {
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: true },
        });
        return;
    }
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
    let valid_mode = matches!(mode_flags, 0x1 | 0x2);
    let mut validation_message = None;
    if destroyed {
        validation_message = Some(String::from("buffer is destroyed"));
    } else if !valid_mode {
        validation_message = Some(String::from("map mode must be READ or WRITE"));
    } else if !offset.is_multiple_of(8) {
        validation_message = Some(String::from("map offset must be a multiple of 8"));
    } else if size == 0 || !size.is_multiple_of(4) {
        validation_message = Some(String::from("map size must be a nonzero multiple of 4"));
    } else if offset.checked_add(size).is_none_or(|end| end > buffer_size) {
        validation_message = Some(String::from("map range is outside the buffer"));
    } else if mode_flags == 0x1 && !usage.contains(wgpu::BufferUsages::MAP_READ) {
        validation_message = Some(String::from("buffer usage does not include MAP_READ"));
    } else if mode_flags == 0x2 && !usage.contains(wgpu::BufferUsages::MAP_WRITE) {
        validation_message = Some(String::from("buffer usage does not include MAP_WRITE"));
    }
    if let Some(message) = validation_message {
        if mode_flags == 0x1 || mode_flags == 0x2 {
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
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
        return;
    }
    let map_mode = if mode_flags == 0x1 {
        BufferMapMode::Read
    } else {
        BufferMapMode::Write
    };
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
        buffer_resource.current_map = Some(request);
        buffer_resource.map_mode = Some(map_mode);
        buffer_resource.map_offset = offset;
        buffer_resource.map_size = size;
        buffer_resource.mapped = false;
    }
    let callback_tx = event_tx.clone();
    let callback_client = client.client;
    let callback_buffer = buffer_id;
    buffer_handle.slice(offset..offset + size).map_async(
        map_mode_to_wgpu(map_mode),
        move |result| {
            if let Err(send_error) = callback_tx.send(BackendEvent::Map {
                client: callback_client,
                buffer: callback_buffer,
                request,
                success: result.is_ok(),
            }) {
                error!("[webgpu] failed to report map result: {send_error}");
            }
        },
    );
    send_poll_request(&state);
}

fn map_mode_to_wgpu(mode: BufferMapMode) -> MapMode {
    match mode {
        BufferMapMode::Read => MapMode::Read,
        BufferMapMode::Write => MapMode::Write,
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
fn handle_map_callback(
    client: &mut ClientState,
    buffer_id: ObjectId,
    request: RequestId,
    success: bool,
) {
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
    if current != Some(request) || destroyed {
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
        client.reply(WebGpuReplyBody::Map {
            request,
            result: MapResult::Failed { aborted: false },
        });
        return;
    }
    let bytes = if map_mode == Some(BufferMapMode::Read) {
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
    let (buffer_handle, destroyed, mapped, map_mode, map_offset, map_size) =
        match client.objects.get(&buffer_id) {
            Some(Resource::Buffer(buffer_resource)) => (
                buffer_resource.buffer.clone(),
                buffer_resource.destroyed,
                buffer_resource.mapped,
                buffer_resource.map_mode,
                buffer_resource.map_offset,
                buffer_resource.map_size,
            ),
            _ => return,
        };
    if !destroyed && mapped {
        if let Some(key) = data_shmem_key
            && map_mode == Some(BufferMapMode::Write)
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
    let destroyed = buffer_resource.destroyed;
    let mapped = buffer_resource.mapped;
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
    let bytes = region.as_slice();
    let mut validation_message = None;
    if destroyed {
        validation_message = Some(String::from("buffer is destroyed"));
    } else if mapped {
        validation_message = Some(String::from("buffer is mapped"));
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
    let device = state.borrow().device.clone();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(descriptor.label.as_str()),
        source: wgpu::ShaderSource::Wgsl(descriptor.code.into()),
    });
    client
        .objects
        .insert(module_id, Resource::ShaderModule(module));
}

/// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
fn handle_get_compilation_info(
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ClientState,
    module_id: ObjectId,
    request: RequestId,
) {
    let Some(Resource::ShaderModule(module)) = client.objects.get(&module_id) else {
        client.reply(WebGpuReplyBody::CompilationInfo {
            request,
            messages: Vec::new(),
        });
        return;
    };
    let module = module.clone();
    let client_id = client.client;
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        // Device timeline initialization steps: resolve the compilation info
        // from the shader module.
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
        if let Err(send_error) = event_tx.send(BackendEvent::CompilationInfoReady {
            client: client_id,
            request,
            messages,
        }) {
            error!("[webgpu] failed to deliver compilation info: {send_error}");
        }
    });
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
    let device = state.borrow().device.clone();
    let Some(Resource::ShaderModule(module)) = client.objects.get(&descriptor.module) else {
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
    let layout = match descriptor.layout {
        Some(layout_id) => match client.objects.get(&layout_id) {
            Some(Resource::PipelineLayout(layout)) => Some(layout.clone()),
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
    client
        .objects
        .insert(pipeline_id, Resource::ComputePipeline(pipeline));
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
    if state.borrow().lost {
        client.reply(WebGpuReplyBody::ComputePipeline {
            request,
            result: ComputePipelineResult::Lost,
        });
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    }
    let device = state.borrow().device.clone();
    let module = match client.objects.get(&descriptor.module) {
        Some(Resource::ShaderModule(module)) => module.clone(),
        _ => {
            let error = GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("pipeline shader module is invalid"),
            };
            client.reply(WebGpuReplyBody::ComputePipeline {
                request,
                result: ComputePipelineResult::ValidationError(error),
            });
            client.objects.insert(pipeline_id, Resource::Invalid);
            return;
        }
    };
    let layout = match descriptor.layout {
        Some(layout_id) => match client.objects.get(&layout_id) {
            Some(Resource::PipelineLayout(layout)) => Some(layout.clone()),
            _ => {
                let error = GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline layout is invalid"),
                };
                client.objects.insert(pipeline_id, Resource::Invalid);
                client.reply(WebGpuReplyBody::ComputePipeline {
                    request,
                    result: ComputePipelineResult::ValidationError(error),
                });
                return;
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
    let errors = drain_wgpu_errors(&state);
    if let Some(first) = errors.into_iter().next() {
        let error = describe_wgpu_error(first);
        client.objects.insert(pipeline_id, Resource::Invalid);
        client.reply(WebGpuReplyBody::ComputePipeline {
            request,
            result: ComputePipelineResult::ValidationError(error),
        });
        return;
    }
    client
        .objects
        .insert(pipeline_id, Resource::ComputePipeline(pipeline));
    client.reply(WebGpuReplyBody::ComputePipeline {
        request,
        result: ComputePipelineResult::Created,
    });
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
    client.objects.insert(
        layout_id,
        Resource::BindGroupLayout(BindGroupLayoutResource {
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
    let device = state.borrow().device.clone();
    let (layout, external_texture_bindings) = match client.objects.get(&descriptor.layout) {
        Some(Resource::BindGroupLayout(layout)) => (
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
    let mut validation_message = None;
    for entry in &descriptor.entries {
        let expects_external_texture = external_texture_bindings.contains(&entry.binding);
        match &entry.resource {
            BindGroupResourceDescriptor::Buffer {
                buffer,
                offset,
                size,
            } => match client.objects.get(buffer) {
                Some(Resource::Buffer(buffer_resource)) => {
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
                }
                _ => {
                    validation_message = Some(String::from("bind group buffer is invalid"));
                    break;
                }
            },
            BindGroupResourceDescriptor::Sampler(sampler_id) => {
                match client.objects.get(sampler_id) {
                    Some(Resource::Sampler(sampler)) => {
                        resources.push(OwnedBindingResource::Sampler(sampler.clone()));
                    }
                    _ => {
                        validation_message = Some(String::from("bind group sampler is invalid"));
                        break;
                    }
                }
            }
            BindGroupResourceDescriptor::TextureView(view_id) => {
                match client.objects.get(view_id) {
                    Some(Resource::TextureView(view)) => {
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
                    Some(Resource::Texture(texture)) => {
                        let dimension = match texture.descriptor.dimension {
                            TextureDimension::D1 => TextureViewDimension::D1,
                            TextureDimension::D2 => TextureViewDimension::D2,
                            TextureDimension::D3 => TextureViewDimension::D3,
                        };
                        let view = TextureViewResource {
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
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: &layout,
        entries: &entries,
    });
    client
        .objects
        .insert(group_id, Resource::BindGroup(group, external_textures));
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
    let Some(Resource::Texture(texture)) = client.objects.get_mut(&texture_id) else {
        return;
    };
    if !texture.destroyed {
        texture.destroyed = true;
        // Note: wgpu rejects views of a destroyed texture, while WebGPU keeps
        // a destroyed texture valid to use with its device. The wgpu texture
        // stays alive until the object is released; operations that invalidate
        // on a destroyed texture check `destroyed` here.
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
        TextureViewResource {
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
    client
        .objects
        .insert(sampler_id, Resource::Sampler(sampler));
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
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(descriptor.label.as_str()),
        entries: &descriptor.entries,
    });
    client.objects.insert(
        layout_id,
        Resource::BindGroupLayout(BindGroupLayoutResource {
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
    let max_bind_groups = state.borrow().limits.max_bind_groups as usize;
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
            Some(Resource::BindGroupLayout(layout)) => layouts.push(Some(layout.layout.clone())),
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
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(descriptor.label.as_str()),
        bind_group_layouts: &layout_refs,
        immediate_size: 0,
    });
    client
        .objects
        .insert(layout_id, Resource::PipelineLayout(layout));
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipeline>
fn handle_create_render_pipeline(
    client: &mut ClientState,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    descriptor: Box<RenderPipelineDescriptor>,
    request: Option<RequestId>,
) {
    let reply_result = |client: &ClientState, result: RenderPipelineResult| {
        if let Some(request) = request {
            client.reply(WebGpuReplyBody::RenderPipeline { request, result });
        }
    };
    let Some(state) = device_state(client, device_id) else {
        reply_result(client, RenderPipelineResult::Lost);
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    if state.borrow().lost {
        reply_result(client, RenderPipelineResult::Lost);
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    }
    let device = state.borrow().device.clone();
    let module = match client.objects.get(&descriptor.vertex.module) {
        Some(Resource::ShaderModule(module)) => module.clone(),
        _ => {
            let error = GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex shader module is invalid"),
            };
            if request.is_some() {
                reply_result(client, RenderPipelineResult::ValidationError(error));
            } else {
                dispatch_one_error(client, device_id, &state, error);
            }
            client.objects.insert(pipeline_id, Resource::Invalid);
            return;
        }
    };
    let fragment_module = match &descriptor.fragment {
        Some(fragment) => match client.objects.get(&fragment.module) {
            Some(Resource::ShaderModule(module)) => Some(module.clone()),
            _ => {
                let error = GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("fragment shader module is invalid"),
                };
                if request.is_some() {
                    reply_result(client, RenderPipelineResult::ValidationError(error));
                } else {
                    dispatch_one_error(client, device_id, &state, error);
                }
                client.objects.insert(pipeline_id, Resource::Invalid);
                return;
            }
        },
        None => None,
    };
    let layout = match descriptor.layout {
        Some(layout_id) => match client.objects.get(&layout_id) {
            Some(Resource::PipelineLayout(layout)) => Some(layout.clone()),
            _ => {
                let error = GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline layout is invalid"),
                };
                if request.is_some() {
                    reply_result(client, RenderPipelineResult::ValidationError(error));
                } else {
                    dispatch_one_error(client, device_id, &state, error);
                }
                client.objects.insert(pipeline_id, Resource::Invalid);
                return;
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
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
    });
    if request.is_some() {
        let errors = drain_wgpu_errors(&state);
        if let Some(first) = errors.into_iter().next() {
            let error = describe_wgpu_error(first);
            client.objects.insert(pipeline_id, Resource::Invalid);
            reply_result(client, RenderPipelineResult::ValidationError(error));
            return;
        }
    }
    client
        .objects
        .insert(pipeline_id, Resource::RenderPipeline(pipeline));
    if request.is_some() {
        reply_result(client, RenderPipelineResult::Created);
    }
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
    let device = state.borrow().device.clone();
    let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some(descriptor.label.as_str()),
        ty: descriptor.ty,
        count: descriptor.count.max(1),
    });
    client
        .objects
        .insert(query_set_id, Resource::QuerySet(query_set));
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
    canvas_id: CanvasId,
    presentation: u64,
    texture: wgpu::Texture,
    width: u32,
    height: u32,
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

fn handle_present(
    event_tx: &Sender<BackendEvent>,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    client: &mut ClientState,
    presentations: Vec<CanvasPresentationData>,
) {
    #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
    let _ = event_tx;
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
                send_poll_request(&state);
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
    let mut encoder = device.create_command_encoder(&Default::default());
    for operation in operations {
        match operation {
            EncoderOp::ComputePass(ops) => {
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
                                    Some(Resource::BindGroup(group, ..)) => Some(group.clone()),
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
                            if buffer_resource.destroyed
                                || !offset.is_multiple_of(4)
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
                    Some(Resource::Buffer(buffer_resource)) if !buffer_resource.destroyed => {
                        Some((buffer_resource.buffer.clone(), buffer_resource.size))
                    }
                    _ => None,
                };
                let destination_buffer = match client.objects.get(&destination) {
                    Some(Resource::Buffer(buffer_resource)) if !buffer_resource.destroyed => {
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
                    Some(Resource::Buffer(buffer_resource)) if !buffer_resource.destroyed => {
                        Some(buffer_resource.buffer.clone())
                    }
                    _ => None,
                };
                let dst_texture = match client.objects.get(&destination.texture) {
                    Some(Resource::Texture(texture_resource)) if !texture_resource.destroyed => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                match (src_buffer, dst_texture) {
                    (Some(src_buffer), Some(dst_texture)) => {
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
                    Some(Resource::Texture(texture_resource)) if !texture_resource.destroyed => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                let dst_buffer = match client.objects.get(&destination.buffer) {
                    Some(Resource::Buffer(buffer_resource)) if !buffer_resource.destroyed => {
                        Some(buffer_resource.buffer.clone())
                    }
                    _ => None,
                };
                match (src_texture, dst_buffer) {
                    (Some(src_texture), Some(dst_buffer)) => {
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
                    Some(Resource::Texture(texture_resource)) if !texture_resource.destroyed => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                let dst_texture = match client.objects.get(&destination.texture) {
                    Some(Resource::Texture(texture_resource)) if !texture_resource.destroyed => {
                        Some(texture_resource.texture.clone())
                    }
                    _ => None,
                };
                match (src_texture, dst_texture) {
                    (Some(src_texture), Some(dst_texture)) => {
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
                    Some(Resource::Buffer(buffer_resource)) if !buffer_resource.destroyed => {
                        Some((buffer_resource.buffer.clone(), buffer_resource.size))
                    }
                    _ => None,
                };
                let Some((buffer, buffer_size)) = buffer_resource else {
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
                encoder.clear_buffer(&buffer, offset, Some(size));
            }
            EncoderOp::ResolveQuerySet {
                query_set,
                first_query,
                query_count,
                destination,
                destination_offset,
            } => {
                let query_set = match client.objects.get(&query_set) {
                    Some(Resource::QuerySet(set)) => Some(set.clone()),
                    _ => None,
                };
                let destination = match client.objects.get(&destination) {
                    Some(Resource::Buffer(buffer)) if !buffer.destroyed => {
                        Some(buffer.buffer.clone())
                    }
                    _ => None,
                };
                match (query_set, destination) {
                    (Some(query_set), Some(destination)) => encoder.resolve_query_set(
                        &query_set,
                        first_query..first_query.saturating_add(query_count),
                        &destination,
                        destination_offset,
                    ),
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
    let command_buffer = encoder.finish();
    client.objects.insert(
        command_buffer_id,
        Resource::CommandBuffer {
            device: device_id,
            buffer: Some(command_buffer),
        },
    );
}

fn handle_render_pass(
    client: &mut ClientState,
    device_id: ObjectId,
    state: &Rc<RefCell<DeviceState>>,
    encoder: &mut wgpu::CommandEncoder,
    descriptor: RenderPassDescriptorData,
    operations: Vec<RenderOp>,
) {
    struct ResolvedColor {
        view: wgpu::TextureView,
        resolve_target: Option<wgpu::TextureView>,
        depth_slice: Option<u32>,
        clear_value: [f64; 4],
        load_op: RenderLoadOp,
        store_op: RenderStoreOp,
    }
    let mut colors: Vec<Option<ResolvedColor>> =
        Vec::with_capacity(descriptor.color_attachments.len());
    for attachment in &descriptor.color_attachments {
        let Some(attachment) = attachment else {
            colors.push(None);
            continue;
        };
        let view = match client.objects.get(&attachment.view) {
            Some(Resource::TextureView(view)) => Some(view.view.clone()),
            _ => None,
        };
        let resolve_target =
            attachment
                .resolve_target
                .and_then(|target| match client.objects.get(&target) {
                    Some(Resource::TextureView(view)) => Some(view.view.clone()),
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
        depth_load: Option<RenderLoadOp>,
        depth_store: Option<RenderStoreOp>,
        stencil_load: Option<RenderLoadOp>,
        stencil_store: Option<RenderStoreOp>,
    }
    let mut depth_stencil: Option<ResolvedDepthStencil> = None;
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        match client.objects.get(&attachment.view) {
            Some(Resource::TextureView(view)) => {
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
                        || (attachment.depth_load_op == Some(RenderLoadOp::Clear)
                            && attachment.depth_store_op == Some(RenderStoreOp::Discard)))
                        && (!has_stencil
                            || (attachment.stencil_load_op == Some(RenderLoadOp::Clear)
                                && attachment.stencil_store_op == Some(RenderStoreOp::Discard))));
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
                            RenderLoadOp::Load => wgpu::LoadOp::Load,
                            RenderLoadOp::Clear => wgpu::LoadOp::Clear(wgpu::Color {
                                r: attachment.clear_value[0],
                                g: attachment.clear_value[1],
                                b: attachment.clear_value[2],
                                a: attachment.clear_value[3],
                            }),
                        },
                        store: store_op(attachment.store_op),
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
                Some(Resource::QuerySet(set)) => Some(set.clone()),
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
            Some(Resource::QuerySet(set)) => Some(set.clone()),
            _ => None,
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
                    Some(Resource::BindGroup(group, ..)) => Some(group.clone()),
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
                    with_buffer_slice(client, state, device_id, buffer_id, offset, size, |slice| {
                        pass.set_vertex_buffer(slot, slice);
                    });
                }
            }
            RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => {
                with_buffer_slice(client, state, device_id, buffer, offset, size, |slice| {
                    pass.set_index_buffer(slice, format);
                });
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
                    buffer_for_indirect(client, state, device_id, buffer, offset, 16)
                {
                    pass.draw_indirect(&buffer, offset);
                }
            }
            RenderOp::DrawIndexedIndirect { buffer, offset } => {
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 20)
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

fn store_op(store: RenderStoreOp) -> wgpu::StoreOp {
    match store {
        RenderStoreOp::Store => wgpu::StoreOp::Store,
        RenderStoreOp::Discard => wgpu::StoreOp::Discard,
    }
}

fn depth_load_store<T: Copy>(
    load: Option<RenderLoadOp>,
    store: Option<RenderStoreOp>,
    clear: T,
) -> Option<wgpu::Operations<T>> {
    if load.is_none() && store.is_none() {
        return None;
    }
    Some(wgpu::Operations {
        load: match load.unwrap_or(RenderLoadOp::Load) {
            RenderLoadOp::Load => wgpu::LoadOp::Load,
            RenderLoadOp::Clear => wgpu::LoadOp::Clear(clear),
        },
        store: store_op(store.unwrap_or(RenderStoreOp::Store)),
    })
}

fn with_buffer_slice(
    client: &ClientState,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    size: Option<u64>,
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
    if buffer_resource.destroyed {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex/index buffer is destroyed"),
            },
        );
        return false;
    }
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
    if buffer_resource.destroyed
        || !offset.is_multiple_of(4)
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
    Some((buffer_resource.buffer.clone(), offset))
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
    let mut taken = Vec::with_capacity(command_buffers.len());
    for command_buffer_id in command_buffers {
        match client.objects.get_mut(&command_buffer_id) {
            Some(Resource::CommandBuffer { device, buffer }) if *device == device_id => {
                match buffer.take() {
                    Some(buffer) => taken.push(buffer),
                    None => dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("command buffer was already submitted"),
                        },
                    ),
                }
            }
            _ => dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("command buffer is invalid"),
                },
            ),
        }
    }
    state.borrow_mut().held.extend(taken);
}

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
    if state.borrow().lost {
        client.reply(WebGpuReplyBody::WorkDone { request });
        return;
    }
    let queue = state.borrow().queue.clone();
    let callback_tx = event_tx.clone();
    let callback_client = client.client;
    queue.on_submitted_work_done(move || {
        if let Err(send_error) = callback_tx.send(BackendEvent::WorkDone {
            client: callback_client,
            request,
        }) {
            error!("[webgpu] failed to report submitted work done: {send_error}");
        }
    });
    state.borrow_mut().outstanding_work_done.push(request);
    send_poll_request(&state);
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
fn handle_push_error_scope(client: &mut ClientState, device_id: ObjectId, filter: ErrorFilter) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    flush_device(&state);
    state.borrow_mut().error_scopes.push(BackendErrorScope {
        filter,
        errors: Vec::new(),
    });
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
fn handle_pop_error_scope(client: &mut ClientState, device_id: ObjectId, request: RequestId) {
    let Some(state) = device_state(client, device_id) else {
        client.reply(WebGpuReplyBody::ErrorScope {
            request,
            result: ErrorScopeResult::OperationError,
        });
        return;
    };
    flush_device(&state);
    if state.borrow().lost {
        client.reply(WebGpuReplyBody::ErrorScope {
            request,
            result: ErrorScopeResult::Error(None),
        });
        return;
    }
    let popped = state.borrow_mut().error_scopes.pop();
    let Some(scope) = popped else {
        client.reply(WebGpuReplyBody::ErrorScope {
            request,
            result: ErrorScopeResult::OperationError,
        });
        return;
    };
    let error = scope.errors.into_iter().next();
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
    let outstanding = {
        let mut state = state.borrow_mut();
        if state.lost {
            return;
        }
        state.lost = true;
        state.held.clear();
        std::mem::take(&mut state.outstanding_work_done)
    };
    client.reply(WebGpuReplyBody::DeviceLost {
        device: device_id,
        reason,
        message,
    });
    for request in outstanding {
        client.reply(WebGpuReplyBody::WorkDone { request });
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
    let raised = Arc::clone(&state.borrow().raised);
    match raised.lock() {
        Ok(mut list) => list.drain(..).collect(),
        Err(poisoned) => {
            error!("[webgpu] device error list mutex was poisoned");
            poisoned.into_inner().drain(..).collect()
        }
    }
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
    if !captured {
        client.reply(WebGpuReplyBody::UncapturedError {
            device: device_id,
            error,
        });
    }
}

fn send_poll_request(state: &Rc<RefCell<DeviceState>>) {
    send_poll_request_with_done(state, None);
}

fn send_poll_request_with_done(state: &Rc<RefCell<DeviceState>>, done: Option<DevicePollDone>) {
    let sender = state.borrow().poll_tx.clone();
    if let Some(sender) = sender
        && let Err(send_error) = sender.send(DevicePollRequest::Poll { done })
    {
        error!("[webgpu] failed to request a device poll: {send_error}");
    }
}
