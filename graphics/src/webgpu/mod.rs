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
use ipc_messages::webgpu::{
    AdapterInfoData, AdapterOptions, AdapterReply, BindGroupDescriptor, BufferDescriptor,
    BufferMapMode, Call, ClientId, CompilationMessageData, CompilationMessageKind, ComputeOp,
    ComputePipelineDescriptor, ComputePipelineResult, DeviceDescriptor, DeviceLostReason,
    DeviceRequestError, EncoderOp, ErrorFilter, ErrorScopeResult, GpuErrorData, GpuErrorKind,
    MapResult, ObjectId, PowerPreference, RequestId, ShaderModuleDescriptor, WebGpuCommand,
    WebGpuReply, WebGpuReplyBody, get_limit,
};
use log::{error, info};
use wgpu::{
    Backends, DeviceLostReason as WgpuDeviceLostReason, Features, Instance, InstanceDescriptor,
    InstanceFlags, Limits, MapMode, PollType, PowerPreference as WgpuPowerPreference,
    RequestAdapterOptions,
};

pub struct WebGpuIncoming {
    pub command: WebGpuCommand,
    pub shmem_regions: HashMap<usize, IpcSharedRegion>,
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
}

pub struct WebGpuRuntime {
    sender: Sender<WebGpuIncoming>,
    join: Option<JoinHandle<()>>,
}

impl WebGpuRuntime {
    pub fn start() -> Self {
        let (sender, receiver) = unbounded();
        let join = match std::thread::Builder::new()
            .name(String::from("formal-web:webgpu"))
            .spawn(move || run_webgpu_thread(receiver))
        {
            Ok(join) => Some(join),
            Err(spawn_error) => {
                error!("[webgpu] failed to spawn WebGPU thread: {spawn_error}");
                None
            }
        };
        Self { sender, join }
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
    ShaderModule(wgpu::ShaderModule),
    BindGroupLayout(wgpu::BindGroupLayout),
    BindGroup(wgpu::BindGroup),
    ComputePipeline(wgpu::ComputePipeline),
    CommandBuffer {
        device: ObjectId,
        buffer: Option<wgpu::CommandBuffer>,
    },
}

struct AdapterResource {
    adapter: wgpu::Adapter,
    consumed: bool,
    features: Features,
    limits: Limits,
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
    held: Vec<wgpu::CommandBuffer>,
    outstanding_work_done: Vec<RequestId>,
    error_scopes: Vec<BackendErrorScope>,
    raised: Arc<Mutex<Vec<wgpu::Error>>>,
    lost: bool,
    poll_tx: Option<Sender<()>>,
    poll_join: Option<JoinHandle<()>>,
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

fn run_webgpu_thread(command_rx: Receiver<WebGpuIncoming>) {
    let instance = Instance::new(InstanceDescriptor {
        backends: Backends::all(),
        flags: InstanceFlags::default(),
        ..InstanceDescriptor::new_without_display_handle()
    });
    let (event_tx, event_rx) = unbounded::<BackendEvent>();
    let mut clients: HashMap<ClientId, ClientState> = HashMap::new();

    loop {
        crossbeam_channel::select! {
            recv(command_rx) -> incoming => {
                let Ok(incoming) = incoming else { break };
                let client_id = command_client_id(&incoming.command);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    handle_incoming(&instance, &event_tx, &mut clients, incoming);
                }));
                if let Err(panic_payload) = result {
                    let message = panic_message(&panic_payload);
                    error!("[webgpu] panic handling command for client {client_id:?}: {message}");
                    if let Some(mut client) = clients.remove(&client_id) {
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
                handle_backend_event(&mut clients, event);
            }
        }
    }

    for client in clients.values() {
        dispatch_all_errors(client);
    }
    clients.clear();
}

fn command_client_id(command: &WebGpuCommand) -> ClientId {
    match command {
        WebGpuCommand::RegisterClient { client, .. } => *client,
        WebGpuCommand::ReleaseClient { client } => *client,
        WebGpuCommand::ReleaseObjects { client, .. } => *client,
        WebGpuCommand::Call { client, .. } => *client,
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
                },
            );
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
                    client_state.objects.remove(&object);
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
                client_state,
                call,
                &incoming.shmem_regions,
            );
            dispatch_all_errors(client_state);
        }
    }
}

fn handle_backend_event(clients: &mut HashMap<ClientId, ClientState>, event: BackendEvent) {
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
    }
}

fn handle_call(
    instance: &Instance,
    event_tx: &Sender<BackendEvent>,
    client: &mut ClientState,
    call: Call,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    match call {
        Call::RequestAdapter {
            request,
            adapter,
            options,
        } => handle_request_adapter(instance, client, request, adapter, options),
        Call::RequestDevice {
            request,
            adapter,
            device,
            queue,
            descriptor,
        } => handle_request_device(
            event_tx, client, request, adapter, device, queue, descriptor,
        ),
        Call::CreateBuffer {
            device,
            buffer,
            descriptor,
        } => handle_create_buffer(client, device, buffer, descriptor),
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
            handle_get_compilation_info(client, module, request)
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
    }
}

fn handle_request_adapter(
    instance: &Instance,
    client: &mut ClientState,
    request: RequestId,
    adapter_id: ObjectId,
    options: AdapterOptions,
) {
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
    let Some(adapter) = pollster::block_on(instance.request_adapter(&adapter_options)).ok() else {
        client.reply(WebGpuReplyBody::Adapter {
            request,
            adapter: None,
        });
        return;
    };
    let features = adapter.features() & Features::all_webgpu_mask();
    let limits = adapter.limits();
    let info = adapter.get_info();
    let is_fallback_adapter =
        info.device_type == wgpu::DeviceType::Cpu || options.force_fallback_adapter;
    let adapter_info = AdapterInfoData {
        vendor: info.vendor.to_string(),
        architecture: String::new(),
        device: info.device.to_string(),
        description: info.name,
        subgroup_min_size: info.subgroup_min_size,
        subgroup_max_size: info.subgroup_max_size,
        is_fallback_adapter,
    };
    let reply = AdapterReply {
        features,
        limits: limits.clone(),
        info: adapter_info.clone(),
        is_fallback_adapter,
    };
    client.objects.insert(
        adapter_id,
        Resource::Adapter(AdapterResource {
            adapter,
            consumed: false,
            features,
            limits,
        }),
    );
    client.reply(WebGpuReplyBody::Adapter {
        request,
        adapter: Some(Box::new(reply)),
    });
}

fn handle_request_device(
    event_tx: &Sender<BackendEvent>,
    client: &mut ClientState,
    request: RequestId,
    adapter_id: ObjectId,
    device_id: ObjectId,
    queue_id: ObjectId,
    descriptor: Box<DeviceDescriptor>,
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
    let adapter_limits = adapter_resource.limits.clone();
    let consumed = adapter_resource.consumed;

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
    if descriptor.invalid_required_limits {
        client.reply(WebGpuReplyBody::Device {
            request,
            device: device_id,
            queue: queue_id,
            result: Err(DeviceRequestError::OperationError(String::from(
                "requiredLimits contains an unknown or invalid limit",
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
    for (name, value) in ipc_messages::webgpu::limit_values(&descriptor.required_limits) {
        let Some(adapter_value) = get_limit(&adapter_limits, name) else {
            continue;
        };
        let alignment = name.starts_with("min");
        let better = if alignment {
            value < adapter_value
        } else {
            value > adapter_value
        };
        if better {
            client.reply(WebGpuReplyBody::Device {
                request,
                device: device_id,
                queue: queue_id,
                result: Err(DeviceRequestError::OperationError(format!(
                    "required limit {name} is better than the adapter limitation"
                ))),
            });
            return;
        }
    }

    let device_descriptor = wgpu::DeviceDescriptor {
        label: Some(descriptor.label.as_str()),
        required_features: descriptor.required_features,
        required_limits: adapter_limits.clone(),
        ..Default::default()
    };
    let device_result = pollster::block_on(adapter.request_device(&device_descriptor));
    let (device, queue) = match device_result {
        Ok(pair) => pair,
        Err(device_error) => {
            client.reply(WebGpuReplyBody::Device {
                request,
                device: device_id,
                queue: queue_id,
                result: Err(DeviceRequestError::OperationError(format!(
                    "requestDevice failed: {device_error}"
                ))),
            });
            return;
        }
    };
    if let Some(Resource::Adapter(adapter_resource)) = client.objects.get_mut(&adapter_id) {
        adapter_resource.consumed = true;
    }
    let state = create_device_state(event_tx, client.client, device_id, device, queue);
    client
        .objects
        .insert(device_id, Resource::Device(Rc::new(RefCell::new(state))));
    client
        .objects
        .insert(queue_id, Resource::Queue { device: device_id });
    client.reply(WebGpuReplyBody::Device {
        request,
        device: device_id,
        queue: queue_id,
        result: Ok(()),
    });
}

fn create_device_state(
    event_tx: &Sender<BackendEvent>,
    client: ClientId,
    device_id: ObjectId,
    device: wgpu::Device,
    queue: wgpu::Queue,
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

    let (poll_tx, poll_rx) = unbounded::<()>();
    let poll_device = device.clone();
    let poll_join = match std::thread::Builder::new()
        .name(String::from("formal-web:webgpu-poll"))
        .spawn(move || {
            while poll_rx.recv().is_ok() {
                if let Err(poll_error) = poll_device.poll(PollType::Wait {
                    submission_index: None,
                    timeout: None,
                }) {
                    error!("[webgpu] device poll failed: {poll_error:?}");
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
        held: Vec::new(),
        outstanding_work_done: Vec::new(),
        error_scopes: Vec::new(),
        raised,
        lost: false,
        poll_tx: Some(poll_tx),
        poll_join,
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

fn handle_create_buffer(
    client: &mut ClientState,
    device_id: ObjectId,
    buffer_id: ObjectId,
    descriptor: BufferDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(buffer_id, Resource::Invalid);
        return;
    };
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
        buffer_resource.buffer.destroy();
    }
}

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

fn handle_get_compilation_info(client: &mut ClientState, module_id: ObjectId, request: RequestId) {
    let Some(Resource::ShaderModule(module)) = client.objects.get(&module_id) else {
        client.reply(WebGpuReplyBody::CompilationInfo {
            request,
            messages: Vec::new(),
        });
        return;
    };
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
    client.reply(WebGpuReplyBody::CompilationInfo { request, messages });
}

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
    let module = module.clone();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: None,
        module: &module,
        entry_point: descriptor.entry_point.as_deref(),
        compilation_options: Default::default(),
        cache: None,
    });
    client
        .objects
        .insert(pipeline_id, Resource::ComputePipeline(pipeline));
}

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
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: None,
        module: &module,
        entry_point: descriptor.entry_point.as_deref(),
        compilation_options: Default::default(),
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
    let Some(Resource::ComputePipeline(pipeline)) = client.objects.get(&pipeline_id) else {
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
    let layout = pipeline.get_bind_group_layout(index);
    client
        .objects
        .insert(layout_id, Resource::BindGroupLayout(layout));
}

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
    let Some(Resource::BindGroupLayout(layout)) = client.objects.get(&descriptor.layout) else {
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
    };
    let layout = layout.clone();
    let mut buffer_handles: Vec<Option<wgpu::Buffer>> =
        Vec::with_capacity(descriptor.entries.len());
    let mut validation_message = None;
    for entry in &descriptor.entries {
        match client.objects.get(&entry.buffer) {
            Some(Resource::Buffer(buffer_resource)) if !buffer_resource.destroyed => {
                let end = entry.size.map(|size| entry.offset.saturating_add(size));
                if entry.offset > buffer_resource.size
                    || end.is_some_and(|end| end > buffer_resource.size)
                {
                    validation_message = Some(String::from(
                        "bind group buffer range is outside the buffer",
                    ));
                    break;
                }
                buffer_handles.push(Some(buffer_resource.buffer.clone()));
            }
            _ => {
                validation_message = Some(String::from("bind group buffer is invalid"));
                break;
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
        .zip(buffer_handles.iter())
        .map(|(entry, buffer)| wgpu::BindGroupEntry {
            binding: entry.binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buffer.as_ref().expect("validated buffer handle"),
                offset: entry.offset,
                size: entry.size.and_then(std::num::NonZeroU64::new),
            }),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: &layout,
        entries: &entries,
    });
    client.objects.insert(group_id, Resource::BindGroup(group));
}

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
                                    Some(Resource::BindGroup(group)) => Some(group.clone()),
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

fn handle_destroy_device(client: &mut ClientState, device_id: ObjectId) {
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    let device = state.borrow().device.clone();
    lose_device(
        client,
        device_id,
        DeviceLostReason::Destroyed,
        String::new(),
    );
    device.destroy();
}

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
    let sender = state.borrow().poll_tx.clone();
    if let Some(sender) = sender
        && let Err(send_error) = sender.send(())
    {
        error!("[webgpu] failed to request a device poll: {send_error}");
    }
}
