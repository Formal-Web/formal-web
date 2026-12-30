pub(crate) mod adapter;
pub(crate) mod bind_group;
pub(crate) mod buffer;
pub(crate) mod canvas;
pub(crate) mod command_encoder;
pub(crate) mod device;
pub(crate) mod error;
pub(crate) mod gpu;
pub(crate) mod handle;
pub(crate) mod object_base;
pub(crate) mod pending;
pub(crate) mod pipeline;
pub(crate) mod query_set;
pub(crate) mod queue;
pub(crate) mod render_bundle;
pub(crate) mod sampler;
pub(crate) mod shader_module;
pub(crate) mod texture;

use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use ipc::IpcSharedRegion;
use ipc_messages::graphics::GraphicsCommand;
use ipc_messages::webgpu::{
    Call, ClientId, ObjectId, RequestId, WebGpuCommand, WebGpuReply, WebGpuReplyBody,
};
use js_engine::{Completion, ExecutionContext};
use wgpu_types::{Features, TextureFormat};

use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::adapter::GpuAdapter;
use crate::webgpu::buffer::GpuBuffer;
use crate::webgpu::canvas::has_current_canvas_texture;
use crate::webgpu::device::GpuDevice;
use crate::webgpu::gpu::Gpu;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::pipeline::{GpuComputePipeline, GpuRenderPipeline};
use crate::webgpu::queue::GpuQueue;
use crate::webgpu::shader_module::GpuShaderModule;

pub(crate) fn trace_id(client: ClientId, id: usize) -> String {
    format!("{}:{id}", client.uuid)
}

/// The content timeline id of the global that owns a WebGPU client.
pub(crate) fn trace_client(client: ClientId) -> String {
    client.uuid.to_string()
}

/// Trace the call that created a promise the ordering constraints cover.
#[track_caller]
pub(crate) fn trace_promise_call(
    ec: &mut dyn ExecutionContext<Types>,
    event: &str,
    client: ClientId,
    request: RequestId,
    device: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, device.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", event, args);
}

/// Trace a GPUAdapter.requestDevice call with the adapter it targets.
#[track_caller]
pub(crate) fn trace_request_device_call(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    request: RequestId,
    device: ObjectId,
    adapter: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, device.0),
        trace_id(client, adapter.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", "RequestDevice", args);
}

/// Trace a GPUBuffer.mapAsync call with the buffer it targets.
#[track_caller]
pub(crate) fn trace_map_async_call(
    ec: &mut dyn ExecutionContext<Types>,
    event: &str,
    client: ClientId,
    request: RequestId,
    device: ObjectId,
    buffer: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, device.0),
        trace_id(client, buffer.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", event, args);
}

/// Trace a getCompilationInfo call with the shader module it targets.
#[track_caller]
pub(crate) fn trace_get_compilation_info_call(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    request: RequestId,
    device: ObjectId,
    module: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, device.0),
        trace_id(client, module.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", "GetCompilationInfo", args);
}

/// Trace an asynchronous pipeline creation call with its pipeline id.
#[track_caller]
pub(crate) fn trace_async_pipeline_call(
    ec: &mut dyn ExecutionContext<Types>,
    event: &str,
    client: ClientId,
    request: RequestId,
    device: ObjectId,
    pipeline: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, device.0),
        trace_id(client, pipeline.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", event, args);
}

/// Trace the content-timeline creation of a script-visible WebGPU object.
#[track_caller]
pub(crate) fn trace_create_object(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    object: ObjectId,
    device: ObjectId,
    kind: &str,
) {
    let args = vec![
        trace_id(client, object.0),
        trace_id(client, device.0),
        String::from(kind),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", "CreateObject", args);
}

/// Trace the content-timeline creation of an async-created pipeline wrapper.
#[track_caller]
pub(crate) fn trace_resolve_object(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    object: ObjectId,
    device: ObjectId,
    kind: &str,
) {
    let args = vec![
        trace_id(client, object.0),
        trace_id(client, device.0),
        String::from(kind),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", "ResolveObject", args);
}

/// Trace an adapter created by the content-timeline resolution steps.
#[track_caller]
pub(crate) fn trace_adapter_created(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    request: RequestId,
    adapter: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, adapter.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", "AdapterCreated", args);
}

/// Trace a device and queue created by the content-timeline resolution steps.
#[track_caller]
pub(crate) fn trace_device_created(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    request: RequestId,
    device: ObjectId,
    queue: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        trace_id(client, device.0),
        trace_id(client, queue.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", "DeviceCreated", args);
}

/// Trace a script-timeline method call with its object-id arguments.
#[track_caller]
pub(crate) fn trace_method_call(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    event: &str,
    objects: Vec<ObjectId>,
) {
    let mut args: Vec<String> = objects
        .into_iter()
        .map(|object| trace_id(client, object.0))
        .collect();
    args.push(trace_client(client));
    log_tla_event(ec, "WebGPU", event, args);
}

/// Trace a script-timeline event with already-rendered trace arguments.
#[track_caller]
pub(crate) fn trace_event(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    event: &str,
    mut args: Vec<String>,
) {
    args.push(trace_client(client));
    log_tla_event(ec, "WebGPU", event, args);
}

/// Trace the settlement of such a promise, where script can observe the order.
#[track_caller]
pub(crate) fn trace_promise_settled(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    request: RequestId,
) {
    log_tla_event(
        ec,
        "WebGPU",
        "Settle",
        vec![trace_id(client, request.0), trace_client(client)],
    );
}

/// Trace a promise call made on `navigator.gpu`, which has no GPUDevice.
pub(crate) fn trace_promise_call_without_device(
    ec: &mut dyn ExecutionContext<Types>,
    event: &str,
    client: ClientId,
    request: RequestId,
    adapter: ObjectId,
) {
    let args = vec![
        trace_id(client, request.0),
        String::from("none"),
        trace_id(client, adapter.0),
        trace_client(client),
    ];
    log_tla_event(ec, "WebGPU", event, args);
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-validate-texture-format-required-features>
pub(crate) fn validate_texture_format_required_features(
    format: TextureFormat,
    features: Features,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    // Step 1: If format requires a feature and device.[[features]] does not contain the feature:
    let required_features = format.required_features();
    if !required_features.is_empty() && !features.contains(required_features) {
        // Step 1.1: Throw a TypeError.
        return Err(ec.new_type_error("texture format requires an unsupported feature"));
    }
    Ok(())
}

pub(crate) fn next_object_id(next: &Rc<Cell<usize>>) -> ObjectId {
    let id = next.get();
    next.set(id + 1);
    ObjectId(id)
}

pub(crate) fn next_request_id(next: &Rc<Cell<usize>>) -> RequestId {
    let id = next.get();
    next.set(id + 1);
    RequestId(id)
}

pub(crate) fn send_call(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    call: Call,
) -> Completion<(), Types> {
    send_call_with_shmem(ec, client, call, HashMap::new())
}

pub(crate) fn send_call_with_shmem(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    call: Call,
    shmem: HashMap<usize, IpcSharedRegion>,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, _ec| {
        let Some(graphics_sender) = global_scope.graphics_sender() else {
            return Ok(());
        };
        let command = GraphicsCommand::WebGpu(WebGpuCommand::Call { client, call });
        let result = if shmem.is_empty() {
            graphics_sender.send(command)
        } else {
            graphics_sender.send_with_shmem_map(command, shmem)
        };
        if let Err(send_error) = result {
            log::error!("failed to send WebGPU command to graphics: {send_error}");
        }
        Ok(())
    })
}

pub(crate) fn add_pending(
    ec: &mut dyn ExecutionContext<Types>,
    pending: WebGpuPending,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, ec| {
        global_scope.add_webgpu_pending(pending, ec);
        Ok(())
    })
}

pub(crate) fn take_pending(
    ec: &mut dyn ExecutionContext<Types>,
    request: RequestId,
) -> Completion<Option<WebGpuPending>, Types> {
    with_global_scope(ec, |global_scope, ec| {
        Ok(global_scope.take_webgpu_pending(request, ec))
    })
}

/// Queue the event-loop task that runs a WebGPU reply.
pub(crate) fn handle_webgpu_reply(
    ec: &mut dyn ExecutionContext<Types>,
    reply: WebGpuReply,
) -> Completion<(), Types> {
    let client = reply.client;
    let body = reply.body;
    with_global_scope(ec, |global_scope, ec| {
        match body {
            WebGpuReplyBody::Adapter { request, adapter } => {
                Gpu::resolve_request_adapter(
                    global_scope,
                    client,
                    request,
                    adapter.map(|reply| *reply),
                    ec,
                )?;
            }
            WebGpuReplyBody::Device {
                request,
                device,
                queue,
                result,
            } => {
                GpuAdapter::resolve_request_device(
                    global_scope,
                    client,
                    request,
                    device,
                    queue,
                    result.map(|limits| *limits),
                    ec,
                )?;
            }
            WebGpuReplyBody::Map { request, result } => {
                GpuBuffer::resolve_map_reply(global_scope, request, result, ec)?;
            }
            WebGpuReplyBody::WorkDone { request } => {
                GpuQueue::resolve_on_submitted_work_done(global_scope, client, request, ec)?;
            }
            WebGpuReplyBody::ErrorScope { request, result } => {
                GpuDevice::resolve_pop_error_scope(global_scope, request, result, ec)?;
            }
            WebGpuReplyBody::UncapturedError { device, error } => {
                GpuDevice::resolve_uncaptured_error(device, error, ec)?;
            }
            WebGpuReplyBody::CompilationInfo { request, messages } => {
                GpuShaderModule::resolve_get_compilation_info(global_scope, request, messages, ec)?;
            }
            WebGpuReplyBody::ComputePipeline { request, result } => {
                GpuComputePipeline::resolve_create_compute_pipeline(
                    global_scope,
                    client,
                    request,
                    result,
                    ec,
                )?;
            }
            WebGpuReplyBody::RenderPipeline { request, result } => {
                GpuRenderPipeline::resolve_create_render_pipeline(
                    global_scope,
                    client,
                    request,
                    result,
                    ec,
                )?;
            }
            WebGpuReplyBody::DeviceLost {
                device,
                reason,
                message,
            } => {
                GpuDevice::resolve_lost_device(global_scope, device, reason, message, ec)?;
            }
        }
        Ok(())
    })
}

pub(crate) fn drain_collected(ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, _ec| {
        let collected = global_scope.take_webgpu_collected();
        if collected.is_empty() {
            return Ok(());
        }
        let Some(client) = global_scope.webgpu_client_id() else {
            return Ok(());
        };
        if let Some(graphics_sender) = global_scope.graphics_sender() {
            let command = GraphicsCommand::WebGpu(WebGpuCommand::ReleaseObjects {
                client,
                objects: collected,
            });
            if let Err(send_error) = graphics_sender.send(command) {
                log::error!("failed to release WebGPU objects: {send_error}");
            }
        }
        Ok(())
    })
}

pub(crate) fn flush_if_needed(ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
    if has_current_canvas_texture(ec) {
        return Ok(());
    }
    with_global_scope(ec, |global_scope, _ec| {
        if !global_scope.take_webgpu_needs_flush() {
            return Ok(());
        }
        let Some(client) = global_scope.webgpu_client_id() else {
            return Ok(());
        };
        if let Some(graphics_sender) = global_scope.graphics_sender() {
            let command = GraphicsCommand::WebGpu(WebGpuCommand::Call {
                client,
                call: Call::Flush,
            });
            if let Err(send_error) = graphics_sender.send(command) {
                log::error!("failed to flush WebGPU work: {send_error}");
            }
        }
        Ok(())
    })
}

/// Send ReleaseClient for this realm's WebGPU client when its document or
/// worker goes away.
pub(crate) fn release_client(ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, _ec| {
        let Some(client) = global_scope.webgpu_client_id() else {
            return Ok(());
        };
        let Some(graphics_sender) = global_scope.graphics_sender() else {
            return Ok(());
        };
        let command = GraphicsCommand::WebGpu(WebGpuCommand::ReleaseClient { client });
        if let Err(send_error) = graphics_sender.send(command) {
            log::error!("failed to release WebGPU client: {send_error}");
        }
        Ok(())
    })
}
