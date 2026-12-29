pub(crate) mod adapter;
pub(crate) mod bind_group;
pub(crate) mod buffer;
pub(crate) mod canvas;
pub(crate) mod command_encoder;
pub(crate) mod common;
pub(crate) mod device;
pub(crate) mod error;
pub(crate) mod gpu;
pub(crate) mod handle;
pub(crate) mod limits;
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

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::adapter::GpuAdapter;
use crate::webgpu::buffer::handle_map_reply;
use crate::webgpu::canvas::has_current_canvas_texture;
use crate::webgpu::device::{GpuDevice, dispatch_uncaptured_error};
use crate::webgpu::gpu::Gpu;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::pipeline::{GpuComputePipeline, GpuRenderPipeline};
use crate::webgpu::queue::GpuQueue;
use crate::webgpu::shader_module::GpuShaderModule;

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
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::Adapter {
                    adapter: adapter_id,
                    next_object,
                    next_request,
                    resolvers,
                    ..
                } = &pending
                else {
                    return Ok(());
                };
                let gpu = Gpu::from_shared(client, Rc::clone(next_object), Rc::clone(next_request));
                gpu.resolve_request_adapter(
                    *adapter_id,
                    adapter.map(|reply| *reply),
                    resolvers.clone(),
                    ec,
                )?;
            }
            WebGpuReplyBody::Device {
                request,
                device,
                queue,
                result,
            } => {
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::Device {
                    adapter_reply,
                    features,
                    label,
                    next_object,
                    next_request,
                    consumed,
                    resolvers,
                    ..
                } = &pending
                else {
                    return Ok(());
                };
                GpuAdapter::resolve_request_device(
                    client,
                    device,
                    queue,
                    Rc::clone(next_object),
                    Rc::clone(next_request),
                    adapter_reply.clone(),
                    *features,
                    label.clone(),
                    Rc::clone(consumed),
                    result.map(|limits| *limits),
                    resolvers.clone(),
                    ec,
                )?;
            }
            WebGpuReplyBody::Map { request, result } => {
                if let Some(pending) = global_scope.take_webgpu_pending(request, ec) {
                    handle_map_reply(&pending, result, ec)?;
                }
            }
            WebGpuReplyBody::WorkDone { request } => {
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::WorkDone { resolvers, .. } = &pending else {
                    return Ok(());
                };
                GpuQueue::resolve_on_submitted_work_done(resolvers.clone(), ec)?;
            }
            WebGpuReplyBody::ErrorScope { request, result } => {
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::ErrorScope { resolvers, .. } = &pending else {
                    return Ok(());
                };
                GpuDevice::resolve_pop_error_scope(result, resolvers.clone(), ec)?;
            }
            WebGpuReplyBody::UncapturedError { device, error } => {
                dispatch_uncaptured_error(device, error, ec)?;
            }
            WebGpuReplyBody::CompilationInfo { request, messages } => {
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::CompilationInfo { resolvers, .. } = &pending else {
                    return Ok(());
                };
                GpuShaderModule::resolve_get_compilation_info(messages, resolvers.clone(), ec)?;
            }
            WebGpuReplyBody::ComputePipeline { request, result } => {
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::ComputePipeline {
                    pipeline,
                    device,
                    label,
                    next_object,
                    resolvers,
                    ..
                } = &pending
                else {
                    return Ok(());
                };
                GpuComputePipeline::resolve_create_compute_pipeline(
                    client,
                    *device,
                    *pipeline,
                    Rc::clone(next_object),
                    label.clone(),
                    result,
                    resolvers.clone(),
                    ec,
                )?;
            }
            WebGpuReplyBody::RenderPipeline { request, result } => {
                let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
                    return Ok(());
                };
                let WebGpuPending::RenderPipeline {
                    pipeline,
                    device,
                    label,
                    next_object,
                    resolvers,
                    ..
                } = &pending
                else {
                    return Ok(());
                };
                GpuRenderPipeline::resolve_create_render_pipeline(
                    client,
                    *device,
                    *pipeline,
                    Rc::clone(next_object),
                    label.clone(),
                    result,
                    resolvers.clone(),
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
