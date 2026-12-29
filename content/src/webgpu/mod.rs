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
    Call, ClientId, DeviceLostReason, DeviceRequestError, ErrorScopeResult, ObjectId, RequestId,
    WebGpuCommand, WebGpuReply, WebGpuReplyBody,
};
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::adapter::GpuAdapter;
use crate::webgpu::error::create_gpu_error_object;
use crate::webgpu::pending::WebGpuPending;

type JsObject = <Types as JsTypes>::JsObject;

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
                let Some(WebGpuPending::Adapter {
                    adapter: adapter_id,
                    next_object,
                    next_request,
                    resolvers,
                    ..
                }) = global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                let value = if let Some(reply) = adapter {
                    let adapter =
                        GpuAdapter::new(client, adapter_id, next_object, next_request, *reply, ec);
                    let object = crate::webidl::bindings::create_interface_instance::<
                        Types,
                        GpuAdapter,
                    >(adapter, ec)?;
                    Types::value_from_object(object)
                } else {
                    ec.value_null()
                };
                resolvers.resolve(value, ec)?;
            }
            WebGpuReplyBody::Device {
                request,
                device,
                queue,
                result,
            } => {
                let Some(WebGpuPending::Device {
                    adapter_reply,
                    features,
                    label,
                    next_object,
                    next_request,
                    consumed,
                    resolvers,
                    ..
                }) = global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                match result {
                    Ok(limits) => {
                        consumed.set(true);
                        let handle = global_scope.webgpu_object_handle(device);
                        let domain = crate::webgpu::device::GpuDevice::create(
                            client,
                            device,
                            queue,
                            next_object,
                            next_request,
                            adapter_reply,
                            *limits,
                            features,
                            label,
                            handle,
                            ec,
                        )?;
                        let object = create_gpu_device_object(domain, ec)?;
                        crate::webgpu::device::register_device_object(object.clone(), device, ec)?;
                        resolvers.resolve(Types::value_from_object(object), ec)?;
                    }
                    Err(DeviceRequestError::TypeError(message)) => {
                        let reason = ec.new_type_error(&message);
                        resolvers.reject(reason, ec)?;
                    }
                    Err(DeviceRequestError::OperationError(message)) => {
                        let reason = crate::webidl::dom_exception::dom_exception_named_value(
                            "OperationError",
                            &message,
                            ec,
                        );
                        resolvers.reject(reason, ec)?;
                    }
                }
            }
            WebGpuReplyBody::Map { request, result } => {
                if let Some(pending) = global_scope.take_webgpu_pending(request, ec) {
                    crate::webgpu::buffer::handle_map_reply(pending, result, ec)?;
                }
            }
            WebGpuReplyBody::WorkDone { request } => {
                let Some(WebGpuPending::WorkDone { resolvers, .. }) =
                    global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                resolvers.resolve(ec.value_undefined(), ec)?;
            }
            WebGpuReplyBody::ErrorScope { request, result } => {
                let Some(WebGpuPending::ErrorScope { resolvers, .. }) =
                    global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                match result {
                    ErrorScopeResult::Error(Some(data)) => {
                        let error_object = create_gpu_error_object(&data, ec)?;
                        resolvers.resolve(Types::value_from_object(error_object), ec)?;
                    }
                    ErrorScopeResult::Error(None) => {
                        resolvers.resolve(ec.value_null(), ec)?;
                    }
                    ErrorScopeResult::OperationError => {
                        let reason = crate::webidl::dom_exception::dom_exception_named_value(
                            "OperationError",
                            "",
                            ec,
                        );
                        resolvers.reject(reason, ec)?;
                    }
                }
            }
            WebGpuReplyBody::UncapturedError { device, error } => {
                crate::webgpu::device::dispatch_uncaptured_error(device, error, ec)?;
            }
            WebGpuReplyBody::CompilationInfo { request, messages } => {
                let Some(WebGpuPending::CompilationInfo { resolvers, .. }) =
                    global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                let info =
                    crate::webgpu::shader_module::create_compilation_info_object(messages, ec)?;
                resolvers.resolve(Types::value_from_object(info), ec)?;
            }
            WebGpuReplyBody::ComputePipeline { request, result } => {
                let Some(WebGpuPending::ComputePipeline {
                    pipeline,
                    device,
                    label,
                    next_object,
                    resolvers,
                    ..
                }) = global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                match result {
                    ipc_messages::webgpu::ComputePipelineResult::Created => {
                        let handle = global_scope.webgpu_object_handle(pipeline);
                        let domain = crate::webgpu::pipeline::GpuComputePipeline::new(
                            client,
                            device,
                            next_object,
                            handle,
                            label,
                        );
                        let object = crate::webidl::bindings::create_interface_instance::<
                            Types,
                            crate::webgpu::pipeline::GpuComputePipeline,
                        >(domain, ec)?;
                        resolvers.resolve(Types::value_from_object(object), ec)?;
                    }
                    ipc_messages::webgpu::ComputePipelineResult::ValidationError(error) => {
                        let reason = if error.kind == ipc_messages::webgpu::GpuErrorKind::Validation
                        {
                            String::from("validation")
                        } else {
                            String::from("internal")
                        };
                        let pipeline_error = crate::webidl::bindings::create_interface_instance::<
                            Types,
                            crate::webgpu::error::GpuPipelineError,
                        >(
                            crate::webgpu::error::GpuPipelineError::new(error.message, reason),
                            ec,
                        )?;
                        resolvers.reject(Types::value_from_object(pipeline_error), ec)?;
                    }
                    ipc_messages::webgpu::ComputePipelineResult::Lost => {
                        let reason = crate::webgpu::error::abort_error(ec);
                        resolvers.reject(reason, ec)?;
                    }
                }
            }
            WebGpuReplyBody::DeviceLost {
                device,
                reason,
                message,
            } => {
                settle_lost_device_replies(global_scope, device, reason, message, ec)?;
            }
            WebGpuReplyBody::RenderPipeline { request, result } => {
                let Some(WebGpuPending::RenderPipeline {
                    pipeline,
                    device,
                    label,
                    next_object,
                    resolvers,
                    ..
                }) = global_scope.take_webgpu_pending(request, ec)
                else {
                    return Ok(());
                };
                match result {
                    ipc_messages::webgpu::RenderPipelineResult::Created => {
                        let handle = global_scope.webgpu_object_handle(pipeline);
                        let domain = crate::webgpu::pipeline::GpuRenderPipeline::new(
                            client,
                            device,
                            next_object,
                            handle,
                            label,
                        );
                        let object = crate::webidl::bindings::create_interface_instance::<
                            Types,
                            crate::webgpu::pipeline::GpuRenderPipeline,
                        >(domain, ec)?;
                        resolvers.resolve(Types::value_from_object(object), ec)?;
                    }
                    ipc_messages::webgpu::RenderPipelineResult::ValidationError(error) => {
                        let reason = if error.kind == ipc_messages::webgpu::GpuErrorKind::Validation
                        {
                            String::from("validation")
                        } else {
                            String::from("internal")
                        };
                        let pipeline_error = crate::webidl::bindings::create_interface_instance::<
                            Types,
                            crate::webgpu::error::GpuPipelineError,
                        >(
                            crate::webgpu::error::GpuPipelineError::new(error.message, reason),
                            ec,
                        )?;
                        resolvers.reject(Types::value_from_object(pipeline_error), ec)?;
                    }
                    ipc_messages::webgpu::RenderPipelineResult::Lost => {
                        let reason = crate::webgpu::error::abort_error(ec);
                        resolvers.reject(reason, ec)?;
                    }
                }
            }
        }
        Ok(())
    })
}

fn create_gpu_device_object(
    domain: crate::webgpu::device::GpuDevice,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsObject, Types> {
    crate::webidl::bindings::create_interface_instance::<Types, crate::webgpu::device::GpuDevice>(
        domain, ec,
    )
}

/// Settle all pending promises for a device when it is lost.
pub(crate) fn settle_lost_device_replies(
    global_scope: &GlobalScope,
    device: ObjectId,
    reason: DeviceLostReason,
    message: String,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    let pending = global_scope.take_webgpu_pending_for_device(device, ec);
    for entry in pending {
        match entry {
            WebGpuPending::Map {
                state,
                resolvers,
                request,
                ..
            } => {
                let current = {
                    let state = state.borrow();
                    state.pending_map == Some(request)
                };
                if current {
                    let mut state = state.borrow_mut();
                    state.pending_map = None;
                    state.map_state = crate::webgpu::buffer::MapState::Unmapped;
                    state.mapping = None;
                }
                let abort = crate::webgpu::error::abort_error(ec);
                resolvers.reject(abort, ec)?;
            }
            WebGpuPending::WorkDone { resolvers, .. } => {
                resolvers.resolve(ec.value_undefined(), ec)?;
            }
            WebGpuPending::ErrorScope { resolvers, .. } => {
                resolvers.resolve(ec.value_null(), ec)?;
            }
            WebGpuPending::ComputePipeline { resolvers, .. }
            | WebGpuPending::RenderPipeline { resolvers, .. } => {
                let abort = crate::webgpu::error::abort_error(ec);
                resolvers.reject(abort, ec)?;
            }
            WebGpuPending::Adapter { .. }
            | WebGpuPending::Device { .. }
            | WebGpuPending::CompilationInfo { .. } => {}
        }
    }
    if let Some(device_domain) = crate::webgpu::device::device_platform_object(ec, device)
        && let Some(resolvers) = device_domain.take_lost_resolvers(ec)
    {
        let intrinsics = ec.realm_intrinsics(&ec.current_realm());
        let object = ec.create_plain_object(Some(&intrinsics.object_prototype));
        let reason_string = match reason {
            DeviceLostReason::Destroyed => "destroyed",
            DeviceLostReason::Unknown => "unknown",
        };
        let reason_key = ec.property_key_from_str("reason");
        let reason_value = ec.value_from_string(ec.js_string_from_str(reason_string));
        ec.create_data_property(object.clone(), reason_key, reason_value)?;
        let message_key = ec.property_key_from_str("message");
        let message_value = ec.value_from_string(ec.js_string_from_str(&message));
        ec.create_data_property(object.clone(), message_key, message_value)?;
        resolvers.resolve(Types::value_from_object(object), ec)?;
    }
    Ok(())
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
    if crate::webgpu::canvas::has_current_canvas_texture(ec) {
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
