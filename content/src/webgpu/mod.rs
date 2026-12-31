pub(crate) mod adapter;
pub(crate) mod bind_group;
pub(crate) mod buffer;
pub(crate) mod canvas;
pub(crate) mod colors_and_vectors;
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
    ClientId, ContentTimelineSteps, DeviceTimeline, ObjectId, RequestId, WebGpuCommand,
};
use js_engine::{Completion, ExecutionContext};
use wgpu_types::{Features, TextureFormat};

use crate::html::GlobalScope;
use crate::html::event_loop::Task;
use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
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

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-validate-texture-format-required-features>
/// Content timeline steps:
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
    call: DeviceTimeline,
) -> Completion<(), Types> {
    send_call_with_shmem(ec, client, call, HashMap::new())
}

pub(crate) fn send_call_with_shmem(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    call: DeviceTimeline,
    shmem: HashMap<usize, IpcSharedRegion>,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, _ec| {
        let graphics_sender = global_scope
            .graphics_sender()
            .expect("WebGPU command requires a graphics sender");
        let command = GraphicsCommand::WebGpu(WebGpuCommand::DeviceTimeline {
            client,
            steps: call,
        });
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

fn queue_webgpu_task(global_scope: &GlobalScope, task: Task) -> Result<(), String> {
    global_scope.task_sources()?.task_queue().queue_a_task(task);
    Ok(())
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-queue-a-global-task-for-gpudevice>
/// Content timeline steps:
pub(crate) fn queue_a_global_task_for_gpudevice(
    ec: &mut dyn ExecutionContext<Types>,
    device: ObjectId,
    steps: ContentTimelineSteps,
) -> Completion<(), Types> {
    // Step 1: Queue a global task on the WebGPU task source, with the global object that was used to create device, and the steps steps.
    // Note: The caller runs in the realm of the global object that was used
    // to create device, and the task is queued on that realm's event loop; the
    // TaskQueue shares one channel across task sources, so the WebGPU task
    // source is the variant queued here.
    with_global_scope(ec, |global_scope, ec| {
        assert!(
            global_scope.webgpu_device(device, ec).is_some(),
            "WebGPU device {} is not registered in its creation global object",
            device.0
        );
        let client = global_scope
            .webgpu_client_id()
            .expect("WebGPU device's global object has a client id");
        queue_webgpu_task(
            global_scope,
            Task::RunWebGpuContentTimeline {
                client,
                device: Some(device),
                steps,
            },
        )
        .map_err(|error| ec.new_type_error(&error))
    })
}

/// Queue content timeline steps of a graphics reply on the realm that captured
/// the content timeline for GPU.requestAdapter or GPUAdapter.requestDevice.
pub(crate) fn queue_content_timeline_steps(
    ec: &mut dyn ExecutionContext<Types>,
    client: ClientId,
    steps: ContentTimelineSteps,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, ec| {
        assert_eq!(
            global_scope.webgpu_client_id(),
            Some(client),
            "WebGPU content timeline steps target a different client"
        );
        queue_webgpu_task(
            global_scope,
            Task::RunWebGpuContentTimeline {
                client,
                device: None,
                steps,
            },
        )
        .map_err(|error| ec.new_type_error(&error))
    })
}

/// Run a WebGPU content-timeline task's steps in the task's realm.
pub(crate) fn run_content_timeline_steps(
    ec: &mut dyn ExecutionContext<Types>,
    steps: ContentTimelineSteps,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, ec| {
        let client = global_scope
            .webgpu_client_id()
            .expect("WebGPU content timeline steps require a client id");
        match steps {
            ContentTimelineSteps::Adapter { request, adapter } => {
                Gpu::resolve_request_adapter(
                    global_scope,
                    client,
                    request,
                    adapter.map(|reply| *reply),
                    ec,
                )?;
            }
            ContentTimelineSteps::Device {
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
            ContentTimelineSteps::Map { request, result } => {
                GpuBuffer::resolve_map_reply(global_scope, request, result, ec)?;
            }
            ContentTimelineSteps::WorkDone { request } => {
                GpuQueue::resolve_on_submitted_work_done(global_scope, client, request, ec)?;
            }
            ContentTimelineSteps::ErrorScope { request, result } => {
                GpuDevice::resolve_pop_error_scope(global_scope, request, result, ec)?;
            }
            ContentTimelineSteps::UncapturedError { device, error } => {
                GpuDevice::resolve_uncaptured_error(device, error, ec)?;
            }
            ContentTimelineSteps::CompilationInfo { request, messages } => {
                GpuShaderModule::resolve_get_compilation_info(global_scope, request, messages, ec)?;
            }
            ContentTimelineSteps::ComputePipeline { request, result } => {
                GpuComputePipeline::resolve_create_compute_pipeline(
                    global_scope,
                    client,
                    request,
                    result,
                    ec,
                )?;
            }
            ContentTimelineSteps::RenderPipeline { request, result } => {
                GpuRenderPipeline::resolve_create_render_pipeline(
                    global_scope,
                    client,
                    request,
                    result,
                    ec,
                )?;
            }
            ContentTimelineSteps::DeviceLost {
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
        let client = global_scope
            .webgpu_client_id()
            .expect("collected WebGPU objects require a client id");
        let graphics_sender = global_scope
            .graphics_sender()
            .expect("releasing WebGPU objects requires a graphics sender");
        let command = GraphicsCommand::WebGpu(WebGpuCommand::ReleaseObjects {
            client,
            objects: collected,
        });
        if let Err(send_error) = graphics_sender.send(command) {
            log::error!("failed to release WebGPU objects: {send_error}");
        }
        Ok(())
    })
}

pub(crate) fn submit_queues_if_needed(
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    if has_current_canvas_texture(ec)? {
        return Ok(());
    }
    with_global_scope(ec, |global_scope, _ec| {
        if !global_scope.take_webgpu_needs_submit_queues() {
            return Ok(());
        }
        let client = global_scope
            .webgpu_client_id()
            .expect("WebGPU queue submission requires a client id");
        let graphics_sender = global_scope
            .graphics_sender()
            .expect("WebGPU queue submission requires a graphics sender");
        let command = GraphicsCommand::WebGpu(WebGpuCommand::DeviceTimeline {
            client,
            steps: DeviceTimeline::SubmitQueues,
        });
        if let Err(send_error) = graphics_sender.send(command) {
            log::error!("failed to submit WebGPU queues: {send_error}");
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
