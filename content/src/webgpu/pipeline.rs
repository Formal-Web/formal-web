use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    ClientId, ComputePipelineResult, DeviceTimeline, GpuErrorData, GpuErrorKind, ObjectId,
    RequestId,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::error::GpuPipelineError;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{send_call, trace_client, trace_id};
use crate::webidl::bindings::create_interface_value;

type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpubindgrouplayout>
#[gc_struct]
pub(crate) struct GpuBindGroupLayout {
    /// The IPC handle for the backend bind group layout object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuBindGroupLayout {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuBindGroupLayout {
    pub(crate) fn new(handle: ObjectHandle) -> Self {
        Self {
            handle,
            label: Rc::new(RefCell::new(String::new())),
        }
    }

    pub(crate) fn with_label(handle: ObjectHandle, label: String) -> Self {
        Self {
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gpupipelinelayout>
#[gc_struct]
pub(crate) struct GpuPipelineLayout {
    /// The IPC handle for the backend pipeline layout object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuPipelineLayout {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuPipelineLayout {
    pub(crate) fn new(handle: ObjectHandle, label: String) -> Self {
        Self {
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gpurenderpipeline>
#[gc_struct]
pub(crate) struct GpuRenderPipeline {
    /// The WebGPU client this pipeline belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// The allocator for object ids created through this pipeline.
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The IPC handle for the backend render pipeline object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuRenderPipeline {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuRenderPipeline {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        next_object: Rc<Cell<usize>>,
        handle: ObjectHandle,
        label: String,
    ) -> Self {
        Self {
            client,
            device,
            next_object,
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinebase-getbindgrouplayout>
    /// Content timeline steps:
    pub(crate) fn get_bind_group_layout(
        &self,
        index: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuBindGroupLayout, Types> {
        // Step 1: Let layout be a new GPUBindGroupLayout object.
        let layout = ObjectId(self.next_object.get());
        self.next_object.set(layout.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout))
        })?;
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-3 run in graphics
        // handle_get_bind_group_layout.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, layout.0),
                trace_id(self.client, self.device.0),
                String::from("bindGroupLayout"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::GetBindGroupLayoutInitialisationSteps {
                device: self.device,
                pipeline: self.handle.id(),
                layout,
                index,
            },
        )?;
        // Step 3: Return layout.
        Ok(GpuBindGroupLayout::new(handle))
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucomputepipeline>
#[gc_struct]
pub(crate) struct GpuComputePipeline {
    /// The WebGPU client this pipeline belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// The allocator for object ids created through this pipeline.
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The IPC handle for the backend compute pipeline object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuComputePipeline {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuComputePipeline {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        next_object: Rc<Cell<usize>>,
        handle: ObjectHandle,
        label: String,
    ) -> Self {
        Self {
            client,
            device,
            next_object,
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelinebase-getbindgrouplayout>
    /// Content timeline steps:
    pub(crate) fn get_bind_group_layout(
        &self,
        index: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuBindGroupLayout, Types> {
        // Step 1: Let layout be a new GPUBindGroupLayout object.
        let layout = ObjectId(self.next_object.get());
        self.next_object.set(layout.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout))
        })?;
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-3 run in graphics
        // handle_get_bind_group_layout.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, layout.0),
                trace_id(self.client, self.device.0),
                String::from("bindGroupLayout"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::GetBindGroupLayoutInitialisationSteps {
                device: self.device,
                pipeline: self.handle.id(),
                layout,
                index,
            },
        )?;
        // Step 3: Return layout.
        Ok(GpuBindGroupLayout::new(handle))
    }
}

fn pipeline_error_from_data(
    error: GpuErrorData,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let reason = if error.kind == GpuErrorKind::Validation {
        String::from("validation")
    } else {
        String::from("internal")
    };
    create_interface_value::<Types, GpuPipelineError>(
        GpuPipelineError::new(error.message, reason),
        ec,
    )
}

impl GpuComputePipeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
    /// Content timeline steps:
    pub(crate) fn resolve_create_compute_pipeline(
        global_scope: &GlobalScope,
        client: ClientId,
        request: RequestId,
        result: ComputePipelineResult,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let pending = global_scope.take_webgpu_pending_required(
            request,
            ec,
            "GPUDevice.createComputePipelineAsync",
        );
        let WebGpuPending::ComputePipeline {
            pipeline,
            device,
            label,
            next_object,
            resolvers,
            ..
        } = &pending
        else {
            panic!(
                "WebGPU createComputePipelineAsync reply for request {} matched a different pending variant",
                request.0
            );
        };
        let pipeline = *pipeline;
        let device = *device;
        // Note: These are the content timeline steps issued by the subsequent Device timeline steps that step 3 of GPUDevice.createComputePipelineAsync listens for; the call-time content timeline steps ran in create_compute_pipeline_async.
        match result {
            ComputePipelineResult::Created | ComputePipelineResult::Lost => {
                // Step 1.1.1: Resolve promise with pipeline.
                let handle = with_global_scope(ec, |global_scope, _ec| {
                    Ok(global_scope.webgpu_object_handle(pipeline))
                })?;
                let domain = GpuComputePipeline::new(
                    client,
                    device,
                    next_object.clone(),
                    handle,
                    label.clone(),
                );
                let object = create_interface_value::<Types, GpuComputePipeline>(domain, ec)?;
                log_tla_event(
                    ec,
                    "WebGPU",
                    "ResolveObject",
                    vec![
                        trace_id(client, pipeline.0),
                        trace_id(client, device.0),
                        String::from("computePipeline"),
                        trace_client(client),
                    ],
                );
                resolvers.resolve(object, ec).map(|_| ())
            }
            ComputePipelineResult::ValidationError(error) => {
                // Step 2.1: Reject promise with a GPUPipelineError with reason "internal".
                // Step 3.1: Reject promise with a GPUPipelineError with reason "validation".
                // Note: the error kind selects the reason in pipeline_error_from_data.
                log_tla_event(
                    ec,
                    "WebGPU",
                    "Settle",
                    vec![
                        trace_id(client, request.0),
                        String::from("rejected"),
                        trace_client(client),
                    ],
                );
                let object = pipeline_error_from_data(error, ec)?;
                resolvers.reject(object, ec).map(|_| ())
            }
        }
    }
}

impl GpuRenderPipeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
    /// Content timeline steps:
    pub(crate) fn resolve_create_render_pipeline(
        global_scope: &GlobalScope,
        client: ClientId,
        request: RequestId,
        result: ComputePipelineResult,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let pending = global_scope.take_webgpu_pending_required(
            request,
            ec,
            "GPUDevice.createRenderPipelineAsync",
        );
        let WebGpuPending::RenderPipeline {
            pipeline,
            device,
            label,
            next_object,
            resolvers,
            ..
        } = &pending
        else {
            panic!(
                "WebGPU createRenderPipelineAsync reply for request {} matched a different pending variant",
                request.0
            );
        };
        let pipeline = *pipeline;
        let device = *device;
        // Note: These are the content timeline steps issued by the subsequent Device timeline steps that step 3 of GPUDevice.createRenderPipelineAsync listens for; the call-time content timeline steps ran in create_render_pipeline_async.
        match result {
            ComputePipelineResult::Created | ComputePipelineResult::Lost => {
                // Step 1.1.1: Resolve promise with pipeline.
                let handle = with_global_scope(ec, |global_scope, _ec| {
                    Ok(global_scope.webgpu_object_handle(pipeline))
                })?;
                let domain = GpuRenderPipeline::new(
                    client,
                    device,
                    next_object.clone(),
                    handle,
                    label.clone(),
                );
                let object = create_interface_value::<Types, GpuRenderPipeline>(domain, ec)?;
                log_tla_event(
                    ec,
                    "WebGPU",
                    "ResolveObject",
                    vec![
                        trace_id(client, pipeline.0),
                        trace_id(client, device.0),
                        String::from("renderPipeline"),
                        trace_client(client),
                    ],
                );
                resolvers.resolve(object, ec).map(|_| ())
            }
            ComputePipelineResult::ValidationError(error) => {
                // Step 2.1: Reject promise with a GPUPipelineError with reason "internal".
                // Step 3.1: Reject promise with a GPUPipelineError with reason "validation".
                // Note: the error kind selects the reason in pipeline_error_from_data.
                log_tla_event(
                    ec,
                    "WebGPU",
                    "Settle",
                    vec![
                        trace_id(client, request.0),
                        String::from("rejected"),
                        trace_client(client),
                    ],
                );
                let object = pipeline_error_from_data(error, ec)?;
                resolvers.reject(object, ec).map(|_| ())
            }
        }
    }
}
