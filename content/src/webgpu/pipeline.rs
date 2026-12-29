use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    Call, ClientId, ComputePipelineResult, GpuErrorData, GpuErrorKind, ObjectId,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes, PromiseResolvers};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::error::{GpuPipelineError, abort_error};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::send_call;
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;

/// <https://www.w3.org/TR/webgpu/#gpubindgrouplayout>
#[gc_struct]
pub(crate) struct GpuBindGroupLayout {
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) device: ObjectId,
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    pub(crate) fn get_bind_group_layout(
        &self,
        index: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let layout = ObjectId(self.next_object.get());
        self.next_object.set(layout.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout))
        })?;
        send_call(
            ec,
            self.client,
            Call::GetBindGroupLayout {
                device: self.device,
                pipeline: self.handle.id(),
                layout,
                index,
            },
        )?;
        let layout = GpuBindGroupLayout::new(handle);
        create_interface_instance::<Types, GpuBindGroupLayout>(layout, ec)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucomputepipeline>
#[gc_struct]
pub(crate) struct GpuComputePipeline {
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) device: ObjectId,
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    pub(crate) fn get_bind_group_layout(
        &self,
        index: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let layout = ObjectId(self.next_object.get());
        self.next_object.set(layout.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout))
        })?;
        send_call(
            ec,
            self.client,
            Call::GetBindGroupLayout {
                device: self.device,
                pipeline: self.handle.id(),
                layout,
                index,
            },
        )?;
        let layout = GpuBindGroupLayout::new(handle);
        create_interface_instance::<Types, GpuBindGroupLayout>(layout, ec)
    }
}

fn pipeline_error_from_data(
    error: GpuErrorData,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsObject, Types> {
    let reason = if error.kind == GpuErrorKind::Validation {
        String::from("validation")
    } else {
        String::from("internal")
    };
    create_interface_instance::<Types, GpuPipelineError>(
        GpuPipelineError::new(error.message, reason),
        ec,
    )
}

impl GpuComputePipeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_create_compute_pipeline(
        client: ClientId,
        device: ObjectId,
        pipeline: ObjectId,
        next_object: Rc<Cell<usize>>,
        label: String,
        result: ComputePipelineResult,
        resolvers: PromiseResolvers<Types>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Content timeline resolution steps:
        // Resolve promise with a new GPUComputePipeline.
        // Or reject promise with a GPUPipelineError with reason "validation" /
        // reason "internal"; when the device is lost, reject with AbortError.
        match result {
            ComputePipelineResult::Created => {
                let handle = with_global_scope(ec, |global_scope, _ec| {
                    Ok(global_scope.webgpu_object_handle(pipeline))
                })?;
                let domain = GpuComputePipeline::new(client, device, next_object, handle, label);
                let object = create_interface_instance::<Types, GpuComputePipeline>(domain, ec)?;
                resolvers
                    .resolve(Types::value_from_object(object), ec)
                    .map(|_| ())
            }
            ComputePipelineResult::ValidationError(error) => {
                let object = pipeline_error_from_data(error, ec)?;
                resolvers
                    .reject(Types::value_from_object(object), ec)
                    .map(|_| ())
            }
            ComputePipelineResult::Lost => {
                let reason = abort_error(ec);
                resolvers.reject(reason, ec).map(|_| ())
            }
        }
    }
}

impl GpuRenderPipeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_create_render_pipeline(
        client: ClientId,
        device: ObjectId,
        pipeline: ObjectId,
        next_object: Rc<Cell<usize>>,
        label: String,
        result: ComputePipelineResult,
        resolvers: PromiseResolvers<Types>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Content timeline resolution steps:
        // Resolve promise with a new GPURenderPipeline.
        // Or reject promise with a GPUPipelineError with reason "validation" /
        // reason "internal"; when the device is lost, reject with AbortError.
        match result {
            ComputePipelineResult::Created => {
                let handle = with_global_scope(ec, |global_scope, _ec| {
                    Ok(global_scope.webgpu_object_handle(pipeline))
                })?;
                let domain = GpuRenderPipeline::new(client, device, next_object, handle, label);
                let object = create_interface_instance::<Types, GpuRenderPipeline>(domain, ec)?;
                resolvers
                    .resolve(Types::value_from_object(object), ec)
                    .map(|_| ())
            }
            ComputePipelineResult::ValidationError(error) => {
                let object = pipeline_error_from_data(error, ec)?;
                resolvers
                    .reject(Types::value_from_object(object), ec)
                    .map(|_| ())
            }
            ComputePipelineResult::Lost => {
                let reason = abort_error(ec);
                resolvers.reject(reason, ec).map(|_| ())
            }
        }
    }
}
