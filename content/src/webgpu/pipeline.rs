use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::send_call;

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
        crate::webidl::bindings::create_interface_instance::<Types, GpuBindGroupLayout>(layout, ec)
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
        crate::webidl::bindings::create_interface_instance::<Types, GpuBindGroupLayout>(layout, ec)
    }
}
