use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};
use wgpu_types::{QuerySetDescriptor, QueryType};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::send_call;
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;

/// <https://www.w3.org/TR/webgpu/#gpuqueryset>
#[gc_struct]
pub(crate) struct GpuQuerySet {
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    #[ignore_trace]
    device: ObjectId,
    #[ignore_trace]
    ty: QueryType,
    #[ignore_trace]
    count: u32,
    #[ignore_trace]
    valid: bool,
    #[ignore_trace]
    destroyed: Rc<Cell<bool>>,
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuQuerySet {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuQuerySet {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        handle: ObjectHandle,
        descriptor: &QuerySetDescriptor<String>,
    ) -> Self {
        Self {
            client,
            handle,
            device,
            ty: descriptor.ty,
            count: descriptor.count,
            valid: descriptor.count <= 4096,
            destroyed: Rc::new(Cell::new(false)),
            label: Rc::new(RefCell::new(descriptor.label.clone())),
        }
    }

    pub(crate) fn device(&self) -> ObjectId {
        self.device
    }

    pub(crate) fn is_valid(&self) -> bool {
        self.valid && !self.destroyed.get()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-type>
    pub(crate) fn ty(&self) -> QueryType {
        // The type attribute getter steps are to return this's [[type]].
        self.ty
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-count>
    pub(crate) fn count(&self) -> u32 {
        // The count attribute getter steps are to return this's [[count]].
        self.count
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // The destroy() method steps are:
        // 1. Issue the following steps on the Device timeline of this: destroy this.
        if self.destroyed.replace(true) {
            return Ok(());
        }
        send_call(
            ec,
            self.client,
            Call::DestroyQuerySet {
                query_set: self.handle.id(),
            },
        )
    }

    pub(crate) fn create(
        client: ClientId,
        device: ObjectId,
        next_object: &Rc<Cell<usize>>,
        descriptor: QuerySetDescriptor<String>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let id = ObjectId(next_object.get());
        next_object.set(id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(id))
        })?;
        send_call(
            ec,
            client,
            Call::CreateQuerySet {
                device,
                query_set: id,
                descriptor: descriptor.clone(),
            },
        )?;
        let query_set = GpuQuerySet::new(client, device, handle, &descriptor);
        create_interface_instance::<Types, GpuQuerySet>(query_set, ec)
    }
}
