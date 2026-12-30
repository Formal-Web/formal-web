use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::{QuerySetDescriptor, QueryType};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::{send_call, trace_create_object, trace_method_call};

/// <https://www.w3.org/TR/webgpu/#gpuqueryset>
#[gc_struct]
pub(crate) struct GpuQuerySet {
    /// The WebGPU client this query set belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// The IPC handle for the backend query set object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-type>
    #[ignore_trace]
    ty: QueryType,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-count>
    #[ignore_trace]
    count: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroyed-slot>
    #[ignore_trace]
    destroyed: Rc<Cell<bool>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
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
        handle: ObjectHandle,
        descriptor: &QuerySetDescriptor<String>,
    ) -> Self {
        Self {
            client,
            handle,
            ty: descriptor.ty,
            count: descriptor.count,
            destroyed: Rc::new(Cell::new(false)),
            label: Rc::new(RefCell::new(descriptor.label.clone())),
        }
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
        // Step 1 (Content timeline): Issue the subsequent steps on the device timeline.
        // Step 1 (Device timeline): Set this.[[destroyed]] to true.
        // Note: the local mirror is set before the call; the graphics process
        // destroys the wgpu query set in handle_call.
        if self.destroyed.replace(true) {
            return Ok(());
        }
        let query_set = self.handle.id();
        trace_method_call(ec, self.client, "QuerySetDestroyCall", vec![query_set]);
        send_call(ec, self.client, Call::DestroyQuerySet { query_set })
    }

    pub(crate) fn create(
        client: ClientId,
        device: ObjectId,
        next_object: &Rc<Cell<usize>>,
        descriptor: QuerySetDescriptor<String>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuQuerySet, Types> {
        let id = ObjectId(next_object.get());
        next_object.set(id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(id))
        })?;
        trace_create_object(ec, client, id, device, "querySet");
        send_call(
            ec,
            client,
            Call::CreateQuerySet {
                device,
                query_set: id,
                descriptor: descriptor.clone(),
            },
        )?;
        Ok(GpuQuerySet::new(client, handle, &descriptor))
    }
}
