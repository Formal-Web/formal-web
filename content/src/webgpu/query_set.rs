use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{ClientId, DeviceTimeline, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::{QuerySetDescriptor, QueryType};

use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::{send_call, trace_client, trace_id};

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
    /// Content timeline steps:
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the device timeline.
        // Note: the local mirror is set before the call; the device-timeline
        // step runs in graphics handle_call.
        if self.destroyed.replace(true) {
            return Ok(());
        }
        let query_set = self.handle.id();
        log_tla_event(
            ec,
            "WebGPU",
            "QuerySetDestroyCall",
            vec![
                trace_id(self.client, query_set.0),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::QuerySetDestroySubsequentSteps { query_set },
        )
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
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(client, id.0),
                trace_id(client, device.0),
                String::from("querySet"),
                String::from("false"),
                trace_client(client),
            ],
        );
        send_call(
            ec,
            client,
            DeviceTimeline::CreateQuerySetInitialisationSteps {
                device,
                query_set: id,
                descriptor: descriptor.clone(),
            },
        )?;
        Ok(GpuQuerySet::new(client, handle, &descriptor))
    }
}
