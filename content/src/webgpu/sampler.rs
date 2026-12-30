use std::cell::RefCell;
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::SamplerDescriptor;

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::{send_call, trace_create_object};

/// <https://www.w3.org/TR/webgpu/#gpusampler>
#[gc_struct]
pub(crate) struct GpuSampler {
    /// The IPC handle for the backend sampler object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuSampler {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuSampler {
    pub(crate) fn create(
        client: ClientId,
        device: ObjectId,
        next_object: &Rc<std::cell::Cell<usize>>,
        descriptor: SamplerDescriptor<String>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuSampler, Types> {
        let sampler_id = ObjectId(next_object.get());
        next_object.set(sampler_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(sampler_id))
        })?;
        trace_create_object(ec, client, sampler_id, device, "sampler");
        send_call(
            ec,
            client,
            Call::CreateSampler {
                device,
                sampler: sampler_id,
                descriptor: descriptor.clone(),
            },
        )?;
        Ok(GpuSampler {
            handle,
            label: Rc::new(RefCell::new(descriptor.label)),
        })
    }
}
