use std::cell::RefCell;
use std::rc::Rc;

use ipc_messages::webgpu::{ClientId, DeviceTimeline, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::SamplerDescriptor;

use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::{send_call, trace_client, trace_id};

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
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(client, sampler_id.0),
                trace_id(client, device.0),
                String::from("sampler"),
                String::from("false"),
                trace_client(client),
            ],
        );
        send_call(
            ec,
            client,
            DeviceTimeline::CreateSamplerInitialisationSteps {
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
