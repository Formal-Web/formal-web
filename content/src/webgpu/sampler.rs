use std::cell::RefCell;
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};
use wgpu_types::SamplerDescriptor;

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::send_call;
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;

/// <https://www.w3.org/TR/webgpu/#gpusampler>
#[gc_struct]
pub(crate) struct GpuSampler {
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    ) -> Completion<JsObject, Types> {
        let sampler_id = ObjectId(next_object.get());
        next_object.set(sampler_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(sampler_id))
        })?;
        send_call(
            ec,
            client,
            Call::CreateSampler {
                device,
                sampler: sampler_id,
                descriptor: descriptor.clone(),
            },
        )?;
        let sampler = GpuSampler {
            handle,
            label: Rc::new(RefCell::new(descriptor.label)),
        };
        create_interface_instance::<Types, GpuSampler>(sampler, ec)
    }
}
