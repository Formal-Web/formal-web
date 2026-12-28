use std::cell::Cell;
use std::rc::Rc;

use ipc_messages::webgpu::{
    AdapterInfoData, AdapterReply, Call, ClientId, DeviceDescriptor, ObjectId, RequestId,
};
use js_engine::gc::{GcCell, gc_cell_new};
use js_engine::{Completion, ExecutionContext, JsTypes, gc_struct};
use wgpu_types::{Features, Limits};

use crate::js::Types;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{add_pending, next_object_id, send_call};
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;
type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpusupportedfeatures>
#[gc_struct]
pub(crate) struct GpuSupportedFeatures {
    values: Vec<String>,
}

impl GpuSupportedFeatures {
    pub(crate) fn new(features: Features) -> Self {
        let mut values = vec![String::from("core-features-and-limits")];
        values.extend(ipc_messages::webgpu::feature_names(features));
        Self { values }
    }

    pub(crate) fn values(&self) -> Vec<String> {
        self.values.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedfeatures-size>
    pub(crate) fn size(&self) -> usize {
        self.values.len()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedfeatures-has>
    pub(crate) fn has(&self, value: String) -> bool {
        self.values.contains(&value)
    }
}

/// <https://www.w3.org/TR/webgpu/#wgsl-language-features>
#[gc_struct]
pub(crate) struct WgslLanguageFeatures {
    values: Vec<String>,
}

impl WgslLanguageFeatures {
    pub(crate) fn new() -> Self {
        Self { values: Vec::new() }
    }

    pub(crate) fn values(&self) -> Vec<String> {
        self.values.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-wgsllanguagefeatures-size>
    pub(crate) fn size(&self) -> usize {
        self.values.len()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-wgsllanguagefeatures-has>
    pub(crate) fn has(&self, value: String) -> bool {
        self.values.contains(&value)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpusupportedlimits>
#[gc_struct]
pub(crate) struct GpuSupportedLimits {
    #[ignore_trace]
    limits: Limits,
}

impl GpuSupportedLimits {
    pub(crate) fn new(limits: Limits) -> Self {
        Self { limits }
    }

    pub(crate) fn value(&self, name: &str) -> u64 {
        match name {
            "maxStorageBuffersInVertexStage" => 0,
            "maxStorageBuffersInFragmentStage" => {
                self.limits.max_storage_buffers_per_shader_stage as u64
            }
            "maxStorageTexturesInVertexStage" => 0,
            "maxStorageTexturesInFragmentStage" => 0,
            _ => ipc_messages::webgpu::get_limit(&self.limits, name).unwrap_or(0),
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gpuadapterinfo>
#[gc_struct]
pub(crate) struct GpuAdapterInfo {
    #[ignore_trace]
    info: AdapterInfoData,
}

impl GpuAdapterInfo {
    pub(crate) fn new(info: AdapterInfoData) -> Self {
        Self { info }
    }

    pub(crate) fn vendor(&self) -> String {
        self.info.vendor.clone()
    }

    pub(crate) fn architecture(&self) -> String {
        self.info.architecture.clone()
    }

    pub(crate) fn device(&self) -> String {
        self.info.device.clone()
    }

    pub(crate) fn description(&self) -> String {
        self.info.description.clone()
    }

    pub(crate) fn subgroup_min_size(&self) -> u32 {
        self.info.subgroup_min_size
    }

    pub(crate) fn subgroup_max_size(&self) -> u32 {
        self.info.subgroup_max_size
    }

    pub(crate) fn is_fallback_adapter(&self) -> bool {
        self.info.is_fallback_adapter
    }
}

/// <https://www.w3.org/TR/webgpu/#gpuadapter>
#[gc_struct]
pub(crate) struct GpuAdapter {
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) adapter: ObjectId,
    #[ignore_trace]
    pub(crate) consumed: Rc<Cell<bool>>,
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) reply: AdapterReply,
    features_object: GcCell<Option<JsObject>>,
    limits_object: GcCell<Option<JsObject>>,
    info_object: GcCell<Option<JsObject>>,
}

impl GpuAdapter {
    pub(crate) fn new(
        client: ClientId,
        adapter: ObjectId,
        next_object: Rc<Cell<usize>>,
        next_request: Rc<Cell<usize>>,
        reply: AdapterReply,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Self {
        Self {
            client,
            adapter,
            consumed: Rc::new(Cell::new(false)),
            next_object,
            next_request,
            reply,
            features_object: gc_cell_new(None, ec),
            limits_object: gc_cell_new(None, ec),
            info_object: gc_cell_new(None, ec),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-features>
    pub(crate) fn features_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.features_object.get(ec) {
            return Ok(object);
        }
        let object = create_interface_instance::<Types, GpuSupportedFeatures>(
            GpuSupportedFeatures::new(self.reply.features),
            ec,
        )?;
        self.features_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-limits>
    pub(crate) fn limits_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.limits_object.get(ec) {
            return Ok(object);
        }
        let object = create_interface_instance::<Types, GpuSupportedLimits>(
            GpuSupportedLimits::new(self.reply.limits.clone()),
            ec,
        )?;
        self.limits_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-info>
    pub(crate) fn info_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.info_object.get(ec) {
            return Ok(object);
        }
        let object = create_interface_instance::<Types, GpuAdapterInfo>(
            GpuAdapterInfo::new(self.reply.info.clone()),
            ec,
        )?;
        self.info_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
    pub(crate) fn request_device(
        &self,
        descriptor: DeviceDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        let _ = "content timeline";
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Let adapter be this.[[adapter]].
        // Note: the adapter id and capabilities live on the platform object.
        // Step 4: Issue the initialization steps to the Device timeline of this.
        // Note: the device timeline runs in the graphics process; the reply
        // carries the created device or the exception to reject with.
        let request = RequestId(self.next_request.get());
        self.next_request.set(request.0 + 1);
        let device = next_object_id(&self.next_object);
        let queue = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        add_pending(
            ec,
            WebGpuPending::Device {
                request,
                device,
                adapter_reply: self.reply.clone(),
                features: descriptor.required_features,
                label,
                next_object: Rc::clone(&self.next_object),
                next_request: Rc::clone(&self.next_request),
                consumed: Rc::clone(&self.consumed),
                resolvers,
            },
        )?;
        send_call(
            ec,
            self.client,
            Call::RequestDevice {
                request,
                adapter: self.adapter,
                device,
                queue,
                descriptor: Box::new(descriptor),
            },
        )?;
        // Step 5: Return promise.
        Ok(promise)
    }
}
