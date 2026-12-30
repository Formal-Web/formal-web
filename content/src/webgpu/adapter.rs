use std::cell::Cell;
use std::rc::Rc;

use ipc_messages::webgpu::{
    AdapterReply, Call, ClientId, DeviceRequestError, ObjectId, RequestId, feature_names,
};
use js_engine::{Completion, ExecutionContext, JsTypes, gc_struct};
use wgpu_types::{AdapterInfo, DeviceDescriptor as WgpuDeviceDescriptor, Features, Limits};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::device::{GpuDevice, register_device};
use crate::webgpu::error::operation_error;
use crate::webgpu::limits;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{
    add_pending, next_object_id, send_call, trace_promise_call, trace_promise_settled,
};
use crate::webidl::bindings::create_interface_value;
use crate::webidl::dom_exception::dom_exception_named_value;

type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#dictdef-gpudevicedescriptor>
pub(crate) struct DeviceDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub(crate) label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevicedescriptor-requiredfeatures>
    pub(crate) required_features: Features,
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevicedescriptor-requiredlimits>
    pub(crate) required_limits: Vec<(String, u64)>,
}

/// <https://www.w3.org/TR/webgpu/#gpusupportedfeatures>
#[gc_struct]
pub(crate) struct GpuSupportedFeatures {
    /// The supported `GPUFeatureName` values, exposed as the setlike's entries.
    values: Vec<String>,
}

impl GpuSupportedFeatures {
    pub(crate) fn new(features: Features) -> Self {
        let mut values = vec![String::from("core-features-and-limits")];
        values.extend(feature_names(features));
        Self { values }
    }

    pub(crate) fn values(&self) -> Vec<String> {
        self.values.clone()
    }

    pub(crate) fn size(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn has(&self, value: String) -> bool {
        self.values.contains(&value)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpuwgsllanguagefeatures>
#[gc_struct]
pub(crate) struct WgslLanguageFeatures {
    /// The supported WGSL language extension names, exposed as the setlike's
    /// entries.
    values: Vec<String>,
}

impl WgslLanguageFeatures {
    pub(crate) fn new() -> Self {
        Self { values: Vec::new() }
    }

    pub(crate) fn values(&self) -> Vec<String> {
        self.values.clone()
    }

    pub(crate) fn size(&self) -> usize {
        self.values.len()
    }

    pub(crate) fn has(&self, value: String) -> bool {
        self.values.contains(&value)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpusupportedlimits>
#[gc_struct]
pub(crate) struct GpuSupportedLimits {
    /// The wgpu limits backing the exposed limit attributes.
    #[ignore_trace]
    limits: Limits,
}

impl GpuSupportedLimits {
    pub(crate) fn new(limits: Limits) -> Self {
        Self { limits }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxtexturedimension1d>
    pub(crate) fn max_texture_dimension_1d(&self) -> u64 {
        let limits = &self.limits;
        limits.max_texture_dimension_1d as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxtexturedimension2d>
    pub(crate) fn max_texture_dimension_2d(&self) -> u64 {
        let limits = &self.limits;
        limits.max_texture_dimension_2d as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxtexturedimension3d>
    pub(crate) fn max_texture_dimension_3d(&self) -> u64 {
        let limits = &self.limits;
        limits.max_texture_dimension_3d as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxtexturearraylayers>
    pub(crate) fn max_texture_array_layers(&self) -> u64 {
        let limits = &self.limits;
        limits.max_texture_array_layers as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxbindgroups>
    pub(crate) fn max_bind_groups(&self) -> u64 {
        let limits = &self.limits;
        limits.max_bind_groups as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxbindgroupsplusvertexbuffers>
    pub(crate) fn max_bind_groups_plus_vertex_buffers(&self) -> u64 {
        let limits = &self.limits;
        limits.max_bind_groups_plus_vertex_buffers as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maximmediatesize>
    pub(crate) fn max_immediate_size(&self) -> u64 {
        let limits = &self.limits;
        limits.max_immediate_size as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxbindingsperbindgroup>
    pub(crate) fn max_bindings_per_bind_group(&self) -> u64 {
        let limits = &self.limits;
        limits.max_bindings_per_bind_group as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxdynamicuniformbuffersperpipelinelayout>
    pub(crate) fn max_dynamic_uniform_buffers_per_pipeline_layout(&self) -> u64 {
        let limits = &self.limits;
        limits.max_dynamic_uniform_buffers_per_pipeline_layout as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxdynamicstoragebuffersperpipelinelayout>
    pub(crate) fn max_dynamic_storage_buffers_per_pipeline_layout(&self) -> u64 {
        let limits = &self.limits;
        limits.max_dynamic_storage_buffers_per_pipeline_layout as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxsampledtexturespershaderstage>
    pub(crate) fn max_sampled_textures_per_shader_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_sampled_textures_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxsamplerspershaderstage>
    pub(crate) fn max_samplers_per_shader_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_samplers_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragebufferspershaderstage>
    pub(crate) fn max_storage_buffers_per_shader_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_buffers_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragebuffersinvertexstage>
    pub(crate) fn max_storage_buffers_in_vertex_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_buffers_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragebuffersinfragmentstage>
    pub(crate) fn max_storage_buffers_in_fragment_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_buffers_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragetexturespershaderstage>
    pub(crate) fn max_storage_textures_per_shader_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_textures_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragetexturesinvertexstage>
    pub(crate) fn max_storage_textures_in_vertex_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_textures_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragetexturesinfragmentstage>
    pub(crate) fn max_storage_textures_in_fragment_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_textures_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxuniformbufferspershaderstage>
    pub(crate) fn max_uniform_buffers_per_shader_stage(&self) -> u64 {
        let limits = &self.limits;
        limits.max_uniform_buffers_per_shader_stage as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxuniformbufferbindingsize>
    pub(crate) fn max_uniform_buffer_binding_size(&self) -> u64 {
        let limits = &self.limits;
        limits.max_uniform_buffer_binding_size
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxstoragebufferbindingsize>
    pub(crate) fn max_storage_buffer_binding_size(&self) -> u64 {
        let limits = &self.limits;
        limits.max_storage_buffer_binding_size
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-minuniformbufferoffsetalignment>
    pub(crate) fn min_uniform_buffer_offset_alignment(&self) -> u64 {
        let limits = &self.limits;
        limits.min_uniform_buffer_offset_alignment as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-minstoragebufferoffsetalignment>
    pub(crate) fn min_storage_buffer_offset_alignment(&self) -> u64 {
        let limits = &self.limits;
        limits.min_storage_buffer_offset_alignment as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxvertexbuffers>
    pub(crate) fn max_vertex_buffers(&self) -> u64 {
        let limits = &self.limits;
        limits.max_vertex_buffers as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxbuffersize>
    pub(crate) fn max_buffer_size(&self) -> u64 {
        let limits = &self.limits;
        limits.max_buffer_size
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxvertexattributes>
    pub(crate) fn max_vertex_attributes(&self) -> u64 {
        let limits = &self.limits;
        limits.max_vertex_attributes as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxvertexbufferarraystride>
    pub(crate) fn max_vertex_buffer_array_stride(&self) -> u64 {
        let limits = &self.limits;
        limits.max_vertex_buffer_array_stride as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxinterstageshadervariables>
    pub(crate) fn max_inter_stage_shader_variables(&self) -> u64 {
        let limits = &self.limits;
        limits.max_inter_stage_shader_variables as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcolorattachments>
    pub(crate) fn max_color_attachments(&self) -> u64 {
        let limits = &self.limits;
        limits.max_color_attachments as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcolorattachmentbytespersample>
    pub(crate) fn max_color_attachment_bytes_per_sample(&self) -> u64 {
        let limits = &self.limits;
        limits.max_color_attachment_bytes_per_sample as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcomputeworkgroupstoragesize>
    pub(crate) fn max_compute_workgroup_storage_size(&self) -> u64 {
        let limits = &self.limits;
        limits.max_compute_workgroup_storage_size as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcomputeinvocationsperworkgroup>
    pub(crate) fn max_compute_invocations_per_workgroup(&self) -> u64 {
        let limits = &self.limits;
        limits.max_compute_invocations_per_workgroup as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcomputeworkgroupsizex>
    pub(crate) fn max_compute_workgroup_size_x(&self) -> u64 {
        let limits = &self.limits;
        limits.max_compute_workgroup_size_x as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcomputeworkgroupsizey>
    pub(crate) fn max_compute_workgroup_size_y(&self) -> u64 {
        let limits = &self.limits;
        limits.max_compute_workgroup_size_y as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcomputeworkgroupsizez>
    pub(crate) fn max_compute_workgroup_size_z(&self) -> u64 {
        let limits = &self.limits;
        limits.max_compute_workgroup_size_z as u64
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpusupportedlimits-maxcomputeworkgroupsperdimension>
    pub(crate) fn max_compute_workgroups_per_dimension(&self) -> u64 {
        let limits = &self.limits;
        limits.max_compute_workgroups_per_dimension as u64
    }
}

/// <https://www.w3.org/TR/webgpu/#gpuadapterinfo>
#[gc_struct]
pub(crate) struct GpuAdapterInfo {
    /// The wgpu adapter information backing the vendor, device, description
    /// and subgroup attributes.
    #[ignore_trace]
    info: AdapterInfo,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-isfallbackadapter>
    #[ignore_trace]
    is_fallback_adapter: bool,
}

impl GpuAdapterInfo {
    /// <https://www.w3.org/TR/webgpu/#abstract-opdef-new-adapter-info>
    pub(crate) fn new_adapter_info(info: AdapterInfo, is_fallback_adapter: bool) -> Self {
        // Step 1: Let adapterInfo be a new GPUAdapterInfo.
        // Note: adapterInfo is this platform object; its internal fields hold
        // the wgpu AdapterInfo and the adapter's [[fallback]] boolean.
        // Step 2: If the vendor is known, set adapterInfo.vendor to the name of adapter’s vendor as a normalized identifier string.
        // Note: the wgpu AdapterInfo carries the numeric vendor ID; vendor()
        // exposes it as a string.
        // Step 3: If the architecture is known, set adapterInfo.architecture to a normalized identifier string representing the family or class of adapters to which adapter belongs.
        // Note: wgpu AdapterInfo has no architecture, so the getter returns "".
        // Step 4: If the device is known, set adapterInfo.device to a normalized identifier string representing a vendor-specific identifier for adapter.
        // Note: the wgpu AdapterInfo carries the numeric device ID; device()
        // exposes it as a string.
        // Step 5: If a description is known, set adapterInfo.description to a description of the adapter as reported by the driver.
        // Note: wgpu AdapterInfo.name is exposed as description().
        // Step 6: If "subgroups" is supported, set subgroupMinSize to the smallest supported subgroup size. Otherwise, set this value to 4.
        // Note: subgroup_min_size reads the wgpu AdapterInfo field directly.
        // Step 7: If "subgroups" is supported, set subgroupMaxSize to the largest supported subgroup size. Otherwise, set this value to 128.
        // Note: subgroup_max_size reads the wgpu AdapterInfo field directly.
        // Step 8: Set adapterInfo.isFallbackAdapter to adapter.[[fallback]].
        // Step 9: Return adapterInfo.
        Self {
            info,
            is_fallback_adapter,
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-vendor>
    pub(crate) fn vendor(&self) -> String {
        self.info.vendor.to_string()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-architecture>
    pub(crate) fn architecture(&self) -> String {
        String::new()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-device>
    pub(crate) fn device(&self) -> String {
        self.info.device.to_string()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-description>
    pub(crate) fn description(&self) -> String {
        self.info.name.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-subgroupminsize>
    pub(crate) fn subgroup_min_size(&self) -> u32 {
        self.info.subgroup_min_size
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-subgroupmaxsize>
    pub(crate) fn subgroup_max_size(&self) -> u32 {
        self.info.subgroup_max_size
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapterinfo-isfallbackadapter>
    pub(crate) fn is_fallback_adapter(&self) -> bool {
        self.is_fallback_adapter
    }
}

/// <https://www.w3.org/TR/webgpu/#gpuadapter>
#[gc_struct]
pub(crate) struct GpuAdapter {
    /// The WebGPU client this adapter belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-adapter-slot>
    #[ignore_trace]
    pub(crate) adapter: ObjectId,
    /// Whether `requestDevice()` has already consumed this adapter.
    #[ignore_trace]
    pub(crate) consumed: Rc<Cell<bool>>,
    /// The allocator for object ids created through this adapter.
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The allocator for request ids created through this adapter.
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    /// The adapter's capabilities and identifying information reported by the
    /// graphics process.
    #[ignore_trace]
    pub(crate) reply: AdapterReply,
}

impl GpuAdapter {
    pub(crate) fn new(
        client: ClientId,
        adapter: ObjectId,
        next_object: Rc<Cell<usize>>,
        next_request: Rc<Cell<usize>>,
        reply: AdapterReply,
    ) -> Self {
        Self {
            client,
            adapter,
            consumed: Rc::new(Cell::new(false)),
            next_object,
            next_request,
            reply,
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-features>
    pub(crate) fn features(&self) -> GpuSupportedFeatures {
        GpuSupportedFeatures::new(self.reply.features)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-limits>
    pub(crate) fn limits(&self) -> GpuSupportedLimits {
        GpuSupportedLimits::new(self.reply.limits.clone())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-info>
    pub(crate) fn adapter_info(&self) -> GpuAdapterInfo {
        // Step 1: Return a new adapter info for this.[[adapter]].
        GpuAdapterInfo::new_adapter_info(self.reply.info.clone(), self.reply.is_fallback_adapter)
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
        // carries the created device or the exception to reject with. The
        // feature and limit checks below run the device-timeline steps in
        // content before the request is sent.
        // Step 1 (Device timeline): If any of the following requirements are unmet: The set of values in descriptor.requiredFeatures must be a subset of those in adapter.[[features]]. Then issue the following steps on contentTimeline and return:
        // Step 1.1 (Device timeline): Reject promise with a TypeError.
        if !self.reply.features.contains(descriptor.required_features) {
            let reason = ec.new_type_error("adapter does not support a required feature");
            resolvers.reject(reason, ec)?;
            return Ok(promise);
        }
        // Step 2 (Device timeline): All of the requirements in the following steps must be met.
        // Step 2.2 (Device timeline): For each [key, value] in descriptor.requiredLimits for which value is not undefined:
        // Step 2.3 (Device timeline): Reject promise with an OperationError.
        // Note: step 2.1 (adapter not "consumed") is checked in the graphics
        // process's handle_request_device; any unmet requirement of step 2.2
        // rejects with OperationError here.
        let mut required_limits = Limits::defaults();
        for (name, requested_value) in &descriptor.required_limits {
            // Step 2.2.1 (Device timeline): key must be the name of a member of supported limits.
            let Some(adapter_value) = limits::value(&self.reply.limits, name) else {
                let reason = operation_error(ec);
                resolvers.reject(reason, ec)?;
                return Ok(promise);
            };
            let alignment = limits::is_alignment_limit(name);
            // Step 2.2.3 (Device timeline): If key’s class is alignment, value must be a power of 2 less than 2^32.
            if alignment
                && (*requested_value == 0
                    || *requested_value >= (1u64 << 32)
                    || !requested_value.is_power_of_two())
            {
                let reason = operation_error(ec);
                resolvers.reject(reason, ec)?;
                return Ok(promise);
            }
            // Step 2.2.2 (Device timeline): value must be no better than adapter.[[limits]][key].
            let better = if alignment {
                *requested_value < adapter_value
            } else {
                *requested_value > adapter_value
            };
            if better {
                let reason = operation_error(ec);
                resolvers.reject(reason, ec)?;
                return Ok(promise);
            }
            if !limits::apply_requested_limit(&mut required_limits, name, *requested_value) {
                let reason = operation_error(ec);
                resolvers.reject(reason, ec)?;
                return Ok(promise);
            }
        }
        let request = RequestId(self.next_request.get());
        self.next_request.set(request.0 + 1);
        let device = next_object_id(&self.next_object);
        let queue = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        let features = descriptor.required_features;
        trace_promise_call(ec, "RequestDevice", self.client, request, device);
        add_pending(
            ec,
            WebGpuPending::Device {
                request,
                device,
                adapter_reply: self.reply.clone(),
                features,
                label: label.clone(),
                next_object: Rc::clone(&self.next_object),
                next_request: Rc::clone(&self.next_request),
                consumed: Rc::clone(&self.consumed),
                resolvers,
            },
        )?;
        let wgpu_descriptor = WgpuDeviceDescriptor {
            label,
            required_features: features,
            required_limits,
            ..Default::default()
        };
        send_call(
            ec,
            self.client,
            Call::RequestDevice {
                request,
                adapter: self.adapter,
                device,
                queue,
                descriptor: Box::new(wgpu_descriptor),
            },
        )?;
        // Step 5: Return promise.
        Ok(promise)
    }
}

impl GpuAdapter {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_request_device(
        global_scope: &GlobalScope,
        client: ClientId,
        request: RequestId,
        device: ObjectId,
        queue: ObjectId,
        result: Result<Limits, DeviceRequestError>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
            return Ok(());
        };
        let WebGpuPending::Device {
            adapter_reply,
            features,
            label,
            next_object,
            next_request,
            consumed,
            resolvers,
            ..
        } = pending
        else {
            return Ok(());
        };
        trace_promise_settled(ec, client, request);
        match result {
            Ok(limits) => {
                consumed.set(true);
                let handle = with_global_scope(ec, |global_scope, _ec| {
                    Ok(global_scope.webgpu_object_handle(device))
                })?;
                // Step 1 (Content timeline): Let gpuDevice be a new GPUDevice instance.
                // Step 2 (Content timeline): Set gpuDevice.[[device]] to device.
                // Step 3 (Content timeline): Set device.[[content device]] to gpuDevice.
                // Step 4 (Content timeline): Set gpuDevice.label to descriptor.label.
                let domain = GpuDevice::create(
                    client,
                    device,
                    queue,
                    next_object,
                    next_request,
                    adapter_reply,
                    limits,
                    features,
                    label,
                    handle,
                    ec,
                )?;
                let object = create_interface_value::<Types, GpuDevice>(domain, ec)?;
                let wrapper = Types::value_as_object(&object)
                    .ok_or_else(|| ec.new_type_error("GPUDevice wrapper is not an object"))?;
                let registered = ec
                    .with_object_any(&wrapper)
                    .and_then(|data| data.downcast_ref::<GpuDevice>().cloned())
                    .ok_or_else(|| ec.new_type_error("GPUDevice wrapper has no platform data"))?;
                register_device(registered, device, ec)?;
                // Step 5 (Content timeline): Resolve promise with gpuDevice.
                resolvers.resolve(object, ec).map(|_| ())
            }
            Err(DeviceRequestError::TypeError(message)) => {
                // Step 1.1: Reject promise with a TypeError.
                let reason = ec.new_type_error(&message);
                resolvers.reject(reason, ec).map(|_| ())
            }
            Err(DeviceRequestError::OperationError(message)) => {
                // Step 2.3: Reject promise with an OperationError.
                let reason = dom_exception_named_value("OperationError", &message, ec);
                resolvers.reject(reason, ec).map(|_| ())
            }
        }
    }
}
