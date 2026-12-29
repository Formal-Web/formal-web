use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    AdapterReply, BindGroupDescriptor, BindGroupLayoutDescriptor, BufferDescriptor, Call, ClientId,
    ComputePipelineDescriptor, ErrorFilter, GpuErrorData, ObjectId, PipelineLayoutDescriptor,
    QuerySetDescriptorData, RenderPipelineDescriptor, SamplerDescriptorData,
    ShaderModuleDescriptor, SupportedLimits, TextureDescriptorData,
};
use js_engine::gc::{GcCell, gc_cell_new};
use js_engine::{Completion, ExecutionContext, JsTypes, PromiseResolvers, gc_struct};

use crate::dom::dispatch_with_target_override;
use crate::dom::event::{EventTarget, EventTargetAccess};
use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::adapter::{GpuAdapterInfo, GpuSupportedFeatures, GpuSupportedLimits};
use crate::webgpu::bind_group::GpuBindGroup;
use crate::webgpu::buffer::{BufferShared, GpuBuffer, unmap_shared};
use crate::webgpu::command_encoder::GpuCommandEncoder;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::error::create_gpu_error_object;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::pipeline::{
    GpuBindGroupLayout, GpuComputePipeline, GpuPipelineLayout, GpuRenderPipeline,
};
use crate::webgpu::query_set::GpuQuerySet;
use crate::webgpu::queue::GpuQueue;
use crate::webgpu::render_bundle::GpuRenderBundleEncoder;
use crate::webgpu::sampler::GpuSampler;
use crate::webgpu::shader_module::GpuShaderModule;
use crate::webgpu::texture::GpuTexture;
use crate::webgpu::{add_pending, next_object_id, next_request_id, send_call};
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;
type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpudevice>
#[gc_struct]
pub(crate) struct GpuDevice {
    pub(crate) event_target: EventTarget,
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) device: ObjectId,
    #[ignore_trace]
    pub(crate) queue: ObjectId,
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) adapter_reply: AdapterReply,
    #[ignore_trace]
    limits: SupportedLimits,
    #[ignore_trace]
    features: wgpu_types::Features,
    buffers: GcCell<Vec<BufferShared>>,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    #[ignore_trace]
    label: Rc<RefCell<String>>,
    features_object: GcCell<Option<JsObject>>,
    limits_object: GcCell<Option<JsObject>>,
    info_object: GcCell<Option<JsObject>>,
    queue_object: GcCell<Option<JsObject>>,
    lost_promise: GcCell<Option<JsObject>>,
    lost_resolvers: GcCell<Option<PromiseResolvers<Types>>>,
}

impl GpuObjectBase for GpuDevice {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl EventTargetAccess for GpuDevice {
    fn get_event_target(&self, _ec: &mut dyn ExecutionContext<Types>) -> EventTarget {
        self.event_target.clone()
    }
}

impl GpuDevice {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn create(
        client: ClientId,
        device: ObjectId,
        queue: ObjectId,
        next_object: Rc<Cell<usize>>,
        next_request: Rc<Cell<usize>>,
        adapter_reply: AdapterReply,
        limits: SupportedLimits,
        features: wgpu_types::Features,
        label: String,
        handle: ObjectHandle,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<Self, Types> {
        let (lost_promise_value, lost_resolvers) = ec.new_promise_pending()?;
        let lost_promise = Types::value_as_object(&lost_promise_value)
            .ok_or_else(|| ec.new_type_error("device.lost promise is not an object"))?;
        Ok(Self {
            event_target: EventTarget::new(ec),
            client,
            device,
            queue,
            next_object,
            next_request,
            adapter_reply,
            limits,
            features,
            buffers: gc_cell_new(Vec::new(), ec),
            handle,
            label: Rc::new(RefCell::new(label)),
            features_object: gc_cell_new(None, ec),
            limits_object: gc_cell_new(None, ec),
            info_object: gc_cell_new(None, ec),
            queue_object: gc_cell_new(None, ec),
            lost_promise: gc_cell_new(Some(lost_promise), ec),
            lost_resolvers: gc_cell_new(Some(lost_resolvers), ec),
        })
    }

    pub(crate) fn lost_promise_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        self.lost_promise
            .get(ec)
            .ok_or_else(|| ec.new_type_error("device.lost promise is missing"))
    }

    pub(crate) fn take_lost_resolvers(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Option<PromiseResolvers<Types>> {
        self.lost_resolvers.take(ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-features>
    pub(crate) fn features_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.features_object.get(ec) {
            return Ok(object);
        }
        let object = create_interface_instance::<Types, GpuSupportedFeatures>(
            GpuSupportedFeatures::new(self.features),
            ec,
        )?;
        self.features_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-limits>
    pub(crate) fn limits_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.limits_object.get(ec) {
            return Ok(object);
        }
        let object = create_interface_instance::<Types, GpuSupportedLimits>(
            GpuSupportedLimits::new(self.limits.clone()),
            ec,
        )?;
        self.limits_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-adapterinfo>
    pub(crate) fn adapter_info_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.info_object.get(ec) {
            return Ok(object);
        }
        let object = create_interface_instance::<Types, GpuAdapterInfo>(
            GpuAdapterInfo::new(self.adapter_reply.info.clone()),
            ec,
        )?;
        self.info_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-queue>
    pub(crate) fn queue_object(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        if let Some(object) = self.queue_object.get(ec) {
            return Ok(object);
        }
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(self.queue))
        })?;
        let queue = GpuQueue::new(
            self.client,
            self.device,
            self.queue,
            Rc::clone(&self.next_request),
            handle,
        );
        let object = create_interface_instance::<Types, GpuQueue>(queue, ec)?;
        self.queue_object.set(Some(object.clone()), ec);
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-destroy>
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1: unmap() all GPUBuffers from this device.
        let buffers = self.buffers.take_all(ec);
        for buffer in buffers {
            unmap_shared(&buffer, ec)?;
        }
        // Step 2: Issue the subsequent steps on the Device timeline of this.
        // Step 3: Lose the device(this.[[device]], "destroyed").
        // Note: the backend performs the loss and replies DeviceLost.
        send_call(
            ec,
            self.client,
            Call::DestroyDevice {
                device: self.handle.id(),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
    pub(crate) fn create_buffer(
        &self,
        descriptor: BufferDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        // Step 1: Let b be ! create a new WebGPU object(this, GPUBuffer, descriptor).
        let buffer_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(buffer_id))
        })?;
        // Step 2: Set b.size to descriptor.size.
        // Step 3: Set b.usage to descriptor.usage.
        // Step 4: If descriptor.mappedAtCreation is true:
        let mapped_bytes = if descriptor.mapped_at_creation {
            // Step 4.1: If descriptor.size is not a multiple of 4, throw a RangeError.
            if !descriptor.size.is_multiple_of(4) {
                return Err(
                    ec.new_range_error("mappedAtCreation buffer size must be a multiple of 4")
                );
            }
            // Step 4.2: Set b.[[mapping]] to ? initialize an active buffer mapping
            // with mode WRITE and range [0, descriptor.size].
            let size = usize::try_from(descriptor.size)
                .map_err(|_| ec.new_range_error("mappedAtCreation buffer size is too large"))?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|_| ec.new_range_error("mappedAtCreation buffer allocation failed"))?;
            bytes.resize(size, 0);
            Some(bytes)
        } else {
            None
        };
        let buffer = GpuBuffer::new(
            self.client,
            self.device,
            buffer_id,
            descriptor.size,
            descriptor.usage.bits(),
            mapped_bytes,
            descriptor.label.clone(),
            handle,
            Rc::clone(&self.next_request),
            ec,
        );
        self.buffers.borrow_mut(ec).push(buffer.shared());
        let object = create_interface_instance::<Types, GpuBuffer>(buffer, ec)?;
        // Step 5: Issue the initialization steps on the Device timeline of this.
        send_call(
            ec,
            self.client,
            Call::CreateBuffer {
                device: self.device,
                buffer: buffer_id,
                descriptor,
            },
        )?;
        // Step 6: Return b.
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createshadermodule>
    pub(crate) fn create_shader_module(
        &self,
        descriptor: ShaderModuleDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let module_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(module_id))
        })?;
        let module = GpuShaderModule::new(
            self.client,
            Rc::clone(&self.next_request),
            handle,
            descriptor.label.clone(),
        );
        let object = create_interface_instance::<Types, GpuShaderModule>(module, ec)?;
        send_call(
            ec,
            self.client,
            Call::CreateShaderModule {
                device: self.device,
                module: module_id,
                descriptor,
            },
        )?;
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipeline>
    pub(crate) fn create_compute_pipeline(
        &self,
        descriptor: ComputePipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let pipeline_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(pipeline_id))
        })?;
        let pipeline = GpuComputePipeline::new(
            self.client,
            self.device,
            Rc::clone(&self.next_object),
            handle,
            descriptor.label.clone(),
        );
        let object = create_interface_instance::<Types, GpuComputePipeline>(pipeline, ec)?;
        send_call(
            ec,
            self.client,
            Call::CreateComputePipeline {
                device: self.device,
                pipeline: pipeline_id,
                descriptor,
            },
        )?;
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
    pub(crate) fn create_compute_pipeline_async(
        &self,
        descriptor: ComputePipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the initialization steps on the Device timeline of this.
        let request = next_request_id(&self.next_request);
        let pipeline = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        add_pending(
            ec,
            WebGpuPending::ComputePipeline {
                request,
                pipeline,
                device: self.device,
                label,
                next_object: Rc::clone(&self.next_object),
                resolvers,
            },
        )?;
        send_call(
            ec,
            self.client,
            Call::CreateComputePipelineAsync {
                device: self.device,
                pipeline,
                request,
                descriptor,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgroup>
    pub(crate) fn create_bind_group(
        &self,
        descriptor: BindGroupDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let group_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(group_id))
        })?;
        let group = GpuBindGroup::with_label(handle, descriptor.label.clone());
        let object = create_interface_instance::<Types, GpuBindGroup>(group, ec)?;
        send_call(
            ec,
            self.client,
            Call::CreateBindGroup {
                device: self.device,
                group: group_id,
                descriptor,
            },
        )?;
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createtexture>
    pub(crate) fn create_texture(
        &self,
        descriptor: TextureDescriptorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        // Step 1: Let t be ! create a new WebGPU object(this, GPUTexture, descriptor).
        let texture_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(texture_id))
        })?;
        // Step 2: Set t's attributes from descriptor.
        let texture = GpuTexture::new(
            self.client,
            self.device,
            Rc::clone(&self.next_object),
            handle,
            &descriptor,
        );
        // Step 3: Issue the initialization steps on the Device timeline of this.
        send_call(
            ec,
            self.client,
            Call::CreateTexture {
                device: self.device,
                texture: texture_id,
                descriptor,
            },
        )?;
        // Step 4: Return t.
        create_interface_instance::<Types, GpuTexture>(texture, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createsampler>
    pub(crate) fn create_sampler(
        &self,
        descriptor: SamplerDescriptorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        GpuSampler::create(self.client, self.device, &self.next_object, descriptor, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgrouplayout>
    pub(crate) fn create_bind_group_layout(
        &self,
        descriptor: BindGroupLayoutDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let layout_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout_id))
        })?;
        let label = descriptor.label.clone();
        let layout = GpuBindGroupLayout::with_label(handle, label);
        let object = create_interface_instance::<Types, GpuBindGroupLayout>(layout, ec)?;
        send_call(
            ec,
            self.client,
            Call::CreateBindGroupLayout {
                device: self.device,
                layout: layout_id,
                descriptor,
            },
        )?;
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createpipelinelayout>
    pub(crate) fn create_pipeline_layout(
        &self,
        descriptor: PipelineLayoutDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let layout_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout_id))
        })?;
        let label = descriptor.label.clone();
        let layout = GpuPipelineLayout::new(handle, label);
        let object = create_interface_instance::<Types, GpuPipelineLayout>(layout, ec)?;
        send_call(
            ec,
            self.client,
            Call::CreatePipelineLayout {
                device: self.device,
                layout: layout_id,
                descriptor,
            },
        )?;
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipeline>
    pub(crate) fn create_render_pipeline(
        &self,
        descriptor: RenderPipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let pipeline_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(pipeline_id))
        })?;
        let label = descriptor.label.clone();
        let pipeline = GpuRenderPipeline::new(
            self.client,
            self.device,
            Rc::clone(&self.next_object),
            handle,
            label,
        );
        let object = create_interface_instance::<Types, GpuRenderPipeline>(pipeline, ec)?;
        send_call(
            ec,
            self.client,
            Call::CreateRenderPipeline {
                device: self.device,
                pipeline: pipeline_id,
                descriptor: Box::new(descriptor),
            },
        )?;
        Ok(object)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderbundleencoder>
    pub(crate) fn create_render_bundle_encoder(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let encoder = GpuRenderBundleEncoder::new(
            self.client,
            self.device,
            Rc::clone(&self.next_object),
            label,
        );
        create_interface_instance::<Types, GpuRenderBundleEncoder>(encoder, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createqueryset>
    pub(crate) fn create_query_set(
        &self,
        descriptor: QuerySetDescriptorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        GpuQuerySet::create(self.client, self.device, &self.next_object, descriptor, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
    pub(crate) fn create_render_pipeline_async(
        &self,
        descriptor: RenderPipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the initialization steps on the Device timeline of this.
        let request = next_request_id(&self.next_request);
        let pipeline = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        add_pending(
            ec,
            WebGpuPending::RenderPipeline {
                request,
                pipeline,
                device: self.device,
                label,
                next_object: Rc::clone(&self.next_object),
                resolvers,
            },
        )?;
        send_call(
            ec,
            self.client,
            Call::CreateRenderPipelineAsync {
                device: self.device,
                pipeline,
                request,
                descriptor: Box::new(descriptor),
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcommandencoder>
    pub(crate) fn create_command_encoder(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let encoder =
            GpuCommandEncoder::new(self.client, self.device, Rc::clone(&self.next_object));
        crate::webgpu::common::set_label_value(&encoder, label);
        create_interface_instance::<Types, GpuCommandEncoder>(encoder, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
    pub(crate) fn push_error_scope(
        &self,
        filter: ErrorFilter,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        send_call(
            ec,
            self.client,
            Call::PushErrorScope {
                device: self.device,
                filter,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
    pub(crate) fn pop_error_scope(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the popping steps on the Device timeline of this.
        let request = next_request_id(&self.next_request);
        add_pending(
            ec,
            WebGpuPending::ErrorScope {
                request,
                device: self.device,
                resolvers,
            },
        )?;
        send_call(
            ec,
            self.client,
            Call::PopErrorScope {
                device: self.device,
                request,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }
}

/// Find the GPUDevice platform data for an object id in this realm.
pub(crate) fn device_platform_object(
    ec: &mut dyn ExecutionContext<Types>,
    device_id: ObjectId,
) -> Option<GpuDevice> {
    let object = with_global_scope(ec, |global_scope, ec| {
        Ok(global_scope.webgpu_device_object(device_id, ec))
    })
    .ok()
    .flatten()?;
    ec.with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuDevice>().cloned())
}

/// Register a newly created GPUDevice's platform object for reply dispatch.
pub(crate) fn register_device_object(
    object: JsObject,
    device_id: ObjectId,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, ec| {
        global_scope.register_webgpu_device(device_id, object.clone(), ec);
        Ok(())
    })
}

/// Dispatch an `uncapturederror` event at the device for an error escape.
pub(crate) fn dispatch_uncaptured_error(
    device_id: ObjectId,
    error: GpuErrorData,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    let Some(device) = device_platform_object(ec, device_id) else {
        return Ok(());
    };
    let error_object = create_gpu_error_object(&error, ec)?;
    let event_domain = crate::webgpu::error::GpuUncapturedErrorEvent::new(error_object, 0.0, ec);
    let event_object = create_interface_instance::<
        Types,
        crate::webgpu::error::GpuUncapturedErrorEvent,
    >(event_domain, ec)?;
    let event = ec
        .with_object_any(&event_object)
        .and_then(|data| {
            data.downcast_ref::<crate::webgpu::error::GpuUncapturedErrorEvent>()
                .cloned()
        })
        .ok_or_else(|| ec.new_type_error("uncapturederror event has no platform data"))?;
    let mut event_for_dispatch = dispatch_with_target_override(ec, &device, &event.event, None)?;
    let _ = &mut event_for_dispatch;
    Ok(())
}
