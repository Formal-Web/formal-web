use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    AdapterReply, BindGroupDescriptor, BindGroupLayoutDescriptor, ClientId,
    ComputePipelineDescriptor, DeviceTimeline, ErrorFilter, ErrorScopeResult, GpuErrorData,
    GpuErrorKind, ObjectId, PipelineLayoutDescriptor, RenderPipelineDescriptor, RequestId,
    ShaderModuleDescriptor,
};
use js_engine::gc::{GcCell, gc_cell_new};
use js_engine::{Completion, ExecutionContext, JsTypes, PromiseResolvers, gc_struct};
use wgpu_types::{
    BindingType, BufferDescriptor, DeviceLostReason, Features, Limits, QuerySetDescriptor,
    QueryType, SamplerDescriptor,
};

use crate::dom::dispatch_with_target_override;
use crate::dom::event::{EventTarget, EventTargetAccess};
use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::adapter::{GpuAdapterInfo, GpuSupportedFeatures, GpuSupportedLimits};
use crate::webgpu::bind_group::GpuBindGroup;
use crate::webgpu::buffer::{BufferShared, GpuBuffer, MapState, unmap_shared};
use crate::webgpu::colors_and_vectors::validate_gpuextent3d_shape;
use crate::webgpu::command_encoder::GpuCommandEncoder;
use crate::webgpu::error::{
    GpuDeviceLostInfo, GpuUncapturedErrorEvent, abort_error, create_gpu_error,
};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::pipeline::{
    GpuBindGroupLayout, GpuComputePipeline, GpuPipelineLayout, GpuRenderPipeline,
};
use crate::webgpu::query_set::GpuQuerySet;
use crate::webgpu::queue::GpuQueue;
use crate::webgpu::render_bundle::{GpuRenderBundleEncoder, RenderBundleEncoderDescriptor};
use crate::webgpu::sampler::GpuSampler;
use crate::webgpu::shader_module::GpuShaderModule;
use crate::webgpu::texture::{GpuTexture, GpuTextureDescriptor};
use crate::webgpu::{
    add_pending, next_object_id, next_request_id, send_call, trace_client, trace_id,
    validate_texture_format_required_features,
};
use crate::webidl::bindings::create_interface_value;
use crate::webidl::dom_exception::dom_exception_named_value;

type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#dictdef-gpubufferdescriptor>
pub(crate) struct GpuBufferDescriptor {
    /// The converted `GPUBufferDescriptor`.
    pub(crate) descriptor: BufferDescriptor<String>,
}

/// <https://www.w3.org/TR/webgpu/#gpudevice>
#[gc_struct]
pub(crate) struct GpuDevice {
    /// <https://dom.spec.whatwg.org/#interface-eventtarget>
    pub(crate) event_target: EventTarget,
    /// The WebGPU client this device belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-queue>
    #[ignore_trace]
    pub(crate) queue: ObjectId,
    /// The allocator for object ids created through this device.
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The allocator for request ids created through this device.
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    /// The adapter information, features and limits reported for the device's
    /// `[[adapter]]`.
    #[ignore_trace]
    pub(crate) adapter_reply: AdapterReply,
    /// <https://www.w3.org/TR/webgpu/#dom-device-limits-slot>
    #[ignore_trace]
    limits: Limits,
    /// <https://www.w3.org/TR/webgpu/#dom-device-features-slot>
    #[ignore_trace]
    features: Features,
    /// Shared state of the GPUBuffers created from this device, so `destroy()`
    /// can unmap them.
    buffers: GcCell<Vec<BufferShared>>,
    /// The IPC handle for the backend device object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-lost>
    lost_promise: GcCell<Option<JsValue>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-lost>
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

fn validate_render_pipeline_format_features(
    descriptor: &RenderPipelineDescriptor,
    features: Features,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    if let Some(fragment) = &descriptor.fragment {
        for target in fragment.targets.iter().flatten() {
            validate_texture_format_required_features(target.format, features, ec)?;
        }
    }
    if let Some(depth_stencil) = &descriptor.depth_stencil {
        validate_texture_format_required_features(depth_stencil.format, features, ec)?;
    }
    Ok(())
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
        limits: Limits,
        features: Features,
        label: String,
        handle: ObjectHandle,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<Self, Types> {
        let (lost_promise, lost_resolvers) = ec.new_promise_pending()?;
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
            lost_promise: gc_cell_new(Some(lost_promise), ec),
            lost_resolvers: gc_cell_new(Some(lost_resolvers), ec),
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-lost>
    pub(crate) fn lost_promise(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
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
    pub(crate) fn features(&self) -> GpuSupportedFeatures {
        GpuSupportedFeatures::new(self.features)
    }

    pub(crate) fn raw_features(&self) -> Features {
        self.features
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-limits>
    pub(crate) fn limits(&self) -> GpuSupportedLimits {
        GpuSupportedLimits::new(self.limits.clone())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-adapterinfo>
    /// Content timeline steps:
    pub(crate) fn adapter_info(&self) -> GpuAdapterInfo {
        // Step 1: Return a new adapter info for this.[[device]].[[adapter]].
        GpuAdapterInfo::new_adapter_info(
            self.adapter_reply.info.clone(),
            self.adapter_reply.is_fallback_adapter,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-queue>
    pub(crate) fn queue(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuQueue, Types> {
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(self.queue))
        })?;
        Ok(GpuQueue::new(
            self.client,
            self.device,
            Rc::clone(&self.next_request),
            handle,
        ))
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-destroy>
    /// Content timeline steps:
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Note: These are the Content timeline steps of GPUDevice.destroy; the Device timeline step runs in graphics handle_destroy_device.
        // Step 1: unmap() all GPUBuffers from this device.
        let buffers = self.buffers.take_all(ec);
        for buffer in buffers {
            unmap_shared(&buffer, ec)?;
        }
        // Step 2: Issue the subsequent steps on the Device timeline of this.
        // Note: the backend performs the loss and replies DeviceLost.
        let device = self.handle.id();
        log_tla_event(
            ec,
            "WebGPU",
            "DeviceDestroyCall",
            vec![trace_id(self.client, device.0), trace_client(self.client)],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::DeviceDestroySubsequentSteps { device },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
    /// Content timeline steps:
    pub(crate) fn create_buffer(
        &self,
        descriptor: GpuBufferDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuBuffer, Types> {
        // Step 1: Let b be ! create a new WebGPU object(this, GPUBuffer, descriptor).
        let buffer_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(buffer_id))
        })?;
        // Step 2: Set b.size to descriptor.size.
        // Step 3: Set b.usage to descriptor.usage.
        // Step 4: If descriptor.mappedAtCreation is true:
        let mapped_bytes = if descriptor.descriptor.mapped_at_creation {
            // Step 4.1: If descriptor.size is not a multiple of 4, throw a RangeError.
            if !descriptor.descriptor.size.is_multiple_of(4) {
                return Err(
                    ec.new_range_error("mappedAtCreation buffer size must be a multiple of 4")
                );
            }
            // Step 4.2: Set b.[[mapping]] to ? initialize an active buffer mapping
            // with mode WRITE and range [0, descriptor.size].
            let size = usize::try_from(descriptor.descriptor.size)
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
            descriptor.descriptor.size,
            descriptor.descriptor.usage.bits(),
            mapped_bytes,
            descriptor.descriptor.label.clone(),
            handle,
            Rc::clone(&self.next_request),
            ec,
        );
        self.buffers.borrow_mut(ec).push(buffer.shared());
        // Step 5: Issue the initialization steps on the Device timeline of this.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, buffer_id.0),
                trace_id(self.client, self.device.0),
                String::from("buffer"),
                String::from(if descriptor.descriptor.mapped_at_creation {
                    "true"
                } else {
                    "false"
                }),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateBufferInitialisationSteps {
                device: self.device,
                buffer: buffer_id,
                descriptor: descriptor.descriptor,
            },
        )?;
        // Step 6: Return b.
        Ok(buffer)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createshadermodule>
    /// Content timeline steps:
    pub(crate) fn create_shader_module(
        &self,
        descriptor: ShaderModuleDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuShaderModule, Types> {
        // Step 1: Let sm be ! create a new WebGPU object(this, GPUShaderModule, descriptor).
        let module_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(module_id))
        })?;
        let module = GpuShaderModule::new(
            self.client,
            self.device,
            Rc::clone(&self.next_request),
            handle,
            descriptor.label.clone(),
        );
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-2 run in graphics
        // handle_create_shader_module.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, module_id.0),
                trace_id(self.client, self.device.0),
                String::from("shaderModule"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateShaderModuleInitialisationSteps {
                device: self.device,
                module: module_id,
                descriptor,
            },
        )?;
        // Step 3: Return sm.
        Ok(module)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipeline>
    /// Content timeline steps:
    pub(crate) fn create_compute_pipeline(
        &self,
        descriptor: ComputePipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuComputePipeline, Types> {
        // Step 1: Let pipeline be ! create a new WebGPU object(this, GPUComputePipeline, descriptor).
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
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-4 run in graphics
        // handle_create_compute_pipeline.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, pipeline_id.0),
                trace_id(self.client, self.device.0),
                String::from("computePipeline"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateComputePipelineInitialisationSteps {
                device: self.device,
                pipeline: pipeline_id,
                descriptor,
            },
        )?;
        // Step 3: Return pipeline.
        Ok(pipeline)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
    /// Content timeline steps:
    pub(crate) fn create_compute_pipeline_async(
        &self,
        descriptor: ComputePipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Note: These are the Content timeline steps of GPUDevice.createComputePipelineAsync; the Device timeline initialization steps run in graphics handle_create_compute_pipeline_async and the later Content timeline steps run in resolve_create_compute_pipeline.
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the initialization steps on the Device timeline of this.
        let request = next_request_id(&self.next_request);
        let pipeline = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        log_tla_event(
            ec,
            "WebGPU",
            "CreateComputePipelineAsyncCall",
            vec![
                trace_id(self.client, request.0),
                trace_id(self.client, self.device.0),
                trace_id(self.client, pipeline.0),
                trace_client(self.client),
            ],
        );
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
            DeviceTimeline::CreateComputePipelineAsyncInitialisationSteps {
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
    /// Content timeline steps:
    pub(crate) fn create_bind_group(
        &self,
        descriptor: BindGroupDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuBindGroup, Types> {
        // Step 1: Let bindGroup be ! create a new WebGPU object(this, GPUBindGroup, descriptor).
        let group_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(group_id))
        })?;
        let group = GpuBindGroup::with_label(handle, descriptor.label.clone());
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-6 run in graphics handle_create_bind_group.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, group_id.0),
                trace_id(self.client, self.device.0),
                String::from("bindGroup"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateBindGroupInitialisationSteps {
                device: self.device,
                group: group_id,
                descriptor,
            },
        )?;
        // Step 3: Return bindGroup.
        Ok(group)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createtexture>
    /// Content timeline steps:
    pub(crate) fn create_texture(
        &self,
        descriptor: GpuTextureDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuTexture, Types> {
        // Step 1: ? validate GPUExtent3D shape(descriptor.size).
        validate_gpuextent3d_shape(&descriptor.size, ec)?;
        // Step 2: ? Validate texture format required features of descriptor.format with this.[[device]].
        validate_texture_format_required_features(descriptor.format, self.features, ec)?;
        // Step 3: ? Validate texture format required features of each element of descriptor.viewFormats with this.[[device]].
        for format in &descriptor.view_formats {
            validate_texture_format_required_features(*format, self.features, ec)?;
        }
        // Step 4: Let t be ! create a new WebGPU object(this, GPUTexture, descriptor).
        let texture_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(texture_id))
        })?;
        // Step 5: Set t.width to descriptor.size.width.
        // Step 6: Set t.height to descriptor.size.height.
        // Step 7: Set t.depthOrArrayLayers to descriptor.size.depthOrArrayLayers.
        // Step 8: Set t.mipLevelCount to descriptor.mipLevelCount.
        // Step 9: Set t.sampleCount to descriptor.sampleCount.
        // Step 10: Set t.dimension to descriptor.dimension.
        // Step 11: Set t.format to descriptor.format.
        // Step 12: Set t.usage to descriptor.usage.
        // Step 13: If t.[[device]].[[features]] does not contain "core-features-and-limits": ... Set t.textureBindingViewDimension ...
        // Note: textureBindingViewDimension (step 13) is not modeled.
        let texture_descriptor = descriptor.to_texture_descriptor();
        let texture = GpuTexture::new(
            self.client,
            self.device,
            Rc::clone(&self.next_object),
            handle,
            &texture_descriptor,
            self.features,
        );
        // Step 14: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-3 run in graphics handle_create_texture.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, texture_id.0),
                trace_id(self.client, self.device.0),
                String::from("texture"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateTextureInitialisationSteps {
                device: self.device,
                texture: texture_id,
                descriptor: texture_descriptor,
            },
        )?;
        // Step 15: Return t.
        Ok(texture)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createsampler>
    /// Content timeline steps:
    pub(crate) fn create_sampler(
        &self,
        descriptor: SamplerDescriptor<String>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuSampler, Types> {
        // Step 1: Let s be ! create a new WebGPU object(this, GPUSampler, descriptor).
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Step 3: Return s.
        // Note: the device-timeline validation and sampler slots (steps 1-4)
        // run in graphics handle_create_sampler; GpuSampler::create allocates the
        // object and sends the call.
        GpuSampler::create(self.client, self.device, &self.next_object, descriptor, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgrouplayout>
    /// Content timeline steps:
    pub(crate) fn create_bind_group_layout(
        &self,
        descriptor: BindGroupLayoutDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuBindGroupLayout, Types> {
        // Step 1: For each GPUBindGroupLayoutEntry entry in descriptor.entries: ...
        for entry in &descriptor.entries {
            if let BindingType::StorageTexture { format, .. } = entry.entry.ty {
                validate_texture_format_required_features(format, self.features, ec)?;
            }
        }
        // Step 2: Let layout be ! create a new WebGPU object(this, GPUBindGroupLayout, descriptor).
        let layout_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout_id))
        })?;
        let label = descriptor.label.clone();
        let layout = GpuBindGroupLayout::with_label(handle, label);
        // Step 3: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-5 run in graphics
        // handle_create_bind_group_layout.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, layout_id.0),
                trace_id(self.client, self.device.0),
                String::from("bindGroupLayout"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateBindGroupLayoutInitialisationSteps {
                device: self.device,
                layout: layout_id,
                descriptor,
            },
        )?;
        // Step 4: Return layout.
        Ok(layout)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createpipelinelayout>
    /// Content timeline steps:
    pub(crate) fn create_pipeline_layout(
        &self,
        descriptor: PipelineLayoutDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuPipelineLayout, Types> {
        // Step 1: Let pl be ! create a new WebGPU object(this, GPUPipelineLayout, descriptor).
        let layout_id = next_object_id(&self.next_object);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(layout_id))
        })?;
        let label = descriptor.label.clone();
        let layout = GpuPipelineLayout::new(handle, label);
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-7 run in graphics
        // handle_create_pipeline_layout.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, layout_id.0),
                trace_id(self.client, self.device.0),
                String::from("pipelineLayout"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreatePipelineLayoutInitialisationSteps {
                device: self.device,
                layout: layout_id,
                descriptor,
            },
        )?;
        // Step 3: Return pl.
        Ok(layout)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipeline>
    /// Content timeline steps:
    pub(crate) fn create_render_pipeline(
        &self,
        descriptor: RenderPipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuRenderPipeline, Types> {
        // Step 1: If descriptor.fragment is provided: For each non-null colorState of descriptor.fragment.targets: ? Validate texture format required features of colorState.format with this.[[device]].
        // Step 2: If descriptor.depthStencil is provided: ? Validate texture format required features of descriptor.depthStencil.format with this.[[device]].
        validate_render_pipeline_format_features(&descriptor, self.features, ec)?;
        // Step 3: Let pipeline be ! create a new WebGPU object(this, GPURenderPipeline, descriptor).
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
        // Step 4: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-9 run in graphics
        // handle_create_render_pipeline.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, pipeline_id.0),
                trace_id(self.client, self.device.0),
                String::from("renderPipeline"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateRenderPipelineInitialisationSteps {
                device: self.device,
                pipeline: pipeline_id,
                descriptor: Box::new(descriptor),
            },
        )?;
        // Step 5: Return pipeline.
        Ok(pipeline)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderbundleencoder>
    /// Content timeline steps:
    pub(crate) fn create_render_bundle_encoder(
        &self,
        descriptor: RenderBundleEncoderDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuRenderBundleEncoder, Types> {
        // Step 1: ? Validate texture format required features of each non-null element of descriptor.colorFormats with this.[[device]].
        for format in descriptor.color_formats.iter().flatten() {
            validate_texture_format_required_features(*format, self.features, ec)?;
        }
        // Step 2: If descriptor.depthStencilFormat is provided: ? Validate texture format required features of descriptor.depthStencilFormat with this.[[device]].
        if let Some(format) = descriptor.depth_stencil_format {
            validate_texture_format_required_features(format, self.features, ec)?;
        }
        // Step 3: Let e be ! create a new WebGPU object(this, GPURenderBundleEncoder, descriptor).
        let encoder_id = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        // Step 4: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline step 1 runs in graphics
        // handle_create_render_bundle_encoder.
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateRenderBundleEncoderInitialisationSteps {
                device: self.device,
                encoder: encoder_id,
                descriptor,
            },
        )?;
        // Step 5: Return e.
        Ok(GpuRenderBundleEncoder::new(
            self.client,
            self.device,
            encoder_id,
            Rc::clone(&self.next_object),
            label,
        ))
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createqueryset>
    /// Content timeline steps:
    pub(crate) fn create_query_set(
        &self,
        descriptor: QuerySetDescriptor<String>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuQuerySet, Types> {
        // Step 1: If descriptor.type is "timestamp", but "timestamp-query" is not enabled for this: Throw a TypeError.
        if matches!(descriptor.ty, QueryType::Timestamp)
            && !self.features.contains(Features::TIMESTAMP_QUERY)
        {
            return Err(ec.new_type_error("timestamp-query feature is not enabled"));
        }
        // Step 2: Let q be ! create a new WebGPU object(this, GPUQuerySet, descriptor).
        // Step 3: Set q.type to descriptor.type.
        // Step 4: Set q.count to descriptor.count.
        // Step 5: Issue the initialization steps on the Device timeline of this.
        // Step 6: Return q.
        // Note: GpuQuerySet::create allocates the object and sends the
        // device-timeline call.
        GpuQuerySet::create(self.client, self.device, &self.next_object, descriptor, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
    /// Content timeline steps:
    pub(crate) fn create_render_pipeline_async(
        &self,
        descriptor: RenderPipelineDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Note: These are the Content timeline steps of GPUDevice.createRenderPipelineAsync; the Device timeline initialization steps run in graphics handle_create_render_pipeline_async and the later Content timeline steps run in resolve_create_render_pipeline.
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the initialization steps on the Device timeline of this.
        // Note: format required-feature validation runs in graphics
        // build_render_pipeline so a failure rejects this promise with a
        // GPUPipelineError instead of throwing.
        let request = next_request_id(&self.next_request);
        let pipeline = next_object_id(&self.next_object);
        let label = descriptor.label.clone();
        log_tla_event(
            ec,
            "WebGPU",
            "CreateRenderPipelineAsyncCall",
            vec![
                trace_id(self.client, request.0),
                trace_id(self.client, self.device.0),
                trace_id(self.client, pipeline.0),
                trace_client(self.client),
            ],
        );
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
            DeviceTimeline::CreateRenderPipelineAsyncInitialisationSteps {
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
    /// Content timeline steps:
    pub(crate) fn create_command_encoder(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuCommandEncoder, Types> {
        // Step 1: Let e be ! create a new WebGPU object(this, GPUCommandEncoder, descriptor).
        let encoder_id = next_object_id(&self.next_object);
        let encoder = GpuCommandEncoder::new(
            self.client,
            self.device,
            encoder_id,
            Rc::clone(&self.next_object),
            label,
        );
        // Step 2: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline step 1 (device not lost) runs in graphics
        // handle_create_command_encoder.
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateCommandEncoderInitialisationSteps {
                device: self.device,
                encoder: encoder_id,
            },
        )?;
        // Step 3: Return e.
        Ok(encoder)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
    /// Content timeline steps:
    pub(crate) fn push_error_scope(
        &self,
        filter: ErrorFilter,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this.
        // Note: device-timeline steps 1-3 run in graphics
        // handle_push_error_scope.
        let filter_name = match filter {
            ErrorFilter::Validation => "validation",
            ErrorFilter::OutOfMemory => "out-of-memory",
            ErrorFilter::Internal => "internal",
        };
        log_tla_event(
            ec,
            "WebGPU",
            "PushErrorScopeCall",
            vec![
                trace_id(self.client, self.device.0),
                String::from(filter_name),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::PushErrorScopeSubsequentSteps {
                device: self.device,
                filter,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
    /// Content timeline steps:
    pub(crate) fn pop_error_scope(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Note: These are the Content timeline steps of GPUDevice.popErrorScope; the Device timeline check steps run in graphics handle_pop_error_scope and the later Content timeline steps run in resolve_pop_error_scope.
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the check steps on the Device timeline of this.
        let request = next_request_id(&self.next_request);
        log_tla_event(
            ec,
            "WebGPU",
            "PopErrorScopeCall",
            vec![
                trace_id(self.client, request.0),
                trace_id(self.client, self.device.0),
                trace_client(self.client),
            ],
        );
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
            DeviceTimeline::PopErrorScopeCheckSteps {
                device: self.device,
                request,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
    /// Content timeline steps:
    pub(crate) fn resolve_pop_error_scope(
        global_scope: &GlobalScope,
        request: RequestId,
        result: ErrorScopeResult,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let pending =
            global_scope.take_webgpu_pending_required(request, ec, "GPUDevice.popErrorScope");
        let WebGpuPending::ErrorScope { resolvers, .. } = &pending else {
            panic!(
                "WebGPU GPUDevice.popErrorScope reply for request {} matched a different pending variant",
                request.0
            );
        };
        let client = global_scope
            .webgpu_client_id()
            .expect("WebGPU popErrorScope reply requires a client id");
        // Note: These are the content timeline steps issued by Device timeline step 5 (and the lost / empty-stack short-circuit content timeline steps) of GPUDevice.popErrorScope.
        let outcome = match &result {
            ErrorScopeResult::OperationError => "rejected",
            ErrorScopeResult::Error(_) => "resolved",
        };
        log_tla_event(
            ec,
            "WebGPU",
            "Settle",
            vec![
                trace_id(client, request.0),
                String::from(outcome),
                trace_client(client),
            ],
        );
        match result {
            ErrorScopeResult::Error(Some(data)) => {
                // Step 1: Resolve promise with error.
                let error_object = create_gpu_error(&data, ec)?;
                resolvers.resolve(error_object, ec).map(|_| ())
            }
            ErrorScopeResult::Error(None) => {
                // Step 1.1.1: Resolve promise with null.
                resolvers.resolve(ec.value_null(), ec).map(|_| ())
            }
            ErrorScopeResult::OperationError => {
                // Step 2.1: Reject promise with an OperationError.
                let reason = dom_exception_named_value("OperationError", "", ec);
                resolvers.reject(reason, ec).map(|_| ())
            }
        }
    }

    /// <https://www.w3.org/TR/webgpu/#lose-the-device>
    /// Device timeline steps:
    pub(crate) fn resolve_lost_device(
        global_scope: &GlobalScope,
        device: ObjectId,
        reason: DeviceLostReason,
        message: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Note: This runs the content timeline steps issued by step 2 (Device timeline) of lose the device.
        // Step 1: Invalidate device.
        // Note: the graphics process invalidates the device before sending the lost-device reply.
        // Step 2: Issue the following steps on the content timeline of device.[[content device]]:
        // Step 2.1: Resolve device.lost with a new GPUDeviceLostInfo with reason set to reason and message set to an implementation-defined value.
        let device_domain = device_by_id(ec, device)?
            .unwrap_or_else(|| panic!("WebGPU DeviceLost reply for unknown device {}", device.0));
        let resolvers = device_domain
            .take_lost_resolvers(ec)
            .expect("WebGPU DeviceLost reply has already settled device.lost");
        let reason_string = match reason {
            DeviceLostReason::Destroyed => "destroyed",
            DeviceLostReason::Unknown => "unknown",
        };
        log_tla_event(
            ec,
            "WebGPU",
            "DeviceLostResolved",
            vec![
                trace_id(device_domain.client, device.0),
                String::from(reason_string),
                trace_client(device_domain.client),
            ],
        );
        let lost_info = GpuDeviceLostInfo::new(String::from(reason_string), message);
        let lost_value = create_interface_value::<Types, GpuDeviceLostInfo>(lost_info, ec)?;
        resolvers.resolve(lost_value, ec)?;
        // Step 3: Complete any outstanding steps that are waiting until device becomes lost.
        // Note: the other operations waiting on a timeline event complete in
        // the graphics process through `listen_for_timeline_event`, which sends
        // their content-timeline replies after this device-lost reply.
        global_scope.clear_webgpu_cancelled_maps_for_device(device);
        let pending = global_scope.take_webgpu_pending_for_device_matching(device, ec, |pending| {
            matches!(pending, WebGpuPending::Map { .. })
        });
        for entry in &pending {
            let WebGpuPending::Map {
                state,
                resolvers,
                request,
                ..
            } = entry
            else {
                panic!("WebGPU device-loss pending filter selected a non-map entry");
            };
            let current = {
                let state = state.borrow();
                state.pending_map == Some(*request)
            };
            assert!(
                current,
                "WebGPU DeviceLost reply found a pending map request whose buffer already cancelled it"
            );
            {
                let mut state = state.borrow_mut();
                state.pending_map = None;
                state.map_state = MapState::Unmapped;
                state.mapping = None;
            }
            let client = state.borrow().client;
            let resolvers = resolvers.clone();
            log_tla_event(
                ec,
                "WebGPU",
                "Settle",
                vec![
                    trace_id(client, request.0),
                    String::from("rejected"),
                    trace_client(client),
                ],
            );
            let abort = abort_error(ec);
            resolvers.reject(abort, ec)?;
        }
        Ok(())
    }

    /// <https://www.w3.org/TR/webgpu/#eventdef-gpudevice-uncapturederror>
    pub(crate) fn dispatch_uncaptured_error(
        &self,
        error: GpuErrorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Note: These are the content timeline steps issued by step 1.1 (Device timeline) of dispatch error.
        // When a GPUError is generated that is not observed by any GPU error scope, the user agent may fire an event named uncapturederror at a GPUDevice using GPUUncapturedErrorEvent.
        let kind = match error.kind {
            GpuErrorKind::Validation => "validation",
            GpuErrorKind::OutOfMemory => "out-of-memory",
            GpuErrorKind::Internal => "internal",
        };
        log_tla_event(
            ec,
            "WebGPU",
            "UncapturedError",
            vec![
                trace_id(self.client, self.device.0),
                kind.to_owned(),
                trace_client(self.client),
            ],
        );
        let error_value = create_gpu_error(&error, ec)?;
        let event_domain = GpuUncapturedErrorEvent::new(error_value, 0.0, ec);
        let event_value =
            create_interface_value::<Types, GpuUncapturedErrorEvent>(event_domain, ec)?;
        let event_object = Types::value_as_object(&event_value)
            .ok_or_else(|| ec.new_type_error("uncapturederror event is not an object"))?;
        let event = ec
            .with_object_any(&event_object)
            .and_then(|data| data.downcast_ref::<GpuUncapturedErrorEvent>().cloned())
            .ok_or_else(|| ec.new_type_error("uncapturederror event has no platform data"))?;
        dispatch_with_target_override(ec, &self.event_target, &event.event, None)?;
        Ok(())
    }

    pub(crate) fn resolve_uncaptured_error(
        device_id: ObjectId,
        error: GpuErrorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let device = device_by_id(ec, device_id)?.unwrap_or_else(|| {
            panic!("WebGPU uncaptured error for unknown device {}", device_id.0)
        });
        device.dispatch_uncaptured_error(error, ec)
    }
}

/// Find the GPUDevice platform data for an object id in this realm.
pub(crate) fn device_by_id(
    ec: &mut dyn ExecutionContext<Types>,
    device_id: ObjectId,
) -> Completion<Option<GpuDevice>, Types> {
    with_global_scope(ec, |global_scope, ec| {
        Ok(global_scope.webgpu_device(device_id, ec))
    })
}

/// Register a newly created GPUDevice's platform data for reply dispatch.
pub(crate) fn register_device(
    device: GpuDevice,
    device_id: ObjectId,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, ec| {
        global_scope.register_webgpu_device(device_id, device, ec);
        Ok(())
    })
}
