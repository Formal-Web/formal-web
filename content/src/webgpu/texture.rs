use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{ClientId, DeviceTimeline, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::{
    Extent3d, Features, TexelCopyTextureInfo, TextureAspect, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDescriptor,
};

use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::colors_and_vectors::{GpuExtent3d, GpuOrigin3d};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::{send_call, trace_client, trace_id, validate_texture_format_required_features};

/// <https://www.w3.org/TR/webgpu/#dictdef-gputexturedescriptor>
pub(crate) struct GpuTextureDescriptor {
    /// The label for the texture.
    pub(crate) label: String,
    /// The size of the texture, preserving whether it came from a sequence.
    pub(crate) size: GpuExtent3d,
    /// The number of mip levels.
    pub(crate) mip_level_count: u32,
    /// The sample count.
    pub(crate) sample_count: u32,
    /// The texture dimension.
    pub(crate) dimension: TextureDimension,
    /// The texture format.
    pub(crate) format: TextureFormat,
    /// The allowed usages.
    pub(crate) usage: TextureUsages,
    /// The allowed view formats.
    pub(crate) view_formats: Vec<TextureFormat>,
}

impl GpuTextureDescriptor {
    pub(crate) fn to_texture_descriptor(&self) -> TextureDescriptor<String, Vec<TextureFormat>> {
        TextureDescriptor {
            label: self.label.clone(),
            size: self.size.to_extent3d(),
            mip_level_count: self.mip_level_count,
            sample_count: self.sample_count,
            dimension: self.dimension,
            format: self.format,
            usage: self.usage,
            view_formats: self.view_formats.clone(),
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gputexelcopytextureinfo>
pub(crate) struct GpuTexelCopyTextureInfo {
    /// The texture object id.
    pub(crate) texture: ObjectId,
    /// The mip level.
    pub(crate) mip_level: u32,
    /// The origin, preserving whether it came from a sequence.
    pub(crate) origin: GpuOrigin3d,
    /// The texture aspect.
    pub(crate) aspect: TextureAspect,
}

impl GpuTexelCopyTextureInfo {
    pub(crate) fn to_texel_copy_texture_info(&self) -> TexelCopyTextureInfo<ObjectId> {
        TexelCopyTextureInfo {
            texture: self.texture,
            mip_level: self.mip_level,
            origin: self.origin.to_origin3d(),
            aspect: self.aspect,
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-validate-swizzle-string>
/// Content timeline steps:
pub(crate) fn validate_swizzle_string(
    swizzle: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    // Step 1: If swizzle does not match the [ECMAScript] regexp ^[rgba01]{4}$:
    if swizzle.len() != 4
        || !swizzle
            .bytes()
            .all(|character| matches!(character, b'r' | b'g' | b'b' | b'a' | b'0' | b'1'))
    {
        // Step 1.1: Throw a TypeError.
        return Err(ec.new_type_error("invalid swizzle"));
    }
    Ok(())
}

/// <https://www.w3.org/TR/webgpu/#gputextureview>
#[gc_struct]
pub(crate) struct GpuTextureView {
    /// The IPC handle for the backend texture view object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuTextureView {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuTextureView {
    pub(crate) fn new(handle: ObjectHandle, label: String) -> Self {
        Self {
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gputexture>
#[gc_struct]
pub(crate) struct GpuTexture {
    /// The WebGPU client this texture belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// The allocator for object ids created through this texture.
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The IPC handle for the backend texture object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// The texture's size (`width`, `height`, `depthOrArrayLayers`).
    #[ignore_trace]
    size: Extent3d,
    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-miplevelcount>
    #[ignore_trace]
    mip_level_count: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-samplecount>
    #[ignore_trace]
    sample_count: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-dimension>
    #[ignore_trace]
    dimension: TextureDimension,
    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-format>
    #[ignore_trace]
    format: TextureFormat,
    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-usage>
    #[ignore_trace]
    usage: TextureUsages,
    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-destroyed-slot>
    #[ignore_trace]
    destroyed: Rc<Cell<bool>>,
    /// The owning device's enabled features.
    #[ignore_trace]
    features: Features,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuTexture {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuTexture {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        next_object: Rc<Cell<usize>>,
        handle: ObjectHandle,
        descriptor: &TextureDescriptor<String, Vec<TextureFormat>>,
        features: Features,
    ) -> Self {
        Self {
            client,
            device,
            next_object,
            handle,
            size: descriptor.size,
            mip_level_count: descriptor.mip_level_count,
            sample_count: descriptor.sample_count,
            dimension: descriptor.dimension,
            format: descriptor.format,
            usage: descriptor.usage,
            destroyed: Rc::new(Cell::new(false)),
            features,
            label: Rc::new(RefCell::new(descriptor.label.clone())),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-width>
    pub(crate) fn width(&self) -> u32 {
        // The width attribute getter steps are to return this's width.
        self.size.width
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-height>
    pub(crate) fn height(&self) -> u32 {
        // The height attribute getter steps are to return this's height.
        self.size.height
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-depthorarraylayers>
    pub(crate) fn depth_or_array_layers(&self) -> u32 {
        // The depthOrArrayLayers attribute getter steps are to return this's depthOrArrayLayers.
        self.size.depth_or_array_layers
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-miplevelcount>
    pub(crate) fn mip_level_count(&self) -> u32 {
        // The mipLevelCount attribute getter steps are to return this's mipLevelCount.
        self.mip_level_count
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-samplecount>
    pub(crate) fn sample_count(&self) -> u32 {
        // The sampleCount attribute getter steps are to return this's sampleCount.
        self.sample_count
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-dimension>
    pub(crate) fn dimension(&self) -> TextureDimension {
        // The dimension attribute getter steps are to return this's dimension.
        self.dimension
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-format>
    pub(crate) fn format(&self) -> TextureFormat {
        // The format attribute getter steps are to return this's format.
        self.format
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-usage>
    pub(crate) fn usage(&self) -> u32 {
        // The usage attribute getter steps are to return this's usage.
        self.usage.bits()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-createview>
    /// Content timeline steps:
    pub(crate) fn create_view(
        &self,
        descriptor: TextureViewDescriptor<String>,
        swizzle: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuTextureView, Types> {
        // Step 1: ? Validate texture format required features of descriptor.format with this.[[device]].
        if let Some(format) = descriptor.format {
            validate_texture_format_required_features(format, self.features, ec)?;
        }
        // Step 2: ? Validate swizzle string of descriptor.swizzle.
        validate_swizzle_string(&swizzle, ec)?;
        // Step 3: Let view be ! create a new WebGPU object(this, GPUTextureView, descriptor).
        let view_id = ObjectId(self.next_object.get());
        self.next_object.set(view_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(view_id))
        })?;
        let label = descriptor.label.clone();
        // Step 4: Issue the initialization steps on the Device timeline of this.
        // Note: device-timeline steps 1-6 run in graphics
        // handle_create_texture_view.
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, view_id.0),
                trace_id(self.client, self.device.0),
                String::from("textureView"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateTextureViewInitialisationSteps {
                device: self.device,
                texture: self.handle.id(),
                view: view_id,
                descriptor,
                swizzle,
            },
        )?;
        // Step 5: Return view.
        Ok(GpuTextureView::new(handle, label))
    }

    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.get()
    }

    pub(crate) fn default_view_id(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<ObjectId, Types> {
        let view_id = ObjectId(self.next_object.get());
        self.next_object.set(view_id.0 + 1);
        let descriptor = TextureViewDescriptor {
            label: String::new(),
            format: None,
            dimension: None,
            usage: None,
            aspect: TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
        };
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, view_id.0),
                trace_id(self.client, self.device.0),
                String::from("textureView"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::CreateTextureViewInitialisationSteps {
                device: self.device,
                texture: self.handle.id(),
                view: view_id,
                descriptor,
                swizzle: String::from("rgba"),
            },
        )?;
        Ok(view_id)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
    /// Content timeline steps:
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the device timeline.
        // Note: only the first destroy has an effect; the device-timeline step
        // runs in graphics handle_destroy_texture.
        if self.destroyed.replace(true) {
            return Ok(());
        }
        let texture = self.handle.id();
        log_tla_event(
            ec,
            "WebGPU",
            "TextureDestroyCall",
            vec![trace_id(self.client, texture.0), trace_client(self.client)],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::TextureDestroySubsequentSteps { texture },
        )
    }
}
