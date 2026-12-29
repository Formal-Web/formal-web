use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};
use wgpu_types::{
    Extent3d, TextureAspect, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor,
};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::send_call;
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;

/// <https://www.w3.org/TR/webgpu/#dictdef-gputexturedescriptor>
pub(crate) struct GpuTextureDescriptor {
    pub(crate) descriptor: TextureDescriptor<String, Vec<TextureFormat>>,
    // Note: carries the device-timeline `usage` validation result to the backend.
    pub(crate) invalid_usage: bool,
}

/// <https://www.w3.org/TR/webgpu/#gputextureview>
#[gc_struct]
pub(crate) struct GpuTextureView {
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) device: ObjectId,
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    #[ignore_trace]
    size: Extent3d,
    #[ignore_trace]
    mip_level_count: u32,
    #[ignore_trace]
    sample_count: u32,
    #[ignore_trace]
    dimension: TextureDimension,
    #[ignore_trace]
    format: TextureFormat,
    #[ignore_trace]
    usage: TextureUsages,
    #[ignore_trace]
    destroyed: Rc<Cell<bool>>,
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
    pub(crate) fn create_view(
        &self,
        descriptor: TextureViewDescriptor<String>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        // Step 1: Let view be ! create a new WebGPU object(this.[[device]], GPUTextureView, descriptor).
        let view_id = ObjectId(self.next_object.get());
        self.next_object.set(view_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(view_id))
        })?;
        let label = descriptor.label.clone();
        // Step 2: Issue the initialization steps on the Device timeline of this.[[device]].
        send_call(
            ec,
            self.client,
            Call::CreateTextureView {
                device: self.device,
                texture: self.handle.id(),
                view: view_id,
                descriptor,
            },
        )?;
        // Step 3: Return view.
        let view = GpuTextureView::new(handle, label);
        create_interface_instance::<Types, GpuTextureView>(view, ec)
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
        send_call(
            ec,
            self.client,
            Call::CreateTextureView {
                device: self.device,
                texture: self.handle.id(),
                view: view_id,
                descriptor,
            },
        )?;
        Ok(view_id)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // The destroy() method steps are:
        // 1. Issue the following steps on the Device timeline of this: destroy this.
        // Note: only the first destroy has an effect.
        if self.destroyed.replace(true) {
            return Ok(());
        }
        send_call(
            ec,
            self.client,
            Call::DestroyTexture {
                texture: self.handle.id(),
            },
        )
    }
}
