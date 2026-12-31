use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    ClientId, DebugGroupAction, DeviceTimeline, ObjectId, RenderBundleEncoderAction,
    RenderBundleEncoderDescriptorData, RenderOp,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::IndexFormat;

use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::bind_group::GpuBindGroup;
use crate::webgpu::buffer::GpuBuffer;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::pipeline::GpuRenderPipeline;
use crate::webgpu::{send_call, trace_client, trace_id};
use crate::webidl::AllowSharedBufferSource;
use crate::webidl::buffer_source::typed_array_element_byte_size;
use crate::webidl::dom_exception::dom_exception_named_value;

pub(crate) type RenderBundleEncoderDescriptor = RenderBundleEncoderDescriptorData;

/// <https://www.w3.org/TR/webgpu/#gpurenderbundle>
#[gc_struct]
pub(crate) struct GpuRenderBundle {
    /// The IPC handle for the backend render bundle object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuRenderBundle {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuRenderBundle {
    pub(crate) fn new(handle: ObjectHandle, label: String) -> Self {
        Self {
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gpurenderbundleencoder>
#[gc_struct]
pub(crate) struct GpuRenderBundleEncoder {
    /// The WebGPU client this encoder belongs to.
    #[ignore_trace]
    client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    device: ObjectId,
    /// The backend render bundle encoder object id.
    #[ignore_trace]
    encoder: ObjectId,
    /// The allocator for object ids created through this encoder.
    #[ignore_trace]
    next_object: Rc<Cell<usize>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuRenderBundleEncoder {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuRenderBundleEncoder {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        encoder: ObjectId,
        next_object: Rc<Cell<usize>>,
        label: String,
    ) -> Self {
        Self {
            client,
            device,
            encoder,
            next_object,
            label: Rc::new(RefCell::new(label)),
        }
    }

    fn record(&self, ec: &mut dyn ExecutionContext<Types>, op: RenderOp) -> Completion<(), Types> {
        send_call(
            ec,
            self.client,
            DeviceTimeline::RenderBundleEncoderSubsequentSteps {
                encoder: self.encoder,
                action: RenderBundleEncoderAction::Record(op),
            },
        )
    }

    fn debug_group(
        &self,
        action: DebugGroupAction,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        send_call(
            ec,
            self.client,
            DeviceTimeline::RenderBundleEncoderSubsequentSteps {
                encoder: self.encoder,
                action: RenderBundleEncoderAction::DebugGroup(action),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setpipeline>
    /// Content timeline steps:
    pub(crate) fn set_pipeline(
        &self,
        pipeline: GpuRenderPipeline,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let id = pipeline.handle.id();
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; pipeline
        // compatibility validation runs in the graphics process.
        self.record(ec, RenderOp::SetPipeline(id))
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubindingcommandsmixin-setbindgroup>
    /// Content timeline steps:
    pub(crate) fn set_bind_group(
        &self,
        index: u32,
        group: Option<GpuBindGroup>,
        offsets: Vec<u32>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let group = group.map(|group| group.handle.id());
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; the
        // index < maxBindGroups and remaining dynamic-offset and binding
        // validation run in the graphics process.
        self.record(
            ec,
            RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setvertexbuffer>
    /// Content timeline steps:
    pub(crate) fn set_vertex_buffer(
        &self,
        slot: u32,
        buffer: Option<GpuBuffer>,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.map(|buffer| buffer.handle.id());
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; the
        // slot < maxVertexBuffers and remaining range and buffer validation
        // run in the graphics process.
        self.record(
            ec,
            RenderOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setindexbuffer>
    /// Content timeline steps:
    pub(crate) fn set_index_buffer(
        &self,
        buffer: GpuBuffer,
        format: IndexFormat,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; index-buffer
        // validation runs in the graphics process.
        self.record(
            ec,
            RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-draw>
    /// Content timeline steps:
    pub(crate) fn draw(
        &self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; draw validation and
        // drawCount tracking run in the graphics process.
        self.record(
            ec,
            RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindexed>
    /// Content timeline steps:
    pub(crate) fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; draw validation and
        // drawCount tracking run in the graphics process.
        self.record(
            ec,
            RenderOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindirect>
    /// Content timeline steps:
    pub(crate) fn draw_indirect(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; indirect-buffer
        // validation and drawCount tracking run in the graphics process.
        self.record(ec, RenderOp::DrawIndirect { buffer, offset })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindexedindirect>
    /// Content timeline steps:
    pub(crate) fn draw_indexed_indirect(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process checks the encoder has not finished; indirect-buffer
        // validation and drawCount tracking run in the graphics process.
        self.record(ec, RenderOp::DrawIndexedIndirect { buffer, offset })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    /// Content timeline steps:
    pub(crate) fn push_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the stack stores only the nesting depth; labels are not retained.
        self.debug_group(DebugGroupAction::Push, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    /// Content timeline steps:
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        self.debug_group(DebugGroupAction::Pop, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    /// Content timeline steps:
    pub(crate) fn insert_debug_marker(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this.[[device]].
        self.debug_group(DebugGroupAction::Insert, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubindingcommandsmixin-setimmediates>
    /// Content timeline steps:
    pub(crate) fn set_immediates(
        &self,
        range_offset: u32,
        data: AllowSharedBufferSource,
        data_offset: Option<u64>,
        data_size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: If data is an ArrayBuffer or DataView, let the element type be "byte".
        // Otherwise, data is a TypedArray; let the element type be the type of the TypedArray.
        let element_size = match &data {
            AllowSharedBufferSource::TypedArray(typed_array) => typed_array_element_byte_size(
                ec.typed_array_element_type(typed_array)
                    .expect("typed array has an element type"),
            ),
            _ => 1,
        };
        // Step 2: Let dataElementCount be the size of data, in elements.
        let data_element_count = (data.byte_length(ec)? as u64) / element_size;
        // Step 3: If dataSize is missing,
        // let contentsSize be dataElementCount − dataOffset.
        // Otherwise, let contentsSize be dataSize.
        let data_offset = data_offset.unwrap_or(0);
        let contents_size = match data_size {
            Some(size) => size,
            None => data_element_count
                .checked_sub(data_offset)
                .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?,
        };
        // Step 4: If any of the following conditions are unsatisfied,
        // throw an OperationError and return.
        let contents_bytes = contents_size
            .checked_mul(element_size)
            .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?;
        let end_element = data_offset
            .checked_add(contents_size)
            .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?;
        if end_element > data_element_count || contents_bytes % 4 != 0 {
            return Err(dom_exception_named_value("OperationError", "", ec));
        }
        // Step 5: Let dataContents be a copy of the bytes held by the buffer source data.
        let data_contents = data.get_a_copy_of_the_buffer_source(ec)?;
        // Step 6: Let contents be the contentsSize elements of dataContents starting at an offset of dataOffset elements.
        let start = usize::try_from(data_offset.saturating_mul(element_size))
            .map_err(|_| dom_exception_named_value("OperationError", "", ec))?;
        let length = usize::try_from(contents_bytes)
            .map_err(|_| dom_exception_named_value("OperationError", "", ec))?;
        let end = start
            .checked_add(length)
            .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?;
        if end > data_contents.len() {
            return Err(dom_exception_named_value("OperationError", "", ec));
        }
        let contents = data_contents[start..end].to_vec();
        // Step 7: Let contentsBytes be contentsSize converted to bytes.
        let contents_bytes = contents.len();
        // Step 8: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: device-timeline steps 1-3 run in the graphics process.
        self.record(
            ec,
            RenderOp::SetImmediates {
                offset: range_offset,
                data: contents[..contents_bytes].to_vec(),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderbundleencoder-finish>
    /// Content timeline steps:
    pub(crate) fn finish(
        &self,
        descriptor_label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuRenderBundle, Types> {
        // Step 1: Let renderBundle be a new GPURenderBundle.
        // Step 2: Issue the finish steps on the Device timeline of this.[[device]].
        // Note: the device-timeline finish steps run in graphics
        // handle_finish_render_bundle; the script object is traced whether or
        // not validation succeeds.
        let bundle_id = ObjectId(self.next_object.get());
        self.next_object.set(bundle_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(bundle_id))
        })?;
        let label = if descriptor_label.is_empty() {
            self.label.borrow().clone()
        } else {
            descriptor_label
        };
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(self.client, bundle_id.0),
                trace_id(self.client, self.device.0),
                String::from("renderBundle"),
                String::from("false"),
                trace_client(self.client),
            ],
        );
        send_call(
            ec,
            self.client,
            DeviceTimeline::FinishRenderBundleFinishSteps {
                device: self.device,
                encoder: self.encoder,
                bundle: bundle_id,
            },
        )?;
        // Step 3: Return renderBundle.
        Ok(GpuRenderBundle::new(handle, label))
    }
}
