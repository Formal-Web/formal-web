use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    Call, ClientId, CommandEncoderAction, ComputeOp, DebugGroupAction, EncoderOp, ObjectId,
    RenderOp, RenderPassDescriptorData, RenderPassTimestampWritesData,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, TypedArrayElementType};
use wgpu_types::{Extent3d, IndexFormat, TexelCopyBufferInfo, TexelCopyTextureInfo};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::{GpuObjectBase, typed_array_element_byte_size};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pipeline::GpuComputePipeline;
use crate::webgpu::pipeline::GpuRenderPipeline;
use crate::webgpu::query_set::GpuQuerySet;
use crate::webgpu::{bind_group::GpuBindGroup, buffer::GpuBuffer};
use crate::webgpu::{send_call, trace_create_object};
use crate::webidl::AllowSharedBufferSource;
use crate::webidl::dom_exception::dom_exception_named_value;

/// <https://www.w3.org/TR/webgpu/#dictdef-gpucomputepasstimestampwrites>
pub(crate) struct ComputePassTimestampWrites {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepasstimestampwrites-queryset>
    pub(crate) query_set: GpuQuerySet,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepasstimestampwrites-beginningofpasswriteindex>
    pub(crate) beginning_of_pass_write_index: Option<u32>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepasstimestampwrites-endofpasswriteindex>
    pub(crate) end_of_pass_write_index: Option<u32>,
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpucomputepassdescriptor>
pub(crate) struct ComputePassDescriptor {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectdescriptorbase-label>
    pub(crate) label: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassdescriptor-timestampwrites>
    pub(crate) timestamp_writes: Option<ComputePassTimestampWrites>,
}

/// <https://www.w3.org/TR/webgpu/#gpucommandencoder>
#[gc_struct]
pub(crate) struct GpuCommandEncoder {
    /// The WebGPU client the encoder belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// The backend command encoder object id.
    #[ignore_trace]
    encoder: ObjectId,
    /// The allocator for object ids created through this encoder.
    #[ignore_trace]
    next_object: Rc<Cell<usize>>,
    /// The allocator for pass ids within this encoder.
    #[ignore_trace]
    next_pass: Rc<Cell<usize>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuCommandEncoder {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuCommandEncoder {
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
            next_pass: Rc::new(Cell::new(1)),
            label: Rc::new(RefCell::new(label)),
        }
    }

    fn next_pass_id(&self) -> ObjectId {
        let id = self.next_pass.get();
        self.next_pass.set(id + 1);
        ObjectId(id)
    }

    fn send_action(
        &self,
        action: CommandEncoderAction,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        send_call(
            ec,
            self.client,
            Call::CommandEncoderAction {
                encoder: self.encoder,
                action,
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-begincomputepass>
    pub(crate) fn begin_compute_pass(
        &self,
        descriptor: ComputePassDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuComputePassEncoder, Types> {
        // Step 1 (Content timeline): Let pass be a new GPUComputePassEncoder object.
        // Step 2 (Content timeline): Issue the initialization steps on the Device timeline of this.
        // Step 3 (Content timeline): Return pass.
        // Note: device-timeline steps 1-4 run in graphics handle_command_encoder_action.
        let pass = self.next_pass_id();
        let client = self.client;
        let label = descriptor.label;
        let timestamp_writes =
            descriptor
                .timestamp_writes
                .map(|timestamp_writes| RenderPassTimestampWritesData {
                    query_set: timestamp_writes.query_set.handle.id(),
                    beginning_of_pass_write_index: timestamp_writes.beginning_of_pass_write_index,
                    end_of_pass_write_index: timestamp_writes.end_of_pass_write_index,
                });
        self.send_action(
            CommandEncoderAction::BeginComputePass {
                pass,
                timestamp_writes,
            },
            ec,
        )?;
        Ok(GpuComputePassEncoder {
            encoder: self.encoder,
            pass,
            client,
            label: Rc::new(RefCell::new(label)),
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-beginrenderpass>
    pub(crate) fn begin_render_pass(
        &self,
        descriptor: RenderPassDescriptorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuRenderPassEncoder, Types> {
        // Step 1 (Content timeline): For each non-null colorAttachment in descriptor.colorAttachments:
        // Step 1.1 (Content timeline): If colorAttachment.clearValue is provided:
        // Step 1.1.1 (Content timeline): ? validate GPUColor shape(colorAttachment.clearValue).
        // Step 2 (Content timeline): Let pass be a new GPURenderPassEncoder object.
        // Step 3 (Content timeline): Issue the initialization steps on the Device timeline of this.
        // Step 4 (Content timeline): Return pass.
        // Note: the attachment, depth/stencil, layout, timestamp and draw-count
        // device-timeline steps run in graphics handle_command_encoder_action.
        let pass = self.next_pass_id();
        let client = self.client;
        let label = descriptor.label.clone();
        self.send_action(
            CommandEncoderAction::BeginRenderPass {
                pass,
                descriptor: Box::new(descriptor),
            },
            ec,
        )?;
        Ok(GpuRenderPassEncoder {
            encoder: self.encoder,
            pass,
            client,
            label: Rc::new(RefCell::new(label)),
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-copybuffertobuffer-source-sourceoffset-destination-destinationoffset-size>
    pub(crate) fn copy_buffer_to_buffer(
        &self,
        source: GpuBuffer,
        source_offset: u64,
        destination: GpuBuffer,
        destination_offset: u64,
        size: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If size is undefined, set it to source.size − sourceOffset.
        // Step 3 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 4 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline when executed.
        // Step 1 (Queue timeline): Copy size bytes of source, beginning at sourceOffset, into destination, beginning at destinationOffset.
        // Note: the binding requires all five arguments, so size is always
        // provided; handle_command_encoder_action validates the encoder state
        // and enqueues the operation, whose validation and queue-timeline copy
        // run in the graphics process at handle_finish and submit.
        let source = source.state.borrow().buffer;
        let destination = destination.state.borrow().buffer;
        self.send_action(
            CommandEncoderAction::RecordOp(EncoderOp::CopyBufferToBuffer {
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            }),
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-copybuffertotexture>
    pub(crate) fn copy_buffer_to_texture(
        &self,
        source: TexelCopyBufferInfo<ObjectId>,
        destination: TexelCopyTextureInfo<ObjectId>,
        copy_size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): ? validate GPUOrigin3D shape(destination.origin).
        // Step 2 (Content timeline): ? validate GPUExtent3D shape(copySize).
        // Step 3 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]]:
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 4 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 5 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline when executed.
        // Note: the shape checks are not performed here; handle_command_encoder_action validates
        // the encoder state and enqueues the operation, whose validation and
        // queue-timeline texel copy run in the graphics process.
        self.send_action(
            CommandEncoderAction::RecordOp(EncoderOp::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            }),
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-copytexturetobuffer>
    pub(crate) fn copy_texture_to_buffer(
        &self,
        source: TexelCopyTextureInfo<ObjectId>,
        destination: TexelCopyBufferInfo<ObjectId>,
        copy_size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): ? validate GPUOrigin3D shape(source.origin).
        // Step 2 (Content timeline): ? validate GPUExtent3D shape(copySize).
        // Step 3 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]]:
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 4 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 5 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline when executed.
        // Note: the shape checks are not performed here; handle_command_encoder_action validates
        // the encoder state and enqueues the operation, whose validation and
        // queue-timeline texel copy run in the graphics process.
        self.send_action(
            CommandEncoderAction::RecordOp(EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            }),
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-copytexturetotexture>
    pub(crate) fn copy_texture_to_texture(
        &self,
        source: TexelCopyTextureInfo<ObjectId>,
        destination: TexelCopyTextureInfo<ObjectId>,
        copy_size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): ? validate GPUOrigin3D shape(source.origin).
        // Step 2 (Content timeline): ? validate GPUOrigin3D shape(destination.origin).
        // Step 3 (Content timeline): ? validate GPUExtent3D shape(copySize).
        // Step 4 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]]:
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline when executed.
        // Note: the shape checks are not performed here; handle_command_encoder_action validates
        // the encoder state and enqueues the operation, whose validation and
        // queue-timeline texel copy run in the graphics process.
        self.send_action(
            CommandEncoderAction::RecordOp(EncoderOp::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            }),
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-clearbuffer>
    pub(crate) fn clear_buffer(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If size is missing, set size to max(0, buffer.size - offset).
        // Step 3 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 4 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline when executed.
        // Step 1 (Queue timeline): Set size bytes of buffer to 0 starting at offset.
        // Note: handle_command_encoder_action validates the encoder state and
        // enqueues the operation; the size default, validation and
        // queue-timeline zero fill run in the graphics process.
        self.send_action(
            CommandEncoderAction::RecordOp(EncoderOp::ClearBuffer {
                buffer: buffer.state.borrow().buffer,
                offset,
                size,
            }),
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-resolvequeryset>
    pub(crate) fn resolve_query_set(
        &self,
        query_set: GpuQuerySet,
        first_query: u32,
        query_count: u32,
        destination: GpuBuffer,
        destination_offset: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline when executed.
        // Note: handle_command_encoder_action validates the encoder state and
        // enqueues the operation; the query-set validation and queue-timeline
        // resolution run in the graphics process.
        let query_set = query_set.handle.id();
        let destination = destination.state.borrow().buffer;
        self.send_action(
            CommandEncoderAction::RecordOp(EncoderOp::ResolveQuerySet {
                query_set,
                first_query,
                query_count,
                destination,
                destination_offset,
            }),
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    pub(crate) fn push_debug_group(
        &self,
        _label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
        // Note: the stack stores only the nesting depth; labels are not retained.
        self.send_action(CommandEncoderAction::PushDebugGroup, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
        self.send_action(CommandEncoderAction::PopDebugGroup, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        _label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        self.send_action(CommandEncoderAction::InsertDebugMarker, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
    pub(crate) fn finish(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuCommandBuffer, Types> {
        // Step 1 (Content timeline): Let commandBuffer be a new GPUCommandBuffer.
        // Step 2 (Content timeline): Issue the finish steps on the Device timeline of this.[[device]].
        // Step 3 (Content timeline): Return commandBuffer.
        // Note: the device-timeline finish steps run in graphics
        // handle_finish; the script object is traced whether or not validation
        // succeeds.
        let command_buffer_id = ObjectId(self.next_object.get());
        self.next_object.set(command_buffer_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(command_buffer_id))
        })?;
        trace_create_object(
            ec,
            self.client,
            command_buffer_id,
            self.device,
            "commandBuffer",
        );
        send_call(
            ec,
            self.client,
            Call::Finish {
                device: self.device,
                command_buffer: command_buffer_id,
                encoder: self.encoder,
            },
        )?;
        let command_buffer = GpuCommandBuffer {
            handle,
            label: Rc::new(RefCell::new(String::new())),
        };
        Ok(command_buffer)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucommandbuffer>
#[gc_struct]
pub(crate) struct GpuCommandBuffer {
    /// The IPC handle for the backend command buffer object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuCommandBuffer {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucomputepassencoder>
#[gc_struct]
pub(crate) struct GpuComputePassEncoder {
    /// The backend command encoder object id.
    #[ignore_trace]
    pub(crate) encoder: ObjectId,
    /// The backend pass encoder object id.
    #[ignore_trace]
    pub(crate) pass: ObjectId,
    /// The WebGPU client the pass belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuComputePassEncoder {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuComputePassEncoder {
    fn send_action(
        &self,
        action: CommandEncoderAction,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        send_call(
            ec,
            self.client,
            Call::CommandEncoderAction {
                encoder: self.encoder,
                action,
            },
        )
    }

    fn send_op(
        &self,
        op: ComputeOp,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        self.send_action(
            CommandEncoderAction::ComputeOp {
                pass: self.pass,
                op,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-setpipeline>
    pub(crate) fn set_pipeline(
        &self,
        pipeline: GpuComputePipeline,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Set this.[[pipeline]] to be pipeline.
        // Note: the encoder-state check and pipeline validation run in the
        // graphics process.
        self.send_op(ComputeOp::SetPipeline(pipeline.handle.id()), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubindingcommandsmixin-setbindgroup>
    pub(crate) fn set_bind_group(
        &self,
        index: u32,
        group: Option<GpuBindGroup>,
        offsets: Vec<u32>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let group = group.map(|group| group.handle.id());
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let dynamicOffsetCount be 0 if bindGroup is null, or bindGroup.[[layout]].[[dynamicOffsetCount]] if not.
        // Step 3 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 4 (Device timeline): If bindGroup is null:
        // Note: the encoder-state check, dynamic-offset and binding validation
        // and the queue-timeline command run in the graphics process.
        self.send_op(
            ComputeOp::SetBindGroup {
                index,
                group,
                offsets,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubindingcommandsmixin-setimmediates>
    pub(crate) fn set_immediates(
        &self,
        range_offset: u32,
        data: AllowSharedBufferSource,
        data_offset: Option<u64>,
        data_size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): If data is an ArrayBuffer or DataView, let the element type be "byte".
        // Otherwise, data is a TypedArray; let the element type be the type of the TypedArray.
        let element_size = match &data {
            AllowSharedBufferSource::TypedArray(typed_array) => typed_array_element_byte_size(
                ec.typed_array_element_type(typed_array)
                    .unwrap_or(TypedArrayElementType::Uint8),
            ),
            _ => 1,
        };
        // Step 2 (Content timeline): Let dataElementCount be the size of data, in elements.
        let data_element_count = (data.byte_length(ec)? as u64) / element_size;
        // Step 3 (Content timeline): If dataSize is missing,
        // let contentsSize be dataElementCount − dataOffset.
        // Otherwise, let contentsSize be dataSize.
        let data_offset = data_offset.unwrap_or(0);
        let contents_size = match data_size {
            Some(size) => size,
            None => data_element_count
                .checked_sub(data_offset)
                .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?,
        };
        // Step 4 (Content timeline): If any of the following conditions are unsatisfied,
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
        // Step 5 (Content timeline): Let dataContents be a copy of the bytes held by the buffer source data.
        let data_contents = data.get_a_copy_of_the_buffer_source(ec)?;
        // Step 6 (Content timeline): Let contents be the contentsSize elements of dataContents starting at an offset of dataOffset elements.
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
        // Step 7 (Content timeline): Let contentsBytes be contentsSize converted to bytes.
        let contents_bytes = contents.len();
        // Step 8 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: device-timeline steps 1-3 run in the graphics process when the
        // encoder finishes.
        self.send_op(
            ComputeOp::SetImmediates {
                offset: range_offset,
                data: contents[..contents_bytes].to_vec(),
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-dispatchworkgroups>
    pub(crate) fn dispatch_workgroups(
        &self,
        x: u32,
        y: u32,
        z: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 4 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 5 (Device timeline): Let bindingState be a snapshot of this’s current state.
        // Step 6 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline.
        // Note: the encoder-state check, step 4 validation and the
        // queue-timeline workgroup grid execute in the graphics process.
        self.send_op(ComputeOp::Dispatch { x, y, z }, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-dispatchworkgroupsindirect>
    pub(crate) fn dispatch_workgroups_indirect(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let usageScope be an empty usage scope.
        // Step 3 (Device timeline): For each bindGroup in this.[[bind_groups]], merge bindGroup.[[usedResources]] into this.[[usage scope]]
        // Step 4 (Device timeline): Add indirectBuffer to usageScope with usage input.
        // Step 5 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 6 (Device timeline): Let bindingState be a snapshot of this’s current state.
        // Step 7 (Device timeline): Enqueue a command on this which issues the subsequent steps on the Queue timeline.
        // Note: the encoder-state check, step 5 validation and the
        // queue-timeline indirect dispatch execute in the graphics process.
        self.send_op(ComputeOp::DispatchIndirect { buffer, offset }, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    pub(crate) fn push_debug_group(
        &self,
        _label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
        // Note: the pass stack stores only the nesting depth; labels are not retained.
        self.send_action(
            CommandEncoderAction::PassDebugGroup {
                pass: self.pass,
                action: DebugGroupAction::Push,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
        self.send_action(
            CommandEncoderAction::PassDebugGroup {
                pass: self.pass,
                action: DebugGroupAction::Pop,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        _label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        self.send_action(
            CommandEncoderAction::PassDebugGroup {
                pass: self.pass,
                action: DebugGroupAction::Insert,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-end>
    pub(crate) fn end(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: device-timeline steps 1-8 run in graphics
        // handle_command_encoder_action.
        self.send_action(CommandEncoderAction::EndComputePass { pass: self.pass }, ec)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpurenderpassencoder>
#[gc_struct]
pub(crate) struct GpuRenderPassEncoder {
    /// The backend command encoder object id.
    #[ignore_trace]
    pub(crate) encoder: ObjectId,
    /// The backend pass encoder object id.
    #[ignore_trace]
    pub(crate) pass: ObjectId,
    /// The WebGPU client the pass belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuRenderPassEncoder {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuRenderPassEncoder {
    fn send_action(
        &self,
        action: CommandEncoderAction,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        send_call(
            ec,
            self.client,
            Call::CommandEncoderAction {
                encoder: self.encoder,
                action,
            },
        )
    }

    fn send_op(&self, op: RenderOp, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        self.send_action(
            CommandEncoderAction::RenderOp {
                pass: self.pass,
                op,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setpipeline>
    pub(crate) fn set_pipeline(
        &self,
        pipeline: GpuRenderPipeline,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let pipelineTargetsLayout be derive render targets layout from pipeline(pipeline.[[descriptor]]).
        // Step 3 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 4 (Device timeline): Set this.[[pipeline]] to be pipeline.
        // Note: handle_command_encoder_action checks the pass is open; pipeline compatibility
        // validation and the queue-timeline command run in the graphics process.
        self.send_op(RenderOp::SetPipeline(pipeline.handle.id()), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubindingcommandsmixin-setbindgroup>
    pub(crate) fn set_bind_group(
        &self,
        index: u32,
        group: Option<GpuBindGroup>,
        offsets: Vec<u32>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let group = group.map(|group| group.handle.id());
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let dynamicOffsetCount be 0 if bindGroup is null, or bindGroup.[[layout]].[[dynamicOffsetCount]] if not.
        // Step 3 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 4 (Device timeline): If bindGroup is null:
        // Note: handle_command_encoder_action checks the pass is open; dynamic-offset and binding
        // validation and the queue-timeline command run in the graphics process.
        self.send_op(
            RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubindingcommandsmixin-setimmediates>
    pub(crate) fn set_immediates(
        &self,
        range_offset: u32,
        data: AllowSharedBufferSource,
        data_offset: Option<u64>,
        data_size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): If data is an ArrayBuffer or DataView, let the element type be "byte".
        // Otherwise, data is a TypedArray; let the element type be the type of the TypedArray.
        let element_size = match &data {
            AllowSharedBufferSource::TypedArray(typed_array) => typed_array_element_byte_size(
                ec.typed_array_element_type(typed_array)
                    .unwrap_or(TypedArrayElementType::Uint8),
            ),
            _ => 1,
        };
        // Step 2 (Content timeline): Let dataElementCount be the size of data, in elements.
        let data_element_count = (data.byte_length(ec)? as u64) / element_size;
        // Step 3 (Content timeline): If dataSize is missing,
        // let contentsSize be dataElementCount − dataOffset.
        // Otherwise, let contentsSize be dataSize.
        let data_offset = data_offset.unwrap_or(0);
        let contents_size = match data_size {
            Some(size) => size,
            None => data_element_count
                .checked_sub(data_offset)
                .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?,
        };
        // Step 4 (Content timeline): If any of the following conditions are unsatisfied,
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
        // Step 5 (Content timeline): Let dataContents be a copy of the bytes held by the buffer source data.
        let data_contents = data.get_a_copy_of_the_buffer_source(ec)?;
        // Step 6 (Content timeline): Let contents be the contentsSize elements of dataContents starting at an offset of dataOffset elements.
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
        // Step 7 (Content timeline): Let contentsBytes be contentsSize converted to bytes.
        let contents_bytes = contents.len();
        // Step 8 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: device-timeline steps 1-3 run in the graphics process when the
        // encoder finishes.
        self.send_op(
            RenderOp::SetImmediates {
                offset: range_offset,
                data: contents[..contents_bytes].to_vec(),
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setvertexbuffer>
    pub(crate) fn set_vertex_buffer(
        &self,
        slot: u32,
        buffer: Option<GpuBuffer>,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.map(|buffer| buffer.handle.id());
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let bufferSize be 0 if buffer is null, or buffer.size if not.
        // Step 3 (Device timeline): If size is missing, set size to max(0, bufferSize - offset).
        // Step 4 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 5 (Device timeline): If buffer is null:
        // Note: handle_command_encoder_action checks the pass is open; the slot/range/buffer
        // validation and the queue-timeline command run in the graphics process.
        self.send_op(
            RenderOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setindexbuffer>
    pub(crate) fn set_index_buffer(
        &self,
        buffer: GpuBuffer,
        format: IndexFormat,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If size is missing, set size to max(0, buffer.size - offset).
        // Step 3 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 4 (Device timeline): Add buffer to [[usage scope]] with usage input.
        // Step 5 (Device timeline): Set this.[[index_buffer]] to be buffer.
        // Step 6 (Device timeline): Set this.[[index_format]] to be indexFormat.
        // Step 7 (Device timeline): Set this.[[index_buffer_offset]] to be offset.
        // Step 8 (Device timeline): Set this.[[index_buffer_size]] to be size.
        // Note: handle_command_encoder_action checks the pass is open; the index-buffer
        // validation and the queue-timeline command run in the graphics process.
        self.send_op(
            RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-draw>
    pub(crate) fn draw(
        &self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): All of the requirements in the following steps must be met.
        // Step 2.1 (Device timeline): It must be valid to draw with this.
        // Step 3 (Device timeline): Increment this.[[drawCount]] by 1.
        // Step 4 (Device timeline): Let bindingState be a snapshot of this’s current state.
        // Step 5 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; vertex-buffer range and
        // draw validity checks and the queue-timeline draw run in the graphics
        // process; drawCount is not tracked.
        self.send_op(
            RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindexed>
    pub(crate) fn draw_indexed(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Increment this.[[drawCount]] by 1.
        // Step 4 (Device timeline): Let bindingState be a snapshot of this’s current state.
        // Step 5 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; index/vertex range
        // validation and the queue-timeline draw run in the graphics process;
        // drawCount is not tracked.
        self.send_op(
            RenderOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindirect>
    pub(crate) fn draw_indirect(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Add indirectBuffer to [[usage scope]] with usage input.
        // Step 4 (Device timeline): Increment this.[[drawCount]] by 1.
        // Step 5 (Device timeline): Let bindingState be a snapshot of this’s current state.
        // Step 6 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; indirect-buffer validation
        // and the queue-timeline draw run in the graphics process.
        self.send_op(RenderOp::DrawIndirect { buffer, offset }, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-drawindexedindirect>
    pub(crate) fn draw_indexed_indirect(
        &self,
        buffer: GpuBuffer,
        offset: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let buffer = buffer.handle.id();
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Add indirectBuffer to [[usage scope]] with usage input.
        // Step 4 (Device timeline): Increment this.[[drawCount]] by 1.
        // Step 5 (Device timeline): Let bindingState be a snapshot of this’s current state.
        // Step 6 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; indirect-buffer validation
        // and the queue-timeline draw run in the graphics process.
        self.send_op(RenderOp::DrawIndexedIndirect { buffer, offset }, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-setviewport>
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_viewport(
        &self,
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let maxViewportRange be this.limits.maxTextureDimension2D × 2.
        // Step 3 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 4 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; viewport-range validation
        // and the queue-timeline viewport update run in the graphics process.
        self.send_op(
            RenderOp::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-setscissorrect>
    pub(crate) fn set_scissor_rect(
        &self,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; scissor-rect validation
        // and the queue-timeline update run in the graphics process.
        self.send_op(
            RenderOp::SetScissorRect {
                x,
                y,
                width,
                height,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-setblendconstant>
    pub(crate) fn set_blend_constant(
        &self,
        color: [f64; 4],
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): ? validate GPUColor shape(color).
        // Step 2 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Step 1 (Queue timeline): Set renderState.[[blendConstant]] to color.
        // Note: handle_command_encoder_action checks the pass is open; the queue-timeline update
        // runs in the graphics process.
        self.send_op(RenderOp::SetBlendConstant(color), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-setstencilreference>
    pub(crate) fn set_stencil_reference(
        &self,
        reference: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Step 1 (Queue timeline): Set renderState.[[stencilReference]] to reference.
        // Note: handle_command_encoder_action checks the pass is open; the queue-timeline update
        // runs in the graphics process.
        self.send_op(RenderOp::SetStencilReference(reference), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-beginocclusionquery>
    pub(crate) fn begin_occlusion_query(
        &self,
        query_index: u32,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Set this.[[occlusion_query_active]] to true.
        // Step 4 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; query-set validation
        // and the queue-timeline command run in the graphics process.
        self.send_op(RenderOp::BeginOcclusionQuery(query_index), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-endocclusionquery>
    pub(crate) fn end_occlusion_query(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): Set this.[[occlusion_query_active]] to false.
        // Step 4 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: handle_command_encoder_action checks the pass is open; occlusion-query state
        // validation and the queue-timeline command run in the graphics process.
        self.send_op(RenderOp::EndOcclusionQuery, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-executebundles>
    pub(crate) fn execute_bundles(
        &self,
        bundles: Vec<ObjectId>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 3 (Device timeline): For each bundle in bundles: Increment this.[[drawCount]] by bundle.[[drawCount]]. Merge bundle.[[usage scope]] into this.[[usage scope]]. Extend this.[[used_bind_groups]] with bundle.[[used_bind_groups]] Enqueue a render command on this which issues the following steps on the Queue timeline with renderState when executed: Execute each command in bundle.[[command_list]] with renderState.
        // Step 4 (Device timeline): Reset the render pass binding state of this.
        // Note: handle_command_encoder_action checks the pass is open; bundle compatibility
        // validation and the queue-timeline commands run in the graphics process.
        for bundle in bundles {
            self.send_op(RenderOp::ExecuteBundle(bundle), ec)?;
        }
        Ok(())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    pub(crate) fn push_debug_group(
        &self,
        _label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
        // Note: the pass stack stores only the nesting depth; labels are not retained.
        self.send_action(
            CommandEncoderAction::PassDebugGroup {
                pass: self.pass,
                action: DebugGroupAction::Push,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
        self.send_action(
            CommandEncoderAction::PassDebugGroup {
                pass: self.pass,
                action: DebugGroupAction::Pop,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        _label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        self.send_action(
            CommandEncoderAction::PassDebugGroup {
                pass: self.pass,
                action: DebugGroupAction::Insert,
            },
            ec,
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-end>
    pub(crate) fn end(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: device-timeline steps 1-9 run in graphics
        // handle_command_encoder_action.
        self.send_action(CommandEncoderAction::EndRenderPass { pass: self.pass }, ec)
    }
}
