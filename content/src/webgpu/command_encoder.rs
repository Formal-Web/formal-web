use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    Call, ClientId, ComputeOp, EncoderOp, ObjectId, RenderOp, RenderPassDescriptorData,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext};
use wgpu_types::{Extent3d, IndexFormat, QueryType, TexelCopyBufferInfo, TexelCopyTextureInfo};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pipeline::GpuComputePipeline;
use crate::webgpu::pipeline::GpuRenderPipeline;
use crate::webgpu::query_set::GpuQuerySet;
use crate::webgpu::send_call;
use crate::webgpu::{bind_group::GpuBindGroup, buffer::GpuBuffer};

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

/// An open compute pass being recorded on a command encoder.
pub(crate) struct OpenComputePass {
    /// The compute commands recorded in the pass.
    pub(crate) ops: Vec<ComputeOp>,
    /// The timestamp query set written by the pass, if any.
    pub(crate) timestamp_query_set: Option<ObjectId>,
    /// Identifies the pass encoder that may end this pass.
    pub(crate) token: Rc<()>,
    /// The current debug group nesting depth.
    pub(crate) debug_group_depth: i32,
    /// Whether the pass encoder is still valid.
    pub(crate) valid: bool,
}

/// An open render pass being recorded on a command encoder.
pub(crate) struct OpenRenderPass {
    /// The render pass descriptor that created the pass.
    pub(crate) descriptor: RenderPassDescriptorData,
    /// The render commands recorded in the pass.
    pub(crate) ops: Vec<RenderOp>,
    /// Identifies the pass encoder that may end this pass.
    pub(crate) token: Rc<()>,
    /// The current debug group nesting depth.
    pub(crate) debug_group_depth: i32,
    /// Whether the pass encoder is still valid.
    pub(crate) valid: bool,
}

pub(crate) struct EncoderState {
    /// The WebGPU client the encoder belongs to.
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    pub(crate) device: ObjectId,
    /// The allocator for object ids created while encoding.
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The encoded commands queued for the command buffer.
    pub(crate) operations: Vec<EncoderOp>,
    /// The currently open compute pass, if any.
    pub(crate) open_compute_pass: Option<OpenComputePass>,
    /// The currently open render pass, if any.
    pub(crate) open_render_pass: Option<OpenRenderPass>,
    /// Whether `finish()` has already run on the encoder.
    pub(crate) finished: bool,
    /// Whether the encoder is still valid.
    pub(crate) valid: bool,
    /// The current debug group nesting depth.
    pub(crate) debug_group_depth: i32,
    /// A validation error to report when the encoder finishes.
    pub(crate) deferred_validation_error: Option<String>,
}

impl EncoderState {
    fn is_compute_open(&self, token: &Rc<()>) -> bool {
        self.open_compute_pass
            .as_ref()
            .is_some_and(|pass| Rc::ptr_eq(&pass.token, token))
    }

    fn is_render_open(&self, token: &Rc<()>) -> bool {
        self.open_render_pass
            .as_ref()
            .is_some_and(|pass| Rc::ptr_eq(&pass.token, token))
    }

    fn can_record(&self) -> bool {
        !self.finished && self.open_compute_pass.is_none() && self.open_render_pass.is_none()
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucommandencoder>
#[gc_struct]
pub(crate) struct GpuCommandEncoder {
    /// The encoder's recording state.
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<EncoderState>>,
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
    pub(crate) fn new(client: ClientId, device: ObjectId, next_object: Rc<Cell<usize>>) -> Self {
        Self {
            state: Rc::new(RefCell::new(EncoderState {
                client,
                device,
                next_object,
                operations: Vec::new(),
                open_compute_pass: None,
                open_render_pass: None,
                finished: false,
                valid: true,
                debug_group_depth: 0,
                deferred_validation_error: None,
            })),
            label: Rc::new(RefCell::new(String::new())),
        }
    }

    fn report_validation_error(
        &self,
        message: &str,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let (client, device) = {
            let state = self.state.borrow();
            (state.client, state.device)
        };
        send_call(
            ec,
            client,
            Call::ReportValidationError {
                device,
                message: message.to_owned(),
            },
        )
    }

    fn timestamp_writes_valid(
        &self,
        device: ObjectId,
        timestamp_writes: &ComputePassTimestampWrites,
    ) -> bool {
        let query_set = &timestamp_writes.query_set;
        if query_set.device() != device
            || !query_set.is_valid()
            || !matches!(query_set.ty(), QueryType::Timestamp)
        {
            return false;
        }
        if timestamp_writes.beginning_of_pass_write_index.is_none()
            && timestamp_writes.end_of_pass_write_index.is_none()
        {
            return false;
        }
        if timestamp_writes.beginning_of_pass_write_index
            == timestamp_writes.end_of_pass_write_index
        {
            return false;
        }
        let count = query_set.count();
        timestamp_writes
            .beginning_of_pass_write_index
            .is_none_or(|index| index < count)
            && timestamp_writes
                .end_of_pass_write_index
                .is_none_or(|index| index < count)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-begincomputepass>
    pub(crate) fn begin_compute_pass(
        &self,
        descriptor: ComputePassDescriptor,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuComputePassEncoder, Types> {
        // Step 1 (Content timeline): Let pass be a new GPUComputePassEncoder object.
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, invalidate pass and return.
        // Step 2 (Device timeline): Set this.[[state]] to "locked".
        // Step 3 (Device timeline): If any of the following requirements are unmet, invalidate pass and return.
        // Note: an open pass occupies the encoder state; timestampWrites
        // validation is recorded as a deferred validation error surfaced at
        // finish(). The timestamp commands of step 4 are encoded by the graphics
        // process from the stored pass descriptor.
        let mut state = self.state.borrow_mut();
        let can_open = state.can_record();
        let ended = state.finished;
        let client = state.client;
        let device = state.device;
        let label = descriptor.label;
        let token = Rc::new(());
        let timestamp_query_set = descriptor
            .timestamp_writes
            .as_ref()
            .map(|timestamp_writes| timestamp_writes.query_set.handle.id());
        if can_open {
            if descriptor
                .timestamp_writes
                .as_ref()
                .is_some_and(|timestamp_writes| {
                    !self.timestamp_writes_valid(device, timestamp_writes)
                })
            {
                state.deferred_validation_error = Some(String::from("timestampWrites is invalid"));
            }
            state.open_compute_pass = Some(OpenComputePass {
                ops: Vec::new(),
                timestamp_query_set,
                token: Rc::clone(&token),
                debug_group_depth: 0,
                valid: true,
            });
        } else if !ended {
            state.valid = false;
        }
        drop(state);
        if ended {
            self.report_validation_error("command encoder state is ended", ec)?;
        }
        // Step 2 (Content timeline): Issue the initialization steps on the Device timeline of this.
        // Step 3 (Content timeline): Return pass.
        Ok(GpuComputePassEncoder {
            state: Rc::clone(&self.state),
            token,
            client,
            device,
            label: Rc::new(RefCell::new(label)),
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-beginrenderpass>
    pub(crate) fn begin_render_pass(
        &self,
        descriptor: RenderPassDescriptorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuRenderPassEncoder, Types> {
        // Step 2 (Content timeline): Let pass be a new GPURenderPassEncoder object.
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, invalidate pass and return.
        // Step 2 (Device timeline): Set this.[[state]] to "locked".
        // Note: the attachment, depth/stencil, layout, timestamp and draw-count
        // steps 3-13 are validated and encoded by the graphics process when
        // handle_finish encodes the render pass; the descriptor and operations
        // are stored in the open render pass.
        let mut state = self.state.borrow_mut();
        let can_open = state.can_record();
        let ended = state.finished;
        let client = state.client;
        let device = state.device;
        let token = Rc::new(());
        let label = descriptor.label.clone();
        if can_open {
            state.open_render_pass = Some(OpenRenderPass {
                descriptor,
                ops: Vec::new(),
                token: Rc::clone(&token),
                debug_group_depth: 0,
                valid: true,
            });
        } else if !ended {
            state.valid = false;
        }
        drop(state);
        if ended {
            self.report_validation_error("command encoder state is ended", ec)?;
        }
        // Step 3 (Content timeline): Issue the initialization steps on the Device timeline of this.
        // Step 4 (Content timeline): Return pass.
        Ok(GpuRenderPassEncoder {
            state: Rc::clone(&self.state),
            token,
            client,
            device,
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
        // provided; record() validates the encoder state and enqueues the
        // operation, whose validation and queue-timeline copy run in the
        // graphics process at handle_finish and submit.
        self.record(ec, |encode| {
            let source = source.state.borrow().buffer;
            let destination = destination.state.borrow().buffer;
            encode.push(EncoderOp::CopyBufferToBuffer {
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            });
        })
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
        // Note: the shape checks are not performed here; record() validates the
        // encoder state and enqueues the operation, whose validation and
        // queue-timeline texel copy run in the graphics process.
        self.record(ec, |encode| {
            encode.push(EncoderOp::CopyBufferToTexture {
                source,
                destination,
                copy_size,
            });
        })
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
        // Note: the shape checks are not performed here; record() validates the
        // encoder state and enqueues the operation, whose validation and
        // queue-timeline texel copy run in the graphics process.
        self.record(ec, |encode| {
            encode.push(EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                copy_size,
            });
        })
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
        // Note: the shape checks are not performed here; record() validates the
        // encoder state and enqueues the operation, whose validation and
        // queue-timeline texel copy run in the graphics process.
        self.record(ec, |encode| {
            encode.push(EncoderOp::CopyTextureToTexture {
                source,
                destination,
                copy_size,
            });
        })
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
        // Note: record() validates the encoder state and enqueues the operation;
        // the size default, validation and queue-timeline zero fill run in the
        // graphics process.
        self.record(ec, |encode| {
            encode.push(EncoderOp::ClearBuffer {
                buffer: buffer.state.borrow().buffer,
                offset,
                size,
            });
        })
    }

    fn record(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
        f: impl FnOnce(&mut Vec<EncoderOp>),
    ) -> Completion<(), Types> {
        let mut state = self.state.borrow_mut();
        let can_record = state.can_record();
        let ended = state.finished;
        if can_record {
            f(&mut state.operations);
            return Ok(());
        }
        if !ended {
            state.valid = false;
            return Ok(());
        }
        drop(state);
        self.report_validation_error("command encoder state is ended", ec)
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
        // Note: record() validates the encoder state and enqueues the operation;
        // the query-set validation and queue-timeline resolution run in the
        // graphics process.
        let query_set = query_set.handle.id();
        let destination = destination.state.borrow().buffer;
        self.record(ec, |encode| {
            encode.push(EncoderOp::ResolveQuerySet {
                query_set,
                first_query,
                query_count,
                destination,
                destination_offset,
            });
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    pub(crate) fn push_debug_group(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
        // Note: the stack stores only the nesting depth; labels are not retained.
        let mut state = self.state.borrow_mut();
        if state.can_record() {
            state.debug_group_depth += 1;
            return Ok(());
        }
        let ended = state.finished;
        if !ended {
            state.valid = false;
            return Ok(());
        }
        drop(state);
        self.report_validation_error(&format!("command encoder state is ended: {label}"), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
        let mut state = self.state.borrow_mut();
        if state.can_record() {
            if state.debug_group_depth == 0 {
                state.valid = false;
            } else {
                state.debug_group_depth -= 1;
            }
            return Ok(());
        }
        let ended = state.finished;
        if !ended {
            state.valid = false;
            return Ok(());
        }
        drop(state);
        self.report_validation_error("command encoder state is ended", ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        let mut state = self.state.borrow_mut();
        if state.can_record() {
            return Ok(());
        }
        let ended = state.finished;
        if !ended {
            state.valid = false;
            return Ok(());
        }
        drop(state);
        self.report_validation_error(&format!("command encoder state is ended: {label}"), ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
    pub(crate) fn finish(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuCommandBuffer, Types> {
        // Step 2 (Content timeline): Issue the finish steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Let validationSucceeded be true if all of the following requirements are met, and false otherwise.
        let (client, device, next_object, operations, validation_succeeded) = {
            let mut state = self.state.borrow_mut();
            let can_finish = state.can_record();
            let debug_groups_unbalanced = state.debug_group_depth != 0;
            let deferred_validation_error = state.deferred_validation_error.take();
            let validation_succeeded = state.valid
                && can_finish
                && !debug_groups_unbalanced
                && deferred_validation_error.is_none();
            let operations = std::mem::take(&mut state.operations);
            // Step 2 (Device timeline): Set this.[[state]] to "ended".
            state.finished = true;
            (
                state.client,
                state.device,
                Rc::clone(&state.next_object),
                operations,
                validation_succeeded,
            )
        };
        // Step 3 (Device timeline): If validationSucceeded is false, then:
        // Step 3.1 (Device timeline): Generate a validation error.
        if !validation_succeeded {
            self.report_validation_error("command encoder is invalid", ec)?;
        }
        // Step 1 (Content timeline): Let commandBuffer be a new GPUCommandBuffer.
        let command_buffer_id = ObjectId(next_object.get());
        next_object.set(command_buffer_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(command_buffer_id))
        })?;
        let command_buffer = GpuCommandBuffer {
            handle,
            label: Rc::new(RefCell::new(String::new())),
        };
        // Step 3.2 (Device timeline): Return an invalidated GPUCommandBuffer.
        // Step 4 (Device timeline): Set commandBuffer.[[command_list]] to this.[[commands]].
        // Step 5 (Device timeline): Set commandBuffer.[[used_bind_groups]] to this.[[used_bind_groups]].
        // Note: an invalid command buffer is not encoded; the graphics process
        // builds the wgpu command list from the operations at finish.
        if validation_succeeded {
            send_call(
                ec,
                client,
                Call::Finish {
                    device,
                    command_buffer: command_buffer_id,
                    operations,
                },
            )?;
        }
        // Step 3 (Content timeline): Return commandBuffer.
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
    /// The owning command encoder's recording state.
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<EncoderState>>,
    /// Identifies this pass encoder's open compute pass.
    #[ignore_trace]
    pub(crate) token: Rc<()>,
    /// The WebGPU client the pass belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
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
    fn with_open_pass(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
        f: impl FnOnce(&mut Vec<ComputeOp>),
    ) -> Completion<(), Types> {
        let mut state = self.state.borrow_mut();
        let open = state.is_compute_open(&self.token) && !state.finished;
        if open {
            let pass = state
                .open_compute_pass
                .as_mut()
                .expect("open pass checked above");
            f(&mut pass.ops);
            Ok(())
        } else {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("compute pass encoder has ended"),
                },
            )
        }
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
        // Note: with_open_pass checks the pass is open; pipeline validation and
        // the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(ComputeOp::SetPipeline(pipeline.handle.id()));
        })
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
        // Note: with_open_pass checks the pass is open; dynamic-offset and binding
        // validation and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(ComputeOp::SetBindGroup {
                index,
                group,
                offsets,
            });
        })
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
        // Note: with_open_pass checks the pass is open; step 4 validation and
        // the queue-timeline workgroup grid execute in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(ComputeOp::Dispatch { x, y, z });
        })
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
        // Note: with_open_pass checks the pass is open; step 5 validation and
        // the queue-timeline indirect dispatch execute in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(ComputeOp::DispatchIndirect { buffer, offset });
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    pub(crate) fn push_debug_group(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
        // Note: the pass stack stores only the nesting depth; labels are not retained.
        let mut state = self.state.borrow_mut();
        if state.is_compute_open(&self.token) && !state.finished {
            if let Some(pass) = state.open_compute_pass.as_mut() {
                pass.debug_group_depth += 1;
            }
            return Ok(());
        }
        drop(state);
        send_call(
            ec,
            self.client,
            Call::ReportValidationError {
                device: self.device,
                message: format!("compute pass encoder has ended: {label}"),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
        let mut state = self.state.borrow_mut();
        if state.is_compute_open(&self.token) && !state.finished {
            if let Some(pass) = state.open_compute_pass.as_mut() {
                if pass.debug_group_depth == 0 {
                    pass.valid = false;
                } else {
                    pass.debug_group_depth -= 1;
                }
            }
            return Ok(());
        }
        drop(state);
        send_call(
            ec,
            self.client,
            Call::ReportValidationError {
                device: self.device,
                message: String::from("compute pass encoder has ended"),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        let state = self.state.borrow();
        if state.is_compute_open(&self.token) && !state.finished {
            return Ok(());
        }
        drop(state);
        send_call(
            ec,
            self.client,
            Call::ReportValidationError {
                device: self.device,
                message: format!("compute pass encoder has ended: {label}"),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-end>
    pub(crate) fn end(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Let parentEncoder be this.[[command_encoder]].
        // Step 2 (Device timeline): If any of the following requirements are unmet, generate a validation error and return.
        // Step 3 (Device timeline): Set this.[[state]] to "ended".
        // Step 4 (Device timeline): Set parentEncoder.[[state]] to "open".
        // Step 5 (Device timeline): Extend parentEncoder.[[used_bind_groups]] with this.[[used_bind_groups]].
        // Step 6 (Device timeline): If any of the following requirements are unmet, invalidate parentEncoder and return.
        // Step 7 (Device timeline): Extend parentEncoder.[[commands]] with this.[[commands]].
        // Step 8 (Device timeline): If this.[[endTimestampWrite]] is not null: Extend parentEncoder.[[commands]] with this.[[endTimestampWrite]].
        // Note: ending the pass releases the encoder lock and appends the pass
        // command list; debug-group balance and pass validity decide whether
        // the parent encoder stays valid. used_bind_groups is not tracked.
        let mut state = self.state.borrow_mut();
        if state.is_compute_open(&self.token) {
            let pass = state
                .open_compute_pass
                .take()
                .expect("open pass checked above");
            let valid = pass.valid && pass.debug_group_depth == 0;
            state.operations.push(EncoderOp::ComputePass {
                operations: pass.ops,
                timestamp_query_set: pass.timestamp_query_set,
            });
            if !valid {
                state.valid = false;
            }
            Ok(())
        } else {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("compute pass encoder has already ended"),
                },
            )
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#gpurenderpassencoder>
#[gc_struct]
pub(crate) struct GpuRenderPassEncoder {
    /// The owning command encoder's recording state.
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<EncoderState>>,
    /// Identifies this pass encoder's open render pass.
    #[ignore_trace]
    pub(crate) token: Rc<()>,
    /// The WebGPU client the pass belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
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
    fn with_open_pass(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
        f: impl FnOnce(&mut Vec<RenderOp>),
    ) -> Completion<(), Types> {
        let mut state = self.state.borrow_mut();
        let open = state.is_render_open(&self.token) && !state.finished;
        if open {
            let pass = state
                .open_render_pass
                .as_mut()
                .expect("open pass checked above");
            f(&mut pass.ops);
            Ok(())
        } else {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("render pass encoder has ended"),
                },
            )
        }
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
        // Note: with_open_pass checks the pass is open; pipeline compatibility
        // validation and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetPipeline(pipeline.handle.id()));
        })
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
        // Note: with_open_pass checks the pass is open; dynamic-offset and binding
        // validation and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            });
        })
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
        // Note: with_open_pass checks the pass is open; the slot/range/buffer
        // validation and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            });
        })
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
        // Note: with_open_pass checks the pass is open; the index-buffer
        // validation and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            });
        })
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
        // Note: with_open_pass checks the pass is open; vertex-buffer range and
        // draw validity checks and the queue-timeline draw run in the graphics
        // process; drawCount is not tracked.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            });
        })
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
        // Note: with_open_pass checks the pass is open; index/vertex range
        // validation and the queue-timeline draw run in the graphics process;
        // drawCount is not tracked.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            });
        })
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
        // Note: with_open_pass checks the pass is open; indirect-buffer validation
        // and the queue-timeline draw run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::DrawIndirect { buffer, offset });
        })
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
        // Note: with_open_pass checks the pass is open; indirect-buffer validation
        // and the queue-timeline draw run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::DrawIndexedIndirect { buffer, offset });
        })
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
        // Note: with_open_pass checks the pass is open; viewport-range validation
        // and the queue-timeline viewport update run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            });
        })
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
        // Note: with_open_pass checks the pass is open; scissor-rect validation
        // and the queue-timeline update run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetScissorRect {
                x,
                y,
                width,
                height,
            });
        })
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
        // Note: with_open_pass checks the pass is open; the queue-timeline update
        // runs in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetBlendConstant(color));
        })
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
        // Note: with_open_pass checks the pass is open; the queue-timeline update
        // runs in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::SetStencilReference(reference));
        })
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
        // Note: with_open_pass checks the pass is open; query-set validation
        // and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::BeginOcclusionQuery(query_index));
        })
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
        // Note: with_open_pass checks the pass is open; occlusion-query state
        // validation and the queue-timeline command run in the graphics process.
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::EndOcclusionQuery);
        })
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
        // Note: with_open_pass checks the pass is open; bundle compatibility
        // validation and the queue-timeline commands run in the graphics process.
        self.with_open_pass(ec, |ops| {
            for bundle in bundles {
                ops.push(RenderOp::ExecuteBundle(bundle));
            }
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-pushdebuggroup>
    pub(crate) fn push_debug_group(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Push groupLabel onto this.[[debug_group_stack]].
        // Note: the pass stack stores only the nesting depth; labels are not retained.
        let mut state = self.state.borrow_mut();
        if state.is_render_open(&self.token) && !state.finished {
            if let Some(pass) = state.open_render_pass.as_mut() {
                pass.debug_group_depth += 1;
            }
            return Ok(());
        }
        drop(state);
        send_call(
            ec,
            self.client,
            Call::ReportValidationError {
                device: self.device,
                message: format!("render pass encoder has ended: {label}"),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): If any of the following requirements are unmet, invalidate this and return.
        // Step 3 (Device timeline): Pop an entry off of this.[[debug_group_stack]].
        let mut state = self.state.borrow_mut();
        if state.is_render_open(&self.token) && !state.finished {
            if let Some(pass) = state.open_render_pass.as_mut() {
                if pass.debug_group_depth == 0 {
                    pass.valid = false;
                } else {
                    pass.debug_group_depth -= 1;
                }
            }
            return Ok(());
        }
        drop(state);
        send_call(
            ec,
            self.client,
            Call::ReportValidationError {
                device: self.device,
                message: String::from("render pass encoder has ended"),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        let state = self.state.borrow();
        if state.is_render_open(&self.token) && !state.finished {
            return Ok(());
        }
        drop(state);
        send_call(
            ec,
            self.client,
            Call::ReportValidationError {
                device: self.device,
                message: format!("render pass encoder has ended: {label}"),
            },
        )
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-end>
    pub(crate) fn end(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Let parentEncoder be this.[[command_encoder]].
        // Step 2 (Device timeline): If any of the following requirements are unmet, generate a validation error and return.
        // Step 3 (Device timeline): Set this.[[state]] to "ended".
        // Step 4 (Device timeline): Set parentEncoder.[[state]] to "open".
        // Step 5 (Device timeline): Extend parentEncoder.[[used_bind_groups]] with this.[[used_bind_groups]].
        // Step 6 (Device timeline): If any of the following requirements are unmet, invalidate parentEncoder and return.
        // Step 7 (Device timeline): Extend parentEncoder.[[commands]] with this.[[commands]].
        // Step 8 (Device timeline): If this.[[endTimestampWrite]] is not null: Extend parentEncoder.[[commands]] with this.[[endTimestampWrite]].
        // Step 9 (Device timeline): Enqueue a render command on this which issues the subsequent steps on the Queue timeline with renderState when executed.
        // Note: ending the pass releases the encoder lock and appends the
        // render-pass operation; usage-scope, occlusion-query, draw-count and
        // timestamp state are validated/encoded by the graphics process.
        let mut state = self.state.borrow_mut();
        if state.is_render_open(&self.token) {
            let pass = state
                .open_render_pass
                .take()
                .expect("open pass checked above");
            let valid = pass.valid && pass.debug_group_depth == 0;
            state.operations.push(EncoderOp::RenderPass {
                descriptor: pass.descriptor,
                operations: pass.ops,
            });
            if !valid {
                state.valid = false;
            }
            Ok(())
        } else {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("render pass encoder has already ended"),
                },
            )
        }
    }
}
