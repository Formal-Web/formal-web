use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ObjectId, RenderOp};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};
use wgpu_types::IndexFormat;

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::bind_group::GpuBindGroup;
use crate::webgpu::buffer::GpuBuffer;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pipeline::GpuRenderPipeline;
use crate::webgpu::send_call;

pub(crate) struct BundleEncoderState {
    /// The render commands recorded so far.
    pub(crate) operations: Vec<RenderOp>,
    /// Whether `finish()` has already run on the encoder.
    pub(crate) finished: bool,
    /// Whether the encoder is still valid.
    pub(crate) valid: bool,
    /// The current debug group nesting depth.
    pub(crate) debug_group_depth: i32,
}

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
    /// The allocator for object ids created through this encoder.
    #[ignore_trace]
    next_object: Rc<Cell<usize>>,
    /// The recorded render commands and finished flag.
    #[ignore_trace]
    state: Rc<RefCell<BundleEncoderState>>,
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
        next_object: Rc<Cell<usize>>,
        label: String,
    ) -> Self {
        Self {
            client,
            device,
            next_object,
            state: Rc::new(RefCell::new(BundleEncoderState {
                operations: Vec::new(),
                finished: false,
                valid: true,
                debug_group_depth: 0,
            })),
            label: Rc::new(RefCell::new(label)),
        }
    }

    fn record(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
        f: impl FnOnce(&mut Vec<RenderOp>),
    ) -> Completion<(), Types> {
        let mut state = self.state.borrow_mut();
        if state.finished {
            drop(state);
            return send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("render bundle encoder has finished"),
                },
            );
        }
        f(&mut state.operations);
        Ok(())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurendercommandsmixin-setpipeline>
    pub(crate) fn set_pipeline(
        &self,
        pipeline: GpuRenderPipeline,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let id = pipeline.handle.id();
        // Step 1 (Content timeline): Issue the subsequent steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Validate the encoder state of this. If it returns false, return.
        // Step 2 (Device timeline): Let pipelineTargetsLayout be derive render targets layout from pipeline(pipeline.[[descriptor]]).
        // Step 3 (Device timeline): If any of the following conditions are unsatisfied, invalidate this and return.
        // Step 4 (Device timeline): Set this.[[pipeline]] to be pipeline.
        // Note: record() checks the encoder has not finished; pipeline
        // compatibility validation runs in the graphics process.
        self.record(ec, |ops| ops.push(RenderOp::SetPipeline(id)))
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
        // Note: record() checks the encoder has not finished; dynamic-offset and
        // binding validation run in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            })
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
        // Note: record() checks the encoder has not finished; slot/range/buffer
        // validation runs in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            })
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
        // Note: record() checks the encoder has not finished; index-buffer
        // validation runs in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            })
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
        // Note: record() checks the encoder has not finished; draw validation and
        // drawCount tracking run in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            })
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
        // Note: record() checks the encoder has not finished; draw validation and
        // drawCount tracking run in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            })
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
        // Note: record() checks the encoder has not finished; indirect-buffer
        // validation and drawCount tracking run in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::DrawIndirect { buffer, offset })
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
        // Note: record() checks the encoder has not finished; indirect-buffer
        // validation and drawCount tracking run in the graphics process.
        self.record(ec, |ops| {
            ops.push(RenderOp::DrawIndexedIndirect { buffer, offset })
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
        if state.finished {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: format!("render bundle encoder has finished: {label}"),
                },
            )
        } else {
            if state.valid {
                state.debug_group_depth += 1;
            }
            Ok(())
        }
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
        if state.finished {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("render bundle encoder has finished"),
                },
            )
        } else {
            if state.valid {
                if state.debug_group_depth == 0 {
                    state.valid = false;
                } else {
                    state.debug_group_depth -= 1;
                }
            }
            Ok(())
        }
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
        if state.finished {
            drop(state);
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: format!("render bundle encoder has finished: {label}"),
                },
            )
        } else {
            Ok(())
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderbundleencoder-finish>
    pub(crate) fn finish(
        &self,
        descriptor_label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuRenderBundle, Types> {
        // Step 1 (Content timeline): Let renderBundle be a new GPURenderBundle.
        // Step 2 (Content timeline): Issue the finish steps on the Device timeline of this.[[device]].
        // Step 1 (Device timeline): Let validationSucceeded be true if all of the following requirements are met, and false otherwise.
        let (operations, validation_succeeded) = {
            let mut state = self.state.borrow_mut();
            if state.finished {
                drop(state);
                send_call(
                    ec,
                    self.client,
                    Call::ReportValidationError {
                        device: self.device,
                        message: String::from("render bundle encoder has already finished"),
                    },
                )?;
                (Vec::new(), false)
            } else {
                // Step 2 (Device timeline): Set this.[[state]] to "ended".
                state.finished = true;
                let validation_succeeded = state.valid && state.debug_group_depth == 0;
                (std::mem::take(&mut state.operations), validation_succeeded)
            }
        };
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
        // Step 3 (Device timeline): If validationSucceeded is false, then: Generate a validation error. Return an invalidated GPURenderBundle.
        if !validation_succeeded {
            send_call(
                ec,
                self.client,
                Call::ReportValidationError {
                    device: self.device,
                    message: String::from("render bundle encoder is invalid"),
                },
            )?;
            return Ok(GpuRenderBundle::new(handle, label));
        }
        // Step 4 (Device timeline): Set renderBundle.[[command_list]] to this.[[commands]].
        // Step 5 (Device timeline): Set renderBundle.[[used_bind_groups]] to this.[[used_bind_groups]].
        // Step 6 (Device timeline): Set renderBundle.[[usage scope]] to this.[[usage scope]].
        // Step 7 (Device timeline): Set renderBundle.[[drawCount]] to this.[[drawCount]].
        // Note: an already-finished encoder takes the Step 3 branch and
        // reports its validation error without storing a command list.
        send_call(
            ec,
            self.client,
            Call::CreateRenderBundle {
                device: self.device,
                bundle: bundle_id,
                operations,
            },
        )?;
        // Step 3 (Content timeline): Return renderBundle.
        Ok(GpuRenderBundle::new(handle, label))
    }
}
