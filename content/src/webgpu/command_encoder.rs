use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    Call, ClientId, ComputeOp, EncoderOp, ObjectId, QueryType, RenderLoadOp, RenderOp,
    RenderPassDescriptorData, RenderStoreOp, TexelCopyBufferInfoData, TexelCopyTextureInfoData,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};
use wgpu_types::{Extent3d, IndexFormat};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pipeline::GpuComputePipeline;
use crate::webgpu::pipeline::GpuRenderPipeline;
use crate::webgpu::query_set::GpuQuerySet;
use crate::webgpu::send_call;
use crate::webgpu::texture::GpuTextureView;
use crate::webgpu::{bind_group::GpuBindGroup, buffer::GpuBuffer};

type JsObject = <Types as JsTypes>::JsObject;

pub(crate) struct ComputePassTimestampWrites {
    pub(crate) query_set: GpuQuerySet,
    pub(crate) beginning_of_pass_write_index: Option<u32>,
    pub(crate) end_of_pass_write_index: Option<u32>,
}

pub(crate) struct ComputePassDescriptor {
    pub(crate) label: String,
    pub(crate) timestamp_writes: Option<ComputePassTimestampWrites>,
}

pub(crate) struct OpenComputePass {
    pub(crate) ops: Vec<ComputeOp>,
    pub(crate) token: Rc<()>,
    pub(crate) debug_group_depth: i32,
    pub(crate) valid: bool,
}

pub(crate) struct OpenRenderPass {
    pub(crate) descriptor: RenderPassDescriptorData,
    pub(crate) ops: Vec<RenderOp>,
    pub(crate) token: Rc<()>,
    pub(crate) debug_group_depth: i32,
    pub(crate) valid: bool,
}

pub(crate) struct EncoderState {
    pub(crate) client: ClientId,
    pub(crate) device: ObjectId,
    pub(crate) next_object: Rc<Cell<usize>>,
    pub(crate) operations: Vec<EncoderOp>,
    pub(crate) open_compute_pass: Option<OpenComputePass>,
    pub(crate) open_render_pass: Option<OpenRenderPass>,
    pub(crate) finished: bool,
    pub(crate) valid: bool,
    pub(crate) debug_group_depth: i32,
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
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<EncoderState>>,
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
            || query_set.ty() != QueryType::Timestamp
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
    ) -> Completion<JsObject, Types> {
        let mut state = self.state.borrow_mut();
        let can_open = state.can_record();
        let ended = state.finished;
        let client = state.client;
        let device = state.device;
        let label = descriptor.label;
        let token = Rc::new(());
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
        let pass = GpuComputePassEncoder {
            state: Rc::clone(&self.state),
            token,
            client,
            device,
            label: Rc::new(RefCell::new(label)),
        };
        crate::webidl::bindings::create_interface_instance::<Types, GpuComputePassEncoder>(pass, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-beginrenderpass>
    pub(crate) fn begin_render_pass(
        &self,
        descriptor: RenderPassDescriptorData,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        // Step 1: Let pass be a new GPURenderPassEncoder object.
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
        let pass = GpuRenderPassEncoder {
            state: Rc::clone(&self.state),
            token,
            client,
            device,
            label: Rc::new(RefCell::new(label)),
        };
        crate::webidl::bindings::create_interface_instance::<Types, GpuRenderPassEncoder>(pass, ec)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-copybuffertobuffer>
    pub(crate) fn copy_buffer_to_buffer(
        &self,
        source: GpuBuffer,
        source_offset: u64,
        destination: GpuBuffer,
        destination_offset: u64,
        size: u64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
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
        source: TexelCopyBufferInfoData,
        destination: TexelCopyTextureInfoData,
        copy_size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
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
        source: TexelCopyTextureInfoData,
        destination: TexelCopyBufferInfoData,
        copy_size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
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
        source: TexelCopyTextureInfoData,
        destination: TexelCopyTextureInfoData,
        copy_size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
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
    ) -> Completion<JsObject, Types> {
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
            state.finished = true;
            (
                state.client,
                state.device,
                Rc::clone(&state.next_object),
                operations,
                validation_succeeded,
            )
        };
        if !validation_succeeded {
            self.report_validation_error("command encoder is invalid", ec)?;
        }
        let command_buffer_id = ObjectId(next_object.get());
        next_object.set(command_buffer_id.0 + 1);
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(command_buffer_id))
        })?;
        let command_buffer = GpuCommandBuffer {
            handle,
            label: Rc::new(RefCell::new(String::new())),
        };
        let object = crate::webidl::bindings::create_interface_instance::<Types, GpuCommandBuffer>(
            command_buffer,
            ec,
        )?;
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
        Ok(object)
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucommandbuffer>
#[gc_struct]
pub(crate) struct GpuCommandBuffer {
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<EncoderState>>,
    #[ignore_trace]
    pub(crate) token: Rc<()>,
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) device: ObjectId,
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
        let mut state = self.state.borrow_mut();
        if state.is_compute_open(&self.token) {
            let pass = state
                .open_compute_pass
                .take()
                .expect("open pass checked above");
            let valid = pass.valid && pass.debug_group_depth == 0;
            state.operations.push(EncoderOp::ComputePass(pass.ops));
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
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<EncoderState>>,
    #[ignore_trace]
    pub(crate) token: Rc<()>,
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) device: ObjectId,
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
        self.with_open_pass(ec, |ops| {
            ops.push(RenderOp::BeginOcclusionQuery(query_index));
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpurenderpassencoder-endocclusionquery>
    pub(crate) fn end_occlusion_query(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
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

#[allow(dead_code)]
fn _keep_unused(_: RenderLoadOp, _: RenderStoreOp, _: GpuTextureView, _: Option<ObjectId>) {}
