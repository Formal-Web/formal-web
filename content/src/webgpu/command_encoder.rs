use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{Call, ClientId, ComputeOp, EncoderOp, ObjectId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pipeline::GpuComputePipeline;
use crate::webgpu::send_call;
use crate::webgpu::{bind_group::GpuBindGroup, buffer::GpuBuffer};

type JsObject = <Types as JsTypes>::JsObject;

pub(crate) struct OpenComputePass {
    pub(crate) ops: Vec<ComputeOp>,
    pub(crate) token: Rc<()>,
}

pub(crate) struct EncoderState {
    pub(crate) client: ClientId,
    pub(crate) device: ObjectId,
    pub(crate) next_object: Rc<Cell<usize>>,
    pub(crate) operations: Vec<EncoderOp>,
    pub(crate) open_compute_pass: Option<OpenComputePass>,
    pub(crate) finished: bool,
}

impl EncoderState {
    fn is_open(&self, token: &Rc<()>) -> bool {
        self.open_compute_pass
            .as_ref()
            .is_some_and(|pass| Rc::ptr_eq(&pass.token, token))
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
                finished: false,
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

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-begincomputepass>
    pub(crate) fn begin_compute_pass(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let mut state = self.state.borrow_mut();
        let can_open = !state.finished && state.open_compute_pass.is_none();
        let client = state.client;
        let device = state.device;
        let token = Rc::new(());
        if can_open {
            state.open_compute_pass = Some(OpenComputePass {
                ops: Vec::new(),
                token: Rc::clone(&token),
            });
        }
        drop(state);
        if !can_open {
            self.report_validation_error("command encoder is locked or invalid", ec)?;
        }
        let pass = GpuComputePassEncoder {
            state: Rc::clone(&self.state),
            token,
            client,
            device,
            label: Rc::new(RefCell::new(String::new())),
        };
        crate::webidl::bindings::create_interface_instance::<Types, GpuComputePassEncoder>(pass, ec)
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
        let mut state = self.state.borrow_mut();
        let can_record = !state.finished && state.open_compute_pass.is_none();
        if can_record {
            let source = source.state.borrow().buffer;
            let destination = destination.state.borrow().buffer;
            state.operations.push(EncoderOp::CopyBufferToBuffer {
                source,
                source_offset,
                destination,
                destination_offset,
                size,
            });
        }
        drop(state);
        if !can_record {
            self.report_validation_error("command encoder is locked or invalid", ec)?;
        }
        Ok(())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
    pub(crate) fn finish(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let (client, device, next_object, operations, can_finish) = {
            let mut state = self.state.borrow_mut();
            let can_finish = !state.finished && state.open_compute_pass.is_none();
            let operations = std::mem::take(&mut state.operations);
            state.finished = true;
            (
                state.client,
                state.device,
                Rc::clone(&state.next_object),
                operations,
                can_finish,
            )
        };
        if !can_finish {
            self.report_validation_error("command encoder is locked or invalid", ec)?;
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
        send_call(
            ec,
            client,
            Call::Finish {
                device,
                command_buffer: command_buffer_id,
                operations,
            },
        )?;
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
        let open = state.is_open(&self.token) && !state.finished;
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

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-setbindgroup>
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

    /// <https://www.w3.org/TR/webgpu/#dom-gpucomputepassencoder-end>
    pub(crate) fn end(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        let mut state = self.state.borrow_mut();
        if state.is_open(&self.token) {
            let pass = state
                .open_compute_pass
                .take()
                .expect("open pass checked above");
            state.operations.push(EncoderOp::ComputePass(pass.ops));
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
