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
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;

pub(crate) struct BundleEncoderState {
    pub(crate) operations: Vec<RenderOp>,
    pub(crate) finished: bool,
}

/// <https://www.w3.org/TR/webgpu/#gpurenderbundle>
#[gc_struct]
pub(crate) struct GpuRenderBundle {
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
    #[ignore_trace]
    client: ClientId,
    #[ignore_trace]
    device: ObjectId,
    #[ignore_trace]
    next_object: Rc<Cell<usize>>,
    #[ignore_trace]
    state: Rc<RefCell<BundleEncoderState>>,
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

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-popdebuggroup>
    pub(crate) fn pop_debug_group(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let state = self.state.borrow();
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
            Ok(())
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpudebugcommandsmixin-insertdebugmarker>
    pub(crate) fn insert_debug_marker(
        &self,
        label: String,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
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
    ) -> Completion<JsObject, Types> {
        let operations = {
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
                Vec::new()
            } else {
                state.finished = true;
                std::mem::take(&mut state.operations)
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
        send_call(
            ec,
            self.client,
            Call::CreateRenderBundle {
                device: self.device,
                bundle: bundle_id,
                operations,
            },
        )?;
        let bundle = GpuRenderBundle::new(handle, label);
        create_interface_instance::<Types, GpuRenderBundle>(bundle, ec)
    }
}
