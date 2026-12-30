use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use ipc::IpcSharedRegion;
use ipc_messages::webgpu::{Call, ClientId, ObjectId, RequestId};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes, TypedArrayElementType};
use wgpu_types::{Extent3d, TexelCopyBufferLayout, TexelCopyTextureInfo};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::with_global_scope;
use crate::webgpu::buffer::GpuBuffer;
use crate::webgpu::command_encoder::GpuCommandBuffer;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{
    add_pending, send_call, send_call_with_shmem, trace_method_call, trace_promise_call,
    trace_promise_settled,
};
use crate::webidl::buffer_source::AllowSharedBufferSource;
use crate::webidl::dom_exception::dom_exception_named_value;

type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpuqueue>
#[gc_struct]
pub(crate) struct GpuQueue {
    /// The WebGPU client this queue belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// The allocator for request ids created for this queue.
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    /// The IPC handle for the backend queue object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuQueue {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuQueue {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        queue: ObjectId,
        next_request: Rc<Cell<usize>>,
        handle: ObjectHandle,
    ) -> Self {
        let _ = queue;
        Self {
            client,
            device,
            next_request,
            handle,
            label: Rc::new(RefCell::new(String::new())),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
    pub(crate) fn submit(
        &self,
        command_buffers: Vec<GpuCommandBuffer>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Issue the subsequent steps on the Device timeline of this:
        // Note: the device-timeline steps run in the graphics process's
        // handle_submit; the command buffer ids travel to the backend, which
        // holds them until the next flush.
        let queue = self.handle.id();
        let ids: Vec<ObjectId> = command_buffers
            .iter()
            .map(|command_buffer| command_buffer.handle.id())
            .collect();
        let mut trace_objects = vec![queue];
        trace_objects.extend(ids.iter().copied());
        trace_method_call(ec, self.client, "QueueSubmitCall", trace_objects);
        send_call(
            ec,
            self.client,
            Call::Submit {
                queue,
                command_buffers: ids,
            },
        )?;
        with_global_scope(ec, |global_scope, _ec| {
            global_scope.set_webgpu_needs_flush(true);
            Ok(())
        })
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
    pub(crate) fn on_submitted_work_done(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the synchronization steps on the Device timeline of this.
        let request = RequestId(self.next_request.get());
        self.next_request.set(request.0 + 1);
        trace_promise_call(ec, "OnSubmittedWorkDone", self.client, request, self.device);
        add_pending(
            ec,
            WebGpuPending::WorkDone {
                request,
                device: self.device,
                resolvers,
            },
        )?;
        send_call(
            ec,
            self.client,
            Call::OnSubmittedWorkDone {
                queue: self.handle.id(),
                request,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
    pub(crate) fn resolve_on_submitted_work_done(
        global_scope: &GlobalScope,
        client: ClientId,
        request: RequestId,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
            return Ok(());
        };
        let WebGpuPending::WorkDone { resolvers, .. } = pending else {
            return Ok(());
        };
        trace_promise_settled(ec, client, request);
        // Step 1 (Content timeline): Resolve promise.
        resolvers.resolve(ec.value_undefined(), ec).map(|_| ())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
    pub(crate) fn write_buffer(
        &self,
        buffer: GpuBuffer,
        buffer_offset: u64,
        data: AllowSharedBufferSource,
        data_offset: Option<u64>,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: If data is an ArrayBuffer or DataView, let the element type
        // be "byte". Otherwise, data is a TypedArray; let the element type be
        // the type of the TypedArray.
        let element_size = match &data {
            AllowSharedBufferSource::TypedArray(typed_array) => {
                let element_type = ec
                    .typed_array_element_type(typed_array)
                    .unwrap_or(TypedArrayElementType::Uint8);
                element_type_byte_size(element_type)
            }
            _ => 1,
        };
        let byte_length = data.byte_length(ec)? as u64;
        // Step 2: Let dataSize be the size of data, in elements.
        let data_size = byte_length / element_size;
        let data_offset = data_offset.unwrap_or(0);
        // Step 3: If size is missing, let contentsSize be dataSize − dataOffset.
        // Otherwise, let contentsSize be size.
        let Some(contents_size) = size.or_else(|| data_size.checked_sub(data_offset)) else {
            return Err(dom_exception_named_value("OperationError", "", ec));
        };
        // Step 4: If any of the following conditions are unsatisfied,
        // throw an OperationError and return.
        let contents_bytes = contents_size
            .checked_mul(element_size)
            .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?;
        let end = data_offset
            .checked_add(contents_size)
            .ok_or_else(|| dom_exception_named_value("OperationError", "", ec))?;
        if end > data_size || contents_bytes % 4 != 0 {
            return Err(dom_exception_named_value("OperationError", "", ec));
        }
        // Step 5: Let dataContents be a copy of the bytes held by data.
        let bytes = data.get_a_copy_of_the_buffer_source(ec)?;
        // Step 6: Let contents be the contentsSize elements of dataContents
        // starting at an offset of dataOffset elements.
        let start = (data_offset * element_size) as usize;
        let length = contents_bytes as usize;
        let Some(end_byte) = start.checked_add(length) else {
            return Err(dom_exception_named_value("OperationError", "", ec));
        };
        if end_byte > bytes.len() {
            return Err(dom_exception_named_value("OperationError", "", ec));
        }
        let contents = bytes[start..end_byte].to_vec();
        // Step 7: Issue the subsequent steps on the Device timeline of this.
        // Note: the device timeline validation steps run in the backend; the
        // bytes are copied into shared memory before returning.
        let mut shmem = HashMap::new();
        shmem.insert(0usize, IpcSharedRegion::from_bytes(&contents));
        let queue = self.handle.id();
        let target = buffer.state.borrow().buffer;
        trace_method_call(ec, self.client, "QueueWriteBufferCall", vec![queue, target]);
        send_call_with_shmem(
            ec,
            self.client,
            Call::WriteBuffer {
                queue,
                buffer: target,
                offset: buffer_offset,
                data_shmem_key: 0,
                data_len: contents.len(),
            },
            shmem,
        )
    }
    /// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
    pub(crate) fn write_texture(
        &self,
        destination: TexelCopyTextureInfo<ObjectId>,
        data: AllowSharedBufferSource,
        data_layout: TexelCopyBufferLayout,
        size: Extent3d,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Note: steps 1-2 (GPUOrigin3D and GPUExtent3D shape validation) are not
        // performed here.
        // Step 3: Let dataBytes be a copy of the bytes held by the buffer source data.
        let contents = data.get_a_copy_of_the_buffer_source(ec)?;
        let offset = data_layout.offset as usize;
        if offset > contents.len() {
            return Err(dom_exception_named_value("OperationError", "", ec));
        }
        // Step 4: Issue the subsequent steps on the Device timeline of this.
        let data_len = contents.len();
        let mut shmem = HashMap::new();
        shmem.insert(0usize, IpcSharedRegion::from_bytes(&contents));
        let queue = self.handle.id();
        trace_method_call(
            ec,
            self.client,
            "QueueWriteTextureCall",
            vec![queue, destination.texture],
        );
        send_call_with_shmem(
            ec,
            self.client,
            Call::WriteTexture {
                queue,
                destination,
                data_shmem_key: 0,
                data_len,
                layout: data_layout,
                size,
            },
            shmem,
        )
    }
}

fn element_type_byte_size(element_type: TypedArrayElementType) -> u64 {
    match element_type {
        TypedArrayElementType::Int8
        | TypedArrayElementType::Uint8
        | TypedArrayElementType::Uint8Clamped => 1,
        TypedArrayElementType::Int16
        | TypedArrayElementType::Uint16
        | TypedArrayElementType::Float16 => 2,
        TypedArrayElementType::Int32
        | TypedArrayElementType::Uint32
        | TypedArrayElementType::Float32 => 4,
        TypedArrayElementType::Float64
        | TypedArrayElementType::BigInt64
        | TypedArrayElementType::BigUint64 => 8,
    }
}
