use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    ClientId, CompilationMessageData, CompilationMessageKind, DeviceTimeline, ObjectId, RequestId,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::log_tla_event;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{add_pending, send_call, trace_client, trace_id};
use crate::webidl::bindings::create_interface_value;

type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpucompilationmessage>
#[gc_struct]
pub(crate) struct GpuCompilationMessage {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-message>
    #[ignore_trace]
    message: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-type>
    #[ignore_trace]
    message_type: String,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-linenum>
    #[ignore_trace]
    line_num: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-linepos>
    #[ignore_trace]
    line_pos: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-offset>
    #[ignore_trace]
    offset: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-length>
    #[ignore_trace]
    length: u64,
}

impl GpuCompilationMessage {
    pub(crate) fn new(data: CompilationMessageData) -> Self {
        Self {
            message: data.message,
            message_type: match data.kind {
                CompilationMessageKind::Error => String::from("error"),
                CompilationMessageKind::Warning => String::from("warning"),
                CompilationMessageKind::Info => String::from("info"),
            },
            line_num: data.line_num,
            line_pos: data.line_pos,
            offset: data.offset,
            length: data.length,
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-message>
    pub(crate) fn message(&self) -> String {
        self.message.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-type>
    pub(crate) fn message_type(&self) -> String {
        self.message_type.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-linenum>
    pub(crate) fn line_num(&self) -> u64 {
        self.line_num
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-linepos>
    pub(crate) fn line_pos(&self) -> u64 {
        self.line_pos
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-offset>
    pub(crate) fn offset(&self) -> u64 {
        self.offset
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationmessage-length>
    pub(crate) fn length(&self) -> u64 {
        self.length
    }
}

/// <https://www.w3.org/TR/webgpu/#gpucompilationinfo>
#[gc_struct]
pub(crate) struct GpuCompilationInfo {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationinfo-messages>
    messages: Vec<GpuCompilationMessage>,
}

impl GpuCompilationInfo {
    pub(crate) fn new(data: Vec<CompilationMessageData>) -> Self {
        Self {
            messages: data.into_iter().map(GpuCompilationMessage::new).collect(),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucompilationinfo-messages>
    pub(crate) fn messages(&self) -> Vec<GpuCompilationMessage> {
        self.messages.clone()
    }
}

/// <https://www.w3.org/TR/webgpu/#gpushadermodule>
#[gc_struct]
pub(crate) struct GpuShaderModule {
    /// The WebGPU client this shader module belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    #[ignore_trace]
    pub(crate) device: ObjectId,
    /// The allocator for request ids created for this shader module.
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    /// The IPC handle for the backend shader module object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuShaderModule {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuShaderModule {
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        next_request: Rc<Cell<usize>>,
        handle: ObjectHandle,
        label: String,
    ) -> Self {
        Self {
            client,
            device,
            next_request,
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
    /// Content timeline steps:
    pub(crate) fn get_compilation_info(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Note: These are the Content timeline steps of GPUShaderModule.getCompilationInfo; the Device timeline synchronization steps run in graphics handle_get_compilation_info and the later Content timeline steps run in resolve_get_compilation_info.
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the synchronization steps on the Device timeline of this.
        let request = RequestId(self.next_request.get());
        self.next_request.set(request.0 + 1);
        log_tla_event(
            ec,
            "WebGPU",
            "GetCompilationInfoCall",
            vec![
                trace_id(self.client, request.0),
                trace_id(self.client, self.device.0),
                trace_id(self.client, self.handle.id().0),
                trace_client(self.client),
            ],
        );
        add_pending(ec, WebGpuPending::CompilationInfo { request, resolvers })?;
        send_call(
            ec,
            self.client,
            DeviceTimeline::GetCompilationInfoSynchronizationSteps {
                device: self.device,
                module: self.handle.id(),
                request,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
    /// Content timeline steps:
    pub(crate) fn resolve_get_compilation_info(
        global_scope: &GlobalScope,
        request: RequestId,
        messages: Vec<CompilationMessageData>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let pending = global_scope.take_webgpu_pending_required(
            request,
            ec,
            "GPUShaderModule.getCompilationInfo",
        );
        let WebGpuPending::CompilationInfo { resolvers, .. } = &pending else {
            panic!(
                "WebGPU GPUShaderModule.getCompilationInfo reply for request {} matched a different pending variant",
                request.0
            );
        };
        let client = global_scope
            .webgpu_client_id()
            .expect("WebGPU getCompilationInfo reply requires a client id");
        // Note: These are the "Content timeline steps" issued by step 2 (Device timeline) of GPUShaderModule.getCompilationInfo; the call-time content timeline steps ran in get_compilation_info.
        log_tla_event(
            ec,
            "WebGPU",
            "Settle",
            vec![
                trace_id(client, request.0),
                String::from("resolved"),
                trace_client(client),
            ],
        );
        // Step 1: Let info be a new GPUCompilationInfo.
        // Step 2: Let messages be a list of any errors, warnings, or informational messages generated during shader module creation for this, or the empty list [] if the device was lost.
        // Step 3: For each message in messages: ...
        // Note: GpuCompilationInfo::new builds each GPUCompilationMessage
        // (steps 3.1-3.5).
        let info = GpuCompilationInfo::new(messages);
        // Step 4: Resolve promise with info.
        let value = create_interface_value::<Types, GpuCompilationInfo>(info, ec)?;
        resolvers.resolve(value, ec).map(|_| ())
    }
}
