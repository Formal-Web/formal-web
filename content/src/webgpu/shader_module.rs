use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{
    Call, ClientId, CompilationMessageData, CompilationMessageKind, RequestId,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes, PromiseResolvers};

use crate::js::Types;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{add_pending, send_call};
use crate::webidl::bindings::create_interface_instance;

type JsObject = <Types as JsTypes>::JsObject;
type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpucompilationmessage>
#[gc_struct]
pub(crate) struct GpuCompilationMessage {
    #[ignore_trace]
    message: String,
    #[ignore_trace]
    message_type: String,
    #[ignore_trace]
    line_num: u64,
    #[ignore_trace]
    line_pos: u64,
    #[ignore_trace]
    offset: u64,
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
    #[ignore_trace]
    pub(crate) client: ClientId,
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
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
        next_request: Rc<Cell<usize>>,
        handle: ObjectHandle,
        label: String,
    ) -> Self {
        Self {
            client,
            next_request,
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
    pub(crate) fn get_compilation_info(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the initialization steps on the Device timeline of this.
        let request = RequestId(self.next_request.get());
        self.next_request.set(request.0 + 1);
        add_pending(ec, WebGpuPending::CompilationInfo { request, resolvers })?;
        send_call(
            ec,
            self.client,
            Call::GetCompilationInfo {
                module: self.handle.id(),
                request,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
    pub(crate) fn resolve_get_compilation_info(
        messages: Vec<CompilationMessageData>,
        resolvers: PromiseResolvers<Types>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Content timeline resolution steps:
        // Resolve promise with a new GPUCompilationInfo.
        let info = create_compilation_info_object(messages, ec)?;
        resolvers
            .resolve(Types::value_from_object(info), ec)
            .map(|_| ())
    }
}

pub(crate) fn create_compilation_info_object(
    messages: Vec<CompilationMessageData>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsObject, Types> {
    create_interface_instance::<Types, GpuCompilationInfo>(GpuCompilationInfo::new(messages), ec)
}
