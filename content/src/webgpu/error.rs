use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::dom::{Event, HasEvent};
use crate::js::Types;
use crate::webidl::bindings::create_interface_instance;
use crate::webidl::dom_exception::dom_exception_named_value;

use ipc_messages::webgpu::{GpuErrorData, GpuErrorKind};

type JsObject = <Types as JsTypes>::JsObject;
type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpuerror>
#[gc_struct]
pub(crate) struct GpuError {
    #[ignore_trace]
    message: String,
}

/// <https://www.w3.org/TR/webgpu/#gpuvalidationerror>
#[gc_struct]
pub(crate) struct GpuValidationError {
    #[ignore_trace]
    message: String,
}

/// <https://www.w3.org/TR/webgpu/#gpuoutofmemoryerror>
#[gc_struct]
pub(crate) struct GpuOutOfMemoryError {
    #[ignore_trace]
    message: String,
}

/// <https://www.w3.org/TR/webgpu/#gpuinternalerror>
#[gc_struct]
pub(crate) struct GpuInternalError {
    #[ignore_trace]
    message: String,
}

impl GpuError {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuerror-message>
    pub(crate) fn message(&self) -> String {
        self.message.clone()
    }
}

impl GpuValidationError {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuvalidationerror-gpuvalidationerror>
    pub(crate) fn new(message: String) -> Self {
        Self { message }
    }

    pub(crate) fn message(&self) -> String {
        self.message.clone()
    }
}

impl GpuOutOfMemoryError {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuoutofmemoryerror-gpuoutofmemoryerror>
    pub(crate) fn new(message: String) -> Self {
        Self { message }
    }

    pub(crate) fn message(&self) -> String {
        self.message.clone()
    }
}

impl GpuInternalError {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuinternalerror-gpuinternalerror>
    pub(crate) fn new(message: String) -> Self {
        Self { message }
    }

    pub(crate) fn message(&self) -> String {
        self.message.clone()
    }
}

/// <https://www.w3.org/TR/webgpu/#gpuuncapturederrorevent>
#[gc_struct]
pub(crate) struct GpuUncapturedErrorEvent {
    pub(crate) event: Event,
    pub(crate) error: JsObject,
}

impl HasEvent for GpuUncapturedErrorEvent {
    fn event(&self) -> &Event {
        &self.event
    }

    fn event_mut(&mut self) -> &mut Event {
        &mut self.event
    }
}

impl GpuUncapturedErrorEvent {
    /// <https://www.w3.org/TR/webgpu/#dom-gpuuncapturederrorevent-gpuuncapturederrorevent>
    pub(crate) fn new(
        error: JsObject,
        time_millis: f64,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Self {
        Self {
            event: Event::new(
                String::from("uncapturederror"),
                false,
                false,
                false,
                true,
                time_millis,
                ec,
            ),
            error,
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpuuncapturederrorevent-error>
    pub(crate) fn error(&self) -> JsObject {
        self.error.clone()
    }
}

pub(crate) fn create_gpu_error_object(
    data: &GpuErrorData,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsObject, Types> {
    match data.kind {
        GpuErrorKind::Validation => create_interface_instance::<Types, GpuValidationError>(
            GpuValidationError::new(data.message.clone()),
            ec,
        ),
        GpuErrorKind::OutOfMemory => create_interface_instance::<Types, GpuOutOfMemoryError>(
            GpuOutOfMemoryError::new(data.message.clone()),
            ec,
        ),
        GpuErrorKind::Internal => create_interface_instance::<Types, GpuInternalError>(
            GpuInternalError::new(data.message.clone()),
            ec,
        ),
    }
}

/// <https://webidl.spec.whatwg.org/#operationerror>
pub(crate) fn operation_error(ec: &mut dyn ExecutionContext<Types>) -> JsValue {
    dom_exception_named_value("OperationError", "", ec)
}

/// <https://webidl.spec.whatwg.org/#aborterror>
pub(crate) fn abort_error(ec: &mut dyn ExecutionContext<Types>) -> JsValue {
    dom_exception_named_value("AbortError", "", ec)
}

/// <https://www.w3.org/TR/webgpu/#gpupipelineerror>
#[gc_struct]
pub(crate) struct GpuPipelineError {
    #[ignore_trace]
    message: String,
    #[ignore_trace]
    name: String,
    #[ignore_trace]
    reason: String,
}

impl GpuPipelineError {
    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelineerror-constructor>
    pub(crate) fn new(message: String, reason: String) -> Self {
        // Step 1: Set this.name to "GPUPipelineError".
        let name = String::from("GPUPipelineError");
        // Step 2: Set this.message to message.
        // Step 3: Set this.reason to options.reason.
        Self {
            message,
            name,
            reason,
        }
    }

    /// <https://webidl.spec.whatwg.org/#dom-domexception-name>
    pub(crate) fn name(&self) -> String {
        // The name getter steps are to return this’s name.
        self.name.clone()
    }

    /// <https://webidl.spec.whatwg.org/#dom-domexception-message>
    pub(crate) fn message(&self) -> String {
        // The message getter steps are to return this’s message.
        self.message.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpupipelineerror-reason>
    pub(crate) fn reason(&self) -> String {
        self.reason.clone()
    }
}
