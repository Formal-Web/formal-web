use std::cell::Cell;
use std::rc::Rc;

use ipc_messages::graphics::GraphicsCommand;
use ipc_messages::webgpu::{
    AdapterOptions, AdapterReply, ClientId, DeviceTimeline, ObjectId, RequestId, WebGpuCommand,
};
use js_engine::gc_struct;
use js_engine::{Completion, ExecutionContext, JsTypes};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::adapter::{GpuAdapter, WgslLanguageFeatures};
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{add_pending, send_call, trace_client, trace_id};
use crate::webidl::bindings::create_interface_value;

type JsValue = <Types as JsTypes>::JsValue;

/// <https://www.w3.org/TR/webgpu/#gpu-interface>
#[gc_struct]
pub(crate) struct Gpu {
    /// The WebGPU client this GPU belongs to.
    #[ignore_trace]
    pub(crate) client: ClientId,
    /// The allocator for object ids created for this realm.
    #[ignore_trace]
    pub(crate) next_object: Rc<Cell<usize>>,
    /// The allocator for request ids created for this realm.
    #[ignore_trace]
    pub(crate) next_request: Rc<Cell<usize>>,
}

impl Gpu {
    pub(crate) fn new(client: ClientId) -> Self {
        Self {
            client,
            next_object: Rc::new(Cell::new(1)),
            next_request: Rc::new(Cell::new(1)),
        }
    }

    pub(crate) fn from_shared(
        client: ClientId,
        next_object: Rc<Cell<usize>>,
        next_request: Rc<Cell<usize>>,
    ) -> Self {
        Self {
            client,
            next_object,
            next_request,
        }
    }

    pub(crate) fn allocate_object(&self) -> ObjectId {
        let id = self.next_object.get();
        self.next_object.set(id + 1);
        ObjectId(id)
    }

    pub(crate) fn allocate_request(&self) -> RequestId {
        let id = self.next_request.get();
        self.next_request.set(id + 1);
        RequestId(id)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
    /// Content timeline steps:
    pub(crate) fn request_adapter(
        &self,
        options: AdapterOptions,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Note: These are the initial Content timeline steps of GPU.requestAdapter; the Device timeline steps run in graphics handle_request_adapter and the resolution Content timeline steps run in resolve_request_adapter.
        // Step 1: Let contentTimeline be the current Content timeline.
        // Step 2: Let promise be a new promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 3: Issue the initialization steps on the Device timeline of this.
        let request = self.allocate_request();
        let adapter = self.allocate_object();
        log_tla_event(
            ec,
            "WebGPU",
            "RequestAdapterCall",
            vec![
                trace_id(self.client, request.0),
                String::from("none"),
                trace_id(self.client, adapter.0),
                trace_client(self.client),
            ],
        );
        add_pending(
            ec,
            WebGpuPending::Adapter {
                request,
                adapter,
                next_object: Rc::clone(&self.next_object),
                next_request: Rc::clone(&self.next_request),
                resolvers,
            },
        )?;
        send_call(
            ec,
            self.client,
            DeviceTimeline::RequestAdapterInitialisationSteps {
                request,
                adapter,
                options,
            },
        )?;
        // Step 4: Return promise.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
    /// Content timeline steps:
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_request_adapter(
        global_scope: &GlobalScope,
        client: ClientId,
        request: RequestId,
        adapter: Option<AdapterReply>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        let pending = global_scope.take_webgpu_pending_required(request, ec, "GPU.requestAdapter");
        let WebGpuPending::Adapter {
            adapter: adapter_id,
            next_object,
            next_request,
            resolvers,
            ..
        } = &pending
        else {
            panic!(
                "WebGPU GPU.requestAdapter reply for request {} matched a different pending variant",
                request.0
            );
        };
        let adapter_id = *adapter_id;
        let gpu = Gpu::from_shared(client, Rc::clone(next_object), Rc::clone(next_request));
        // Note: These are the "Content timeline steps" issued by step 4 (Device timeline) of GPU.requestAdapter; the initial content timeline steps ran in request_adapter.
        // Step 1: If adapter is not null:
        let value = if let Some(reply) = adapter {
            // Step 1.1: Resolve promise with a new GPUAdapter encapsulating adapter.
            let adapter = GpuAdapter::new(
                client,
                adapter_id,
                Rc::clone(&gpu.next_object),
                Rc::clone(&gpu.next_request),
                reply,
            );
            let value = create_interface_value::<Types, GpuAdapter>(adapter, ec)?;
            log_tla_event(
                ec,
                "WebGPU",
                "AdapterCreated",
                vec![
                    trace_id(client, request.0),
                    trace_id(client, adapter_id.0),
                    trace_client(client),
                ],
            );
            value
        } else {
            // Step 1.2: Resolve promise with null.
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
            ec.value_null()
        };
        resolvers.resolve(value, ec).map(|_| ())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpu-getpreferredcanvasformat>
    /// Content timeline steps:
    pub(crate) fn get_preferred_canvas_format(&self) -> String {
        // Step 1: Return either "rgba8unorm" or "bgra8unorm", depending on which format is optimal for displaying WebGPU canvases on this system.
        String::from("rgba8unorm")
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpu-wgsllanguagefeatures>
    pub(crate) fn wgsl_language_features(&self) -> WgslLanguageFeatures {
        WgslLanguageFeatures::new()
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-navigatorgpu-gpu>
pub(crate) fn gpu(ec: &mut dyn ExecutionContext<Types>) -> Completion<JsValue, Types> {
    with_global_scope(ec, |global_scope, ec| {
        if let Some(object) = global_scope.webgpu_gpu(ec) {
            return Ok(object);
        }
        let event_loop = global_scope
            .event_loop_id()
            .ok_or_else(|| ec.new_type_error("the realm has no event loop for a WebGPU client"))?;
        let client = ClientId {
            event_loop,
            uuid: uuid::Uuid::new_v4(),
        };
        let Some(reply_sender) = global_scope.webgpu_reply_sender() else {
            return Err(ec.new_type_error("WebGPU reply channel is unavailable"));
        };
        let Some(graphics_sender) = global_scope.graphics_sender() else {
            return Err(ec.new_type_error("WebGPU graphics channel is unavailable"));
        };
        let gpu = Gpu::new(client);
        let value = create_interface_value::<Types, Gpu>(gpu, ec)?;
        global_scope.set_webgpu_gpu(value.clone(), client, ec);
        let command = GraphicsCommand::WebGpu(WebGpuCommand::RegisterClient {
            client,
            reply: reply_sender,
        });
        if let Err(send_error) = graphics_sender.send(command) {
            log::error!("failed to register WebGPU client: {send_error}");
        }
        Ok(value)
    })
}
