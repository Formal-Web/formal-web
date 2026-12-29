use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::webgpu::{AdapterReply, ObjectId, RequestId};
use js_engine::PromiseResolvers;
use js_engine::gc_struct;
use wgpu_types::Features;

use crate::js::Types;
use crate::webgpu::buffer::BufferState;

/// A pending WebGPU promise and the captured state its reply task needs.
#[gc_struct]
pub(crate) enum WebGpuPending {
    /// A pending `GPU.requestAdapter` request.
    Adapter {
        /// The request id awaiting the adapter reply.
        #[ignore_trace]
        request: RequestId,
        /// The backend adapter object id to create on success.
        #[ignore_trace]
        adapter: ObjectId,
        /// The allocator for object ids created through the adapter.
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        /// The allocator for request ids created through the adapter.
        #[ignore_trace]
        next_request: Rc<Cell<usize>>,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUAdapter.requestDevice` request.
    Device {
        /// The request id awaiting the device reply.
        #[ignore_trace]
        request: RequestId,
        /// The backend device object id.
        #[ignore_trace]
        device: ObjectId,
        /// The adapter's capabilities and identifying information.
        #[ignore_trace]
        adapter_reply: AdapterReply,
        /// The features requested for the device.
        #[ignore_trace]
        features: Features,
        /// The label for the device.
        #[ignore_trace]
        label: String,
        /// The allocator for object ids created through the device.
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        /// The allocator for request ids created through the device.
        #[ignore_trace]
        next_request: Rc<Cell<usize>>,
        /// Tracks whether the adapter has been consumed.
        #[ignore_trace]
        consumed: Rc<Cell<bool>>,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUBuffer.mapAsync` request.
    Map {
        /// The request id awaiting the map reply.
        #[ignore_trace]
        request: RequestId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
        #[ignore_trace]
        device: ObjectId,
        /// The requested `GPUMapMode` flags.
        #[ignore_trace]
        mode_flags: u32,
        /// The byte offset of the mapped range.
        #[ignore_trace]
        offset: u64,
        /// The byte length of the mapped range.
        #[ignore_trace]
        size: u64,
        /// The buffer state to update when the reply arrives.
        #[ignore_trace]
        state: Rc<RefCell<BufferState>>,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUQueue.onSubmittedWorkDone` request.
    WorkDone {
        /// The request id awaiting the queue reply.
        #[ignore_trace]
        request: RequestId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
        #[ignore_trace]
        device: ObjectId,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUDevice.popErrorScope` request.
    ErrorScope {
        /// The request id awaiting the error-scope reply.
        #[ignore_trace]
        request: RequestId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
        #[ignore_trace]
        device: ObjectId,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUShaderModule.getCompilationInfo` request.
    CompilationInfo {
        /// The request id awaiting the compilation-info reply.
        #[ignore_trace]
        request: RequestId,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUDevice.createComputePipelineAsync` request.
    ComputePipeline {
        /// The request id awaiting the pipeline reply.
        #[ignore_trace]
        request: RequestId,
        /// The backend pipeline object id to create on success.
        #[ignore_trace]
        pipeline: ObjectId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
        #[ignore_trace]
        device: ObjectId,
        /// The label for the pipeline.
        #[ignore_trace]
        label: String,
        /// The allocator for object ids created through the pipeline.
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
    /// A pending `GPUDevice.createRenderPipelineAsync` request.
    RenderPipeline {
        /// The request id awaiting the pipeline reply.
        #[ignore_trace]
        request: RequestId,
        /// The backend pipeline object id to create on success.
        #[ignore_trace]
        pipeline: ObjectId,
        /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
        #[ignore_trace]
        device: ObjectId,
        /// The label for the pipeline.
        #[ignore_trace]
        label: String,
        /// The allocator for object ids created through the pipeline.
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        /// The promise resolvers for the request.
        resolvers: PromiseResolvers<Types>,
    },
}

impl WebGpuPending {
    pub(crate) fn request_id(&self) -> Option<RequestId> {
        match self {
            Self::Adapter { request, .. }
            | Self::Device { request, .. }
            | Self::Map { request, .. }
            | Self::WorkDone { request, .. }
            | Self::ErrorScope { request, .. }
            | Self::CompilationInfo { request, .. }
            | Self::ComputePipeline { request, .. }
            | Self::RenderPipeline { request, .. } => Some(*request),
        }
    }

    pub(crate) fn device_id(&self) -> Option<ObjectId> {
        match self {
            Self::Adapter { .. } => None,
            Self::Device { device, .. }
            | Self::Map { device, .. }
            | Self::WorkDone { device, .. }
            | Self::ErrorScope { device, .. }
            | Self::ComputePipeline { device, .. }
            | Self::RenderPipeline { device, .. } => Some(*device),
            Self::CompilationInfo { .. } => None,
        }
    }
}
