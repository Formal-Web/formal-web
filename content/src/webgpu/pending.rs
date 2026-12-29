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
    Adapter {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        adapter: ObjectId,
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        #[ignore_trace]
        next_request: Rc<Cell<usize>>,
        resolvers: PromiseResolvers<Types>,
    },
    Device {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        device: ObjectId,
        #[ignore_trace]
        adapter_reply: AdapterReply,
        #[ignore_trace]
        features: Features,
        #[ignore_trace]
        label: String,
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        #[ignore_trace]
        next_request: Rc<Cell<usize>>,
        #[ignore_trace]
        consumed: Rc<Cell<bool>>,
        resolvers: PromiseResolvers<Types>,
    },
    Map {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        device: ObjectId,
        #[ignore_trace]
        mode_flags: u32,
        #[ignore_trace]
        offset: u64,
        #[ignore_trace]
        size: u64,
        #[ignore_trace]
        state: Rc<RefCell<BufferState>>,
        resolvers: PromiseResolvers<Types>,
    },
    WorkDone {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        device: ObjectId,
        resolvers: PromiseResolvers<Types>,
    },
    ErrorScope {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        device: ObjectId,
        resolvers: PromiseResolvers<Types>,
    },
    CompilationInfo {
        #[ignore_trace]
        request: RequestId,
        resolvers: PromiseResolvers<Types>,
    },
    ComputePipeline {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        pipeline: ObjectId,
        #[ignore_trace]
        device: ObjectId,
        #[ignore_trace]
        label: String,
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
        resolvers: PromiseResolvers<Types>,
    },
    RenderPipeline {
        #[ignore_trace]
        request: RequestId,
        #[ignore_trace]
        pipeline: ObjectId,
        #[ignore_trace]
        device: ObjectId,
        #[ignore_trace]
        label: String,
        #[ignore_trace]
        next_object: Rc<Cell<usize>>,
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
