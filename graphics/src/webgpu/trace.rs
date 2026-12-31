//! Trace events for `verification/tla_specs/WebGPU.tla`.
//!
//! `Submit` records the Device-timeline validation and holding of command
//! buffers; the Queue-timeline submission is traced as `FlushDevice` from
//! `flush_device`.

use ipc_messages::webgpu::{
    BindGroupResourceDescriptor, ClientId, DeviceTimeline, ObjectId, RequestId,
};
use verification::{TraceSender, log_event as send_log_event};

pub(super) struct TracedOperation {
    event: &'static str,
    created: Option<ObjectId>,
    device: ObjectId,
    kind: Option<&'static str>,
    dependencies: Vec<ObjectId>,
}

impl TracedOperation {
    pub(super) fn set_dependencies(&mut self, dependencies: Vec<ObjectId>) {
        self.dependencies = dependencies;
    }

    pub(super) fn device(&self) -> ObjectId {
        self.device
    }
}

fn create(
    created: ObjectId,
    device: ObjectId,
    kind: &'static str,
    dependencies: Vec<ObjectId>,
) -> TracedOperation {
    TracedOperation {
        event: "Create",
        created: Some(created),
        device,
        kind: Some(kind),
        dependencies,
    }
}

/// The object a call creates or submits, with the objects it is created from.
/// `queue_device` is the device of the queue a `Submit` call names.
pub(super) fn traced_operation(
    call: &DeviceTimeline,
    queue_device: impl Fn(ObjectId) -> Option<ObjectId>,
) -> Option<TracedOperation> {
    Some(match call {
        DeviceTimeline::CreateBufferInitialisationSteps { device, buffer, .. } => {
            create(*buffer, *device, "buffer", Vec::new())
        }
        DeviceTimeline::CreateShaderModuleInitialisationSteps { device, module, .. } => {
            create(*module, *device, "shaderModule", Vec::new())
        }
        DeviceTimeline::CreateSamplerInitialisationSteps {
            device, sampler, ..
        } => create(*sampler, *device, "sampler", Vec::new()),
        DeviceTimeline::CreateQuerySetInitialisationSteps {
            device, query_set, ..
        } => create(*query_set, *device, "querySet", Vec::new()),
        DeviceTimeline::CreateTextureInitialisationSteps {
            device, texture, ..
        }
        | DeviceTimeline::CreateCanvasTextureInitialisationSteps {
            device, texture, ..
        } => create(*texture, *device, "texture", Vec::new()),
        DeviceTimeline::CreateTextureViewInitialisationSteps {
            device,
            texture,
            view,
            ..
        } => create(*view, *device, "textureView", vec![*texture]),
        DeviceTimeline::CreateBindGroupLayoutInitialisationSteps { device, layout, .. } => {
            create(*layout, *device, "bindGroupLayout", Vec::new())
        }
        DeviceTimeline::CreatePipelineLayoutInitialisationSteps {
            device,
            layout,
            descriptor,
        } => create(
            *layout,
            *device,
            "pipelineLayout",
            descriptor
                .bind_group_layouts
                .iter()
                .flatten()
                .copied()
                .collect(),
        ),
        DeviceTimeline::CreateBindGroupInitialisationSteps {
            device,
            group,
            descriptor,
        } => {
            let resources = descriptor
                .entries
                .iter()
                .map(|entry| match &entry.resource {
                    BindGroupResourceDescriptor::Buffer { buffer, .. } => *buffer,
                    BindGroupResourceDescriptor::Sampler(id)
                    | BindGroupResourceDescriptor::Texture(id)
                    | BindGroupResourceDescriptor::TextureView(id) => *id,
                });
            create(
                *group,
                *device,
                "bindGroup",
                std::iter::once(descriptor.layout)
                    .chain(resources)
                    .collect(),
            )
        }
        DeviceTimeline::CreateComputePipelineInitialisationSteps {
            device,
            pipeline,
            descriptor,
        } => create(
            *pipeline,
            *device,
            "computePipeline",
            descriptor
                .layout
                .into_iter()
                .chain([descriptor.module])
                .collect(),
        ),
        DeviceTimeline::CreateRenderPipelineInitialisationSteps {
            device,
            pipeline,
            descriptor,
        } => create(
            *pipeline,
            *device,
            "renderPipeline",
            descriptor
                .layout
                .into_iter()
                .chain([descriptor.vertex.module])
                .chain(descriptor.fragment.as_ref().map(|fragment| fragment.module))
                .collect(),
        ),
        DeviceTimeline::GetBindGroupLayoutInitialisationSteps {
            device,
            pipeline,
            layout,
            ..
        } => create(*layout, *device, "bindGroupLayout", vec![*pipeline]),
        DeviceTimeline::CommandEncoderFinishSteps {
            device,
            command_buffer,
            ..
        } => TracedOperation {
            event: "Finish",
            created: Some(*command_buffer),
            device: *device,
            kind: Some("commandBuffer"),
            dependencies: Vec::new(),
        },
        DeviceTimeline::FinishRenderBundleFinishSteps { device, bundle, .. } => {
            create(*bundle, *device, "renderBundle", Vec::new())
        }
        DeviceTimeline::QueueSubmitSubsequentSteps {
            queue,
            command_buffers,
        } => TracedOperation {
            event: "Submit",
            created: None,
            device: queue_device(*queue)?,
            kind: None,
            dependencies: command_buffers.clone(),
        },
        DeviceTimeline::QueueWriteBufferSubsequentSteps { queue, buffer, .. } => TracedOperation {
            event: "WriteBuffer",
            created: None,
            device: queue_device(*queue)?,
            kind: None,
            dependencies: vec![*buffer],
        },
        DeviceTimeline::QueueWriteTextureSubsequentSteps {
            queue, destination, ..
        } => TracedOperation {
            event: "WriteTexture",
            created: None,
            device: queue_device(*queue)?,
            kind: None,
            dependencies: vec![destination.texture],
        },
        DeviceTimeline::MapAsyncValidationSteps { device, buffer, .. } => TracedOperation {
            event: "MapAsyncDevice",
            created: None,
            device: *device,
            kind: None,
            dependencies: vec![*buffer],
        },
        _ => return None,
    })
}

pub(super) fn log_operation(
    sender: &TraceSender,
    client: ClientId,
    operation: TracedOperation,
    errored: bool,
) {
    let mut args = Vec::new();
    if let Some(created) = operation.created {
        args.push(trace_id(client, created));
    }
    args.push(trace_id(client, operation.device));
    args.push(String::from(if errored { "errored" } else { "ok" }));
    if let Some(kind) = operation.kind {
        args.push(String::from(kind));
    }
    args.extend(
        operation
            .dependencies
            .into_iter()
            .map(|id| trace_id(client, id)),
    );
    args.push(client_id(client));
    send_log_event(
        sender,
        "WebGPU",
        "formal-web:graphics",
        operation.event,
        args,
    );
}

pub(super) fn trace_id(client: ClientId, id: ObjectId) -> String {
    format!("{}:{}", client.uuid, id.0)
}

pub(super) fn request_id(client: ClientId, request: RequestId) -> String {
    format!("{}:{}", client.uuid, request.0)
}

pub(super) fn client_id(client: ClientId) -> String {
    client.uuid.to_string()
}

pub(super) fn log_event(sender: &TraceSender, event: &str, args: Vec<String>) {
    send_log_event(sender, "WebGPU", "formal-web:graphics", event, args);
}
