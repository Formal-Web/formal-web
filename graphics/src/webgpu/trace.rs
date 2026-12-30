//! Trace events for `verification/tla_specs/WebGPU.tla`.

use ipc_messages::webgpu::{BindGroupResourceDescriptor, Call, ClientId, ObjectId};
use verification::{TraceSender, log_event};

pub(super) struct TracedOperation {
    event: &'static str,
    created: Option<ObjectId>,
    device: ObjectId,
    dependencies: Vec<ObjectId>,
}

impl TracedOperation {
    pub(super) fn set_dependencies(&mut self, dependencies: Vec<ObjectId>) {
        self.dependencies = dependencies;
    }
}

fn create(created: ObjectId, device: ObjectId, dependencies: Vec<ObjectId>) -> TracedOperation {
    TracedOperation {
        event: "Create",
        created: Some(created),
        device,
        dependencies,
    }
}

/// The object a call creates or submits, with the objects it is created from.
/// `queue_device` is the device of the queue a `Submit` call names.
pub(super) fn traced_operation(
    call: &Call,
    queue_device: impl Fn(ObjectId) -> Option<ObjectId>,
) -> Option<TracedOperation> {
    Some(match call {
        Call::CreateBuffer { device, buffer, .. } => create(*buffer, *device, Vec::new()),
        Call::CreateShaderModule { device, module, .. } => create(*module, *device, Vec::new()),
        Call::CreateSampler {
            device, sampler, ..
        } => create(*sampler, *device, Vec::new()),
        Call::CreateQuerySet {
            device, query_set, ..
        } => create(*query_set, *device, Vec::new()),
        Call::CreateTexture {
            device, texture, ..
        }
        | Call::CreateCanvasTexture {
            device, texture, ..
        } => create(*texture, *device, Vec::new()),
        Call::CreateTextureView {
            device,
            texture,
            view,
            ..
        } => create(*view, *device, vec![*texture]),
        Call::CreateBindGroupLayout { device, layout, .. } => create(*layout, *device, Vec::new()),
        Call::CreatePipelineLayout {
            device,
            layout,
            descriptor,
        } => create(
            *layout,
            *device,
            descriptor
                .bind_group_layouts
                .iter()
                .flatten()
                .copied()
                .collect(),
        ),
        Call::CreateBindGroup {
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
                std::iter::once(descriptor.layout)
                    .chain(resources)
                    .collect(),
            )
        }
        Call::CreateComputePipeline {
            device,
            pipeline,
            descriptor,
        }
        | Call::CreateComputePipelineAsync {
            device,
            pipeline,
            descriptor,
            ..
        } => create(
            *pipeline,
            *device,
            descriptor
                .layout
                .into_iter()
                .chain([descriptor.module])
                .collect(),
        ),
        Call::CreateRenderPipeline {
            device,
            pipeline,
            descriptor,
        }
        | Call::CreateRenderPipelineAsync {
            device,
            pipeline,
            descriptor,
            ..
        } => create(
            *pipeline,
            *device,
            descriptor
                .layout
                .into_iter()
                .chain([descriptor.vertex.module])
                .chain(descriptor.fragment.as_ref().map(|fragment| fragment.module))
                .collect(),
        ),
        Call::GetBindGroupLayout {
            device,
            pipeline,
            layout,
            ..
        } => create(*layout, *device, vec![*pipeline]),
        Call::Finish {
            device,
            command_buffer,
            ..
        } => TracedOperation {
            event: "Finish",
            created: Some(*command_buffer),
            device: *device,
            dependencies: Vec::new(),
        },
        Call::CreateRenderBundle { device, bundle, .. } => create(*bundle, *device, Vec::new()),
        Call::Submit {
            queue,
            command_buffers,
        } => TracedOperation {
            event: "Submit",
            created: None,
            device: queue_device(*queue)?,
            dependencies: command_buffers.clone(),
        },
        _ => return None,
    })
}

fn trace_id(client: ClientId, id: ObjectId) -> String {
    format!("{}:{}", client.uuid, id.0)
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
    args.extend(
        operation
            .dependencies
            .into_iter()
            .map(|id| trace_id(client, id)),
    );
    log_event(
        sender,
        "WebGPU",
        "formal-web:graphics",
        operation.event,
        args,
    );
}

pub(super) fn log_lose_device(sender: &TraceSender, client: ClientId, device: ObjectId) {
    log_event(
        sender,
        "WebGPU",
        "formal-web:graphics",
        "LoseDevice",
        vec![trace_id(client, device)],
    );
}

pub(super) fn log_resource_state(
    sender: &TraceSender,
    client: ClientId,
    resource: ObjectId,
    state: &str,
) {
    log_event(
        sender,
        "WebGPU",
        "formal-web:graphics",
        "State",
        vec![trace_id(client, resource), state.to_owned()],
    );
}
