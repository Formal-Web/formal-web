use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use ipc_messages::webgpu::{
    CommandEncoderAction, ComputeOp, DebugGroupAction, EncoderOp, GpuErrorData, GpuErrorKind,
    ObjectId, RenderBundleEncoderAction, RenderBundleEncoderDescriptorData, RenderOp,
    RenderPassDescriptorData, RenderPassTimestampWritesData, VertexBufferLayoutData,
};
use wgpu::naga;
use wgpu::{TextureAspect, TextureFormat, TextureUsages};
use wgpu_types::{Color, IndexFormat, LoadOp, QueryType, StoreOp};

use super::pipeline::{color_attachment_bytes_per_sample, texture_format_is_color_renderable};
use super::usage::{Subresource, Usage, UsageScope};
use super::{
    CommandBufferResources, CommandEncoderResource, CommandEncoderState, ContentTimeline,
    DeviceState, OpenPassResource, RenderBundleEncoderResource, RenderBundleResource, Resource,
    ResourceUse, bind_group_usage_scope, device_state, dispatch_one_error, log_usage_scope,
    next_usage_scope_id, render_op_usage_scope, render_pass_usage_scope, run_device_operation,
    trace, trace_event,
};

pub(super) fn collect_command_buffer_resources(
    objects: &HashMap<ObjectId, Resource>,
    operations: &[EncoderOp],
) -> CommandBufferResources {
    fn collect_bind_group(
        objects: &HashMap<ObjectId, Resource>,
        group: Option<ObjectId>,
        resources: &mut CommandBufferResources,
    ) {
        if let Some(group_id) = group
            && let Some(Resource::BindGroup(_, _, used_resources, _)) = objects.get(&group_id)
        {
            for resource in used_resources {
                resources.record(*resource);
            }
        }
    }

    fn collect_render_ops(
        objects: &HashMap<ObjectId, Resource>,
        operations: &[RenderOp],
        resources: &mut CommandBufferResources,
    ) {
        let mut pending: std::collections::VecDeque<RenderOp> =
            operations.iter().cloned().collect();
        while let Some(operation) = pending.pop_front() {
            match operation {
                RenderOp::ExecuteBundle(bundle_id) => {
                    if let Some(Resource::RenderBundle(bundle)) = objects.get(&bundle_id) {
                        for op in bundle.operations.iter().rev() {
                            pending.push_front(op.clone());
                        }
                    }
                }
                RenderOp::SetBindGroup { group, .. } => {
                    collect_bind_group(objects, group, resources);
                }
                RenderOp::SetVertexBuffer {
                    buffer: Some(buffer),
                    ..
                }
                | RenderOp::DrawIndirect { buffer, .. }
                | RenderOp::DrawIndexedIndirect { buffer, .. } => {
                    resources.record_buffer(buffer);
                }
                RenderOp::SetIndexBuffer { buffer, .. } => {
                    resources.record_buffer(buffer);
                }
                _ => {}
            }
        }
    }

    let mut resources = CommandBufferResources::default();
    for operation in operations {
        match operation {
            EncoderOp::ComputePass {
                operations,
                timestamp_query_set,
            } => {
                if let Some(query_set) = timestamp_query_set {
                    resources.record_query_set(*query_set);
                }
                for op in operations {
                    match op {
                        ComputeOp::SetBindGroup { group, .. } => {
                            collect_bind_group(objects, *group, &mut resources);
                        }
                        ComputeOp::DispatchIndirect { buffer, .. } => {
                            resources.record_buffer(*buffer);
                        }
                        _ => {}
                    }
                }
            }
            EncoderOp::RenderPass {
                descriptor,
                operations,
            } => {
                for attachment in descriptor.color_attachments.iter().flatten() {
                    if let Some(Resource::TextureView(view)) = objects.get(&attachment.view) {
                        resources.record_texture(view.texture);
                    }
                    if let Some(resolve_target) = attachment.resolve_target
                        && let Some(Resource::TextureView(view)) = objects.get(&resolve_target)
                    {
                        resources.record_texture(view.texture);
                    }
                }
                if let Some(attachment) = &descriptor.depth_stencil_attachment
                    && let Some(Resource::TextureView(view)) = objects.get(&attachment.view)
                {
                    resources.record_texture(view.texture);
                }
                if let Some(query_set) = descriptor.occlusion_query_set {
                    resources.record_query_set(query_set);
                }
                if let Some(timestamp_writes) = &descriptor.timestamp_writes {
                    resources.record_query_set(timestamp_writes.query_set);
                }
                collect_render_ops(objects, operations, &mut resources);
            }
            EncoderOp::CopyBufferToBuffer {
                source,
                destination,
                ..
            } => {
                resources.record_buffer(*source);
                resources.record_buffer(*destination);
            }
            EncoderOp::CopyBufferToTexture {
                source,
                destination,
                ..
            } => {
                resources.record_buffer(source.buffer);
                resources.record_texture(destination.texture);
            }
            EncoderOp::CopyTextureToBuffer {
                source,
                destination,
                ..
            } => {
                resources.record_texture(source.texture);
                resources.record_buffer(destination.buffer);
            }
            EncoderOp::CopyTextureToTexture {
                source,
                destination,
                ..
            } => {
                resources.record_texture(source.texture);
                resources.record_texture(destination.texture);
            }
            EncoderOp::ClearBuffer { buffer, .. } => {
                resources.record_buffer(*buffer);
            }
            EncoderOp::ResolveQuerySet {
                query_set,
                destination,
                ..
            } => {
                resources.record_query_set(*query_set);
                resources.record_buffer(*destination);
            }
        }
    }
    resources
}

pub(super) fn collect_render_bundle_resources(
    objects: &HashMap<ObjectId, Resource>,
    operations: &[RenderOp],
) -> CommandBufferResources {
    let mut resources = CommandBufferResources::default();
    let mut pending: std::collections::VecDeque<RenderOp> = operations.iter().cloned().collect();
    while let Some(operation) = pending.pop_front() {
        match operation {
            RenderOp::ExecuteBundle(bundle_id) => {
                if let Some(Resource::RenderBundle(bundle)) = objects.get(&bundle_id) {
                    for op in bundle.operations.iter().rev() {
                        pending.push_front(op.clone());
                    }
                }
            }
            RenderOp::SetBindGroup { group, .. } => {
                if let Some(group_id) = group
                    && let Some(Resource::BindGroup(_, _, used_resources, _)) =
                        objects.get(&group_id)
                {
                    for resource in used_resources {
                        resources.record(*resource);
                    }
                }
            }
            RenderOp::SetVertexBuffer {
                buffer: Some(buffer),
                ..
            }
            | RenderOp::DrawIndirect { buffer, .. }
            | RenderOp::DrawIndexedIndirect { buffer, .. } => {
                resources.record_buffer(buffer);
            }
            RenderOp::SetIndexBuffer { buffer, .. } => {
                resources.record_buffer(buffer);
            }
            _ => {}
        }
    }
    resources
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcommandencoder>
/// Device timeline steps:
pub(super) fn handle_create_command_encoder(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    encoder_id: ObjectId,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    };
    // Step 1: If any of the following conditions are unsatisfied generate a validation error, invalidate e and return.
    if state.borrow().lost {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("device is lost"),
            },
        );
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    }
    client.objects.insert(
        encoder_id,
        Resource::CommandEncoder(CommandEncoderResource {
            device: device_id,
            state: CommandEncoderState::Open,
            valid: true,
            debug_group_depth: 0,
            operations: Vec::new(),
            pass: None,
        }),
    );
}

enum EncoderStateCheck {
    Open,
    Invalidated,
    Ended,
}

fn check_encoder_state(encoder: &mut CommandEncoderResource) -> EncoderStateCheck {
    // Step 1: If encoder.[[state]] is:
    match encoder.state {
        // "open": Return true.
        CommandEncoderState::Open => EncoderStateCheck::Open,
        // "locked": Invalidate encoder and return false.
        CommandEncoderState::Locked => {
            encoder.valid = false;
            EncoderStateCheck::Invalidated
        }
        // "ended": Generate a validation error, and return false.
        CommandEncoderState::Ended => EncoderStateCheck::Ended,
    }
}

fn timestamp_writes_valid(
    client: &ContentTimeline,
    device_id: ObjectId,
    timestamp_writes: &RenderPassTimestampWritesData,
) -> bool {
    let Some(Resource::QuerySet(query_set)) = client.objects.get(&timestamp_writes.query_set)
    else {
        return false;
    };
    if query_set.device != device_id || !matches!(query_set.ty, QueryType::Timestamp) {
        return false;
    }
    if timestamp_writes.beginning_of_pass_write_index.is_none()
        && timestamp_writes.end_of_pass_write_index.is_none()
    {
        return false;
    }
    if timestamp_writes.beginning_of_pass_write_index == timestamp_writes.end_of_pass_write_index {
        return false;
    }
    let count = query_set.count;
    timestamp_writes
        .beginning_of_pass_write_index
        .is_none_or(|index| index < count)
        && timestamp_writes
            .end_of_pass_write_index
            .is_none_or(|index| index < count)
}

pub(super) fn handle_command_encoder_action(
    client: &mut ContentTimeline,
    encoder_id: ObjectId,
    action: CommandEncoderAction,
) {
    let Some(device_id) = (match client.objects.get(&encoder_id) {
        Some(Resource::CommandEncoder(encoder)) => Some(encoder.device),
        _ => None,
    }) else {
        return;
    };
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    let timestamp_writes_invalid = match &action {
        CommandEncoderAction::BeginComputePass {
            timestamp_writes: Some(timestamp_writes),
            ..
        } => !timestamp_writes_valid(client, device_id, timestamp_writes),
        CommandEncoderAction::BeginRenderPass { descriptor, .. } => descriptor
            .timestamp_writes
            .as_ref()
            .is_some_and(|timestamp_writes| {
                !timestamp_writes_valid(client, device_id, timestamp_writes)
            }),
        _ => false,
    };
    let max_bind_groups = state.borrow().webgpu_limits.max_bind_groups;
    let initial_render_pass_usage = match &action {
        CommandEncoderAction::BeginRenderPass { descriptor, .. } => {
            render_pass_usage_scope(client, descriptor)
        }
        _ => UsageScope::default(),
    };
    let render_op_usage = match &action {
        CommandEncoderAction::RenderOp { op, .. } => render_op_usage_scope(client, op),
        _ => UsageScope::default(),
    };
    let compute_group_usage = match &action {
        CommandEncoderAction::ComputeOp {
            op: ComputeOp::SetBindGroup { index, group, .. },
            ..
        } => Some((*index, bind_group_usage_scope(client, *group))),
        _ => None,
    };
    let mut usage_scope_trace: Option<(UsageScope, bool)> = None;
    let mut error_message = None;
    {
        let Some(Resource::CommandEncoder(encoder)) = client.objects.get_mut(&encoder_id) else {
            return;
        };
        match action {
            CommandEncoderAction::BeginComputePass {
                pass,
                timestamp_writes,
            } => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => {
                    // Step 2: Set this.[[state]] to "locked".
                    encoder.state = CommandEncoderState::Locked;
                    // Step 3: If any of the following requirements are unmet, invalidate pass and return.
                    let valid = !timestamp_writes_invalid;
                    // Step 4: If descriptor.timestampWrites is provided: ...
                    encoder.pass = Some(OpenPassResource::Compute {
                        id: pass,
                        operations: Vec::new(),
                        timestamp_writes,
                        valid,
                        debug_group_depth: 0,
                        bind_groups: Vec::new(),
                    });
                }
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::BeginRenderPass { pass, descriptor } => {
                match check_encoder_state(encoder) {
                    EncoderStateCheck::Open => {
                        // Step 2: Set this.[[state]] to "locked".
                        encoder.state = CommandEncoderState::Locked;
                        let valid = !timestamp_writes_invalid;
                        encoder.pass = Some(OpenPassResource::Render {
                            id: pass,
                            descriptor: *descriptor,
                            operations: Vec::new(),
                            valid,
                            debug_group_depth: 0,
                            usage_scope: initial_render_pass_usage,
                        });
                    }
                    EncoderStateCheck::Invalidated => {}
                    EncoderStateCheck::Ended => {
                        error_message = Some(String::from("command encoder state is ended"));
                    }
                }
            }
            CommandEncoderAction::EndComputePass { pass } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Compute { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    let Some(OpenPassResource::Compute {
                        operations,
                        timestamp_writes,
                        valid,
                        debug_group_depth,
                        ..
                    }) = encoder.pass.take()
                    else {
                        unreachable!("compute pass checked above");
                    };
                    // Step 3: Set this.[[state]] to "ended".
                    // Step 4: Set parentEncoder.[[state]] to "open".
                    encoder.state = CommandEncoderState::Open;
                    // Step 6: If any of the following requirements are unmet, invalidate parentEncoder and return.
                    if !valid || debug_group_depth != 0 {
                        encoder.valid = false;
                    }
                    // Step 7: Extend parentEncoder.[[commands]] with this.[[commands]].
                    encoder.operations.push(EncoderOp::ComputePass {
                        operations,
                        timestamp_query_set: timestamp_writes.map(|writes| writes.query_set),
                    });
                } else {
                    error_message = Some(String::from("compute pass encoder has already ended"));
                }
            }
            CommandEncoderAction::EndRenderPass { pass } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Render { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    let Some(OpenPassResource::Render {
                        descriptor,
                        operations,
                        valid,
                        debug_group_depth,
                        usage_scope,
                        ..
                    }) = encoder.pass.take()
                    else {
                        unreachable!("render pass checked above");
                    };
                    let usage_passes = usage_scope.passes_validation();
                    usage_scope_trace = Some((usage_scope, usage_passes));
                    // Step 3: Set this.[[state]] to "ended".
                    // Step 4: Set parentEncoder.[[state]] to "open".
                    encoder.state = CommandEncoderState::Open;
                    // Step 6: If any of the following requirements are unmet, invalidate parentEncoder and return.
                    if !valid || debug_group_depth != 0 || !usage_passes {
                        encoder.valid = false;
                    }
                    // Step 7: Extend parentEncoder.[[commands]] with this.[[commands]].
                    encoder.operations.push(EncoderOp::RenderPass {
                        descriptor,
                        operations,
                    });
                } else {
                    error_message = Some(String::from("render pass encoder has already ended"));
                }
            }
            CommandEncoderAction::ComputeOp { pass, op } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Compute { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    if let Some(OpenPassResource::Compute {
                        operations,
                        valid,
                        bind_groups,
                        ..
                    }) = encoder.pass.as_mut()
                    {
                        if matches!(&op, ComputeOp::SetBindGroup { index, .. } if *index >= max_bind_groups)
                        {
                            *valid = false;
                        } else {
                            match &op {
                                ComputeOp::SetBindGroup { index, .. } => {
                                    let slot = *index as usize;
                                    if slot >= bind_groups.len() {
                                        bind_groups.resize(slot + 1, UsageScope::default());
                                    }
                                    bind_groups[slot] = compute_group_usage
                                        .as_ref()
                                        .map(|(_, scope)| scope.clone())
                                        .unwrap_or_default();
                                    operations.push(op);
                                }
                                ComputeOp::Dispatch { .. } | ComputeOp::DispatchIndirect { .. } => {
                                    let mut scope = UsageScope::default();
                                    for group_scope in bind_groups.iter() {
                                        scope.merge(group_scope);
                                    }
                                    if let ComputeOp::DispatchIndirect { buffer, .. } = &op {
                                        scope.add(Subresource::Buffer(*buffer), Usage::Input);
                                    }
                                    let usage_passes = scope.passes_validation();
                                    if usage_passes {
                                        operations.push(op);
                                    } else {
                                        *valid = false;
                                    }
                                    usage_scope_trace = Some((scope, usage_passes));
                                }
                                _ => operations.push(op),
                            }
                        }
                    }
                } else {
                    error_message = Some(String::from("compute pass encoder has ended"));
                }
            }
            CommandEncoderAction::RenderOp { pass, op } => {
                let matches_pass = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Render { id, .. }) if *id == pass
                );
                if matches_pass && encoder.state == CommandEncoderState::Locked {
                    if let Some(OpenPassResource::Render {
                        operations,
                        valid,
                        usage_scope,
                        ..
                    }) = encoder.pass.as_mut()
                    {
                        if matches!(&op, RenderOp::SetBindGroup { index, .. } if *index >= max_bind_groups)
                        {
                            *valid = false;
                        } else {
                            usage_scope.merge(&render_op_usage);
                            operations.push(op);
                        }
                    }
                } else {
                    error_message = Some(String::from("render pass encoder has ended"));
                }
            }
            CommandEncoderAction::RecordOp(op) => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => encoder.operations.push(op),
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::PushDebugGroup => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => encoder.debug_group_depth += 1,
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::PopDebugGroup => match check_encoder_state(encoder) {
                EncoderStateCheck::Open => {
                    if encoder.debug_group_depth == 0 {
                        encoder.valid = false;
                    } else {
                        encoder.debug_group_depth -= 1;
                    }
                }
                EncoderStateCheck::Invalidated => {}
                EncoderStateCheck::Ended => {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            },
            CommandEncoderAction::InsertDebugMarker => {
                if let EncoderStateCheck::Ended = check_encoder_state(encoder) {
                    error_message = Some(String::from("command encoder state is ended"));
                }
            }
            CommandEncoderAction::PassDebugGroup { pass, action } => {
                let active = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Compute { id, .. }) if *id == pass
                ) && encoder.state == CommandEncoderState::Locked;
                let active_render = matches!(
                    &encoder.pass,
                    Some(OpenPassResource::Render { id, .. }) if *id == pass
                ) && encoder.state == CommandEncoderState::Locked;
                if active || active_render {
                    let (debug_group_depth, valid) = match encoder.pass.as_mut() {
                        Some(OpenPassResource::Compute {
                            debug_group_depth,
                            valid,
                            ..
                        })
                        | Some(OpenPassResource::Render {
                            debug_group_depth,
                            valid,
                            ..
                        }) => (debug_group_depth, valid),
                        None => unreachable!("pass checked above"),
                    };
                    match action {
                        // Step 2: Push groupLabel onto this.[[debug_group_stack]].
                        DebugGroupAction::Push => *debug_group_depth += 1,
                        // Step 2: If any of the following requirements are unmet, invalidate this and return.
                        // Step 3: Pop an entry off of this.[[debug_group_stack]].
                        DebugGroupAction::Pop => {
                            if *debug_group_depth == 0 {
                                *valid = false;
                            } else {
                                *debug_group_depth -= 1;
                            }
                        }
                        DebugGroupAction::Insert => {}
                    }
                } else {
                    error_message = Some(String::from("pass encoder has ended"));
                }
            }
        }
    }
    if let Some((scope, passed)) = usage_scope_trace {
        let scope_id = next_usage_scope_id(client);
        log_usage_scope(client, &scope_id, &scope, passed);
    }
    if let Some(message) = error_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderbundleencoder>
/// Device timeline steps:
pub(super) fn handle_create_render_bundle_encoder(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    encoder_id: ObjectId,
    descriptor: RenderBundleEncoderDescriptorData,
) {
    let Some(state) = device_state(client, device_id) else {
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    };
    // Step 1: If any of the following conditions are unsatisfied generate a validation error, invalidate e and return.
    let (lost, limits) = {
        let state = state.borrow();
        (state.lost, state.webgpu_limits.clone())
    };
    let mut validation_message = if lost {
        Some(String::from("device is lost"))
    } else if descriptor.color_formats.len() as u32 > limits.max_color_attachments {
        Some(String::from(
            "render bundle encoder colorFormats exceed maxColorAttachments",
        ))
    } else if descriptor
        .color_formats
        .iter()
        .flatten()
        .any(|format| !texture_format_is_color_renderable(*format))
    {
        Some(String::from(
            "render bundle encoder colorFormat is not color renderable",
        ))
    } else if color_attachment_bytes_per_sample(&descriptor.color_formats)
        > limits.max_color_attachment_bytes_per_sample
    {
        Some(String::from(
            "render bundle encoder exceeds maxColorAttachmentBytesPerSample",
        ))
    } else if descriptor
        .depth_stencil_format
        .is_some_and(|format| !format.is_depth_stencil_format())
    {
        Some(String::from(
            "render bundle encoder depthStencilFormat is not a depth or stencil format",
        ))
    } else if descriptor.color_formats.iter().all(Option::is_none)
        && descriptor.depth_stencil_format.is_none()
    {
        Some(String::from("render bundle encoder has no attachments"))
    } else {
        None
    };
    if let Some(message) = validation_message.take() {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
        client.objects.insert(encoder_id, Resource::Invalid);
        return;
    }
    // Step 2: Set e.[[layout]] to a copy of descriptor’s included GPURenderPassLayout interface.
    // Step 3: Set e.[[depthReadOnly]] to descriptor.depthReadOnly.
    // Step 4: Set e.[[stencilReadOnly]] to descriptor.stencilReadOnly.
    // Step 5: Set e.[[state]] to "open".
    // Step 6: Set e.[[drawCount]] to 0.
    client.objects.insert(
        encoder_id,
        Resource::RenderBundleEncoder(RenderBundleEncoderResource {
            device: device_id,
            operations: Vec::new(),
            finished: false,
            valid: true,
            debug_group_depth: 0,
            color_formats: descriptor.color_formats,
            depth_stencil_format: descriptor.depth_stencil_format,
            sample_count: descriptor.sample_count,
            depth_read_only: descriptor.depth_read_only,
            stencil_read_only: descriptor.stencil_read_only,
            usage_scope: UsageScope::default(),
        }),
    );
}

pub(super) fn handle_render_bundle_encoder_action(
    client: &mut ContentTimeline,
    encoder_id: ObjectId,
    action: RenderBundleEncoderAction,
) {
    let Some(device_id) = (match client.objects.get(&encoder_id) {
        Some(Resource::RenderBundleEncoder(encoder)) => Some(encoder.device),
        _ => None,
    }) else {
        return;
    };
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    let limits = state.borrow().webgpu_limits.clone();
    let op_usage_scope = match &action {
        RenderBundleEncoderAction::Record(op) => render_op_usage_scope(client, op),
        RenderBundleEncoderAction::DebugGroup(_) => UsageScope::default(),
    };
    let mut error_message = None;
    {
        let Some(Resource::RenderBundleEncoder(encoder)) = client.objects.get_mut(&encoder_id)
        else {
            return;
        };
        // Step 1: Validate the encoder state of this. If it returns false, return.
        if encoder.finished {
            error_message = Some(String::from("render bundle encoder has finished"));
        } else {
            match action {
                RenderBundleEncoderAction::Record(op) => match &op {
                    RenderOp::SetBindGroup { index, .. } if *index >= limits.max_bind_groups => {
                        // Step 3: If any of the following requirements are unmet, invalidate this and return.
                        encoder.valid = false;
                    }
                    RenderOp::SetVertexBuffer { slot, .. }
                        if *slot >= limits.max_vertex_buffers =>
                    {
                        // Step 4: If any of the following requirements are unmet, invalidate this and return.
                        encoder.valid = false;
                    }
                    RenderOp::SetImmediates { offset, data } => {
                        let end = u64::from(*offset).saturating_add(data.len() as u64);
                        if !offset.is_multiple_of(4)
                            || !data.len().is_multiple_of(4)
                            || end > u64::from(limits.max_immediate_size)
                        {
                            encoder.valid = false;
                        } else {
                            encoder.operations.push(op.clone());
                        }
                    }
                    _ => {
                        encoder.usage_scope.merge(&op_usage_scope);
                        encoder.operations.push(op);
                    }
                },
                RenderBundleEncoderAction::DebugGroup(action) => match action {
                    DebugGroupAction::Push => {
                        // Step 2: Push groupLabel onto this.[[debug_group_stack]].
                        if encoder.valid {
                            encoder.debug_group_depth += 1;
                        }
                    }
                    DebugGroupAction::Pop => {
                        // Step 2: If any of the following requirements are unmet, invalidate this and return.
                        // Step 3: Pop an entry off of this.[[debug_group_stack]].
                        if encoder.valid {
                            if encoder.debug_group_depth == 0 {
                                encoder.valid = false;
                            } else {
                                encoder.debug_group_depth -= 1;
                            }
                        }
                    }
                    DebugGroupAction::Insert => {}
                },
            }
        }
    }
    if let Some(message) = error_message {
        dispatch_one_error(
            client,
            device_id,
            &state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message,
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpurenderbundleencoder-finish>
/// Device timeline steps:
pub(super) fn handle_finish_render_bundle(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    encoder_id: ObjectId,
    bundle_id: ObjectId,
) {
    let dependencies: Vec<ObjectId> = match client.objects.get(&encoder_id) {
        Some(Resource::RenderBundleEncoder(encoder)) => {
            collect_render_bundle_resources(&client.objects, &encoder.operations)
                .uses
                .iter()
                .map(|resource| resource.object_id())
                .collect()
        }
        _ => Vec::new(),
    };
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(bundle_id, Resource::Invalid);
            return;
        };
        let mut validation_error = None;
        let mut bundle_resource = None;
        let mut usage_scope_trace = None;
        match client.objects.get_mut(&encoder_id) {
            Some(Resource::RenderBundleEncoder(encoder)) if encoder.device == device_id => {
                // Step 1: Let validationSucceeded be true if all of the following requirements are met, and false otherwise.
                let was_finished = encoder.finished;
                let usage_passes = encoder.usage_scope.passes_validation();
                usage_scope_trace = Some((encoder.usage_scope.clone(), usage_passes));
                let validation_succeeded = !was_finished
                    && encoder.valid
                    && encoder.debug_group_depth == 0
                    && usage_passes;
                // Step 2: Set this.[[state]] to "ended".
                encoder.finished = true;
                if validation_succeeded {
                    // Step 4: Set renderBundle.[[command_list]] to this.[[commands]].
                    // Step 5: Set renderBundle.[[used_bind_groups]] to this.[[used_bind_groups]].
                    // Step 6: Set renderBundle.[[usage scope]] to this.[[usage scope]].
                    // Step 7: Set renderBundle.[[drawCount]] to this.[[drawCount]].
                    bundle_resource = Some(RenderBundleResource {
                        device: device_id,
                        operations: std::mem::take(&mut encoder.operations),
                        color_formats: encoder.color_formats.clone(),
                        depth_stencil_format: encoder.depth_stencil_format,
                        sample_count: encoder.sample_count,
                        depth_read_only: encoder.depth_read_only,
                        stencil_read_only: encoder.stencil_read_only,
                        usage_scope: encoder.usage_scope.clone(),
                    });
                } else {
                    // Step 3: If validationSucceeded is false, then:
                    // Step 3.1: Generate a validation error.
                    // Step 3.2: Return an invalidated GPURenderBundle.
                    validation_error = Some(String::from("render bundle encoder is invalid"));
                }
            }
            _ => {
                validation_error = Some(String::from("render bundle encoder is invalid"));
            }
        }
        if let Some((scope, passed)) = usage_scope_trace {
            let scope_id = next_usage_scope_id(client);
            log_usage_scope(client, &scope_id, &scope, passed);
        }
        if let Some(bundle) = bundle_resource {
            client
                .objects
                .insert(bundle_id, Resource::RenderBundle(bundle));
        } else {
            if let Some(message) = validation_error {
                dispatch_one_error(
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message,
                    },
                );
            }
            client.objects.insert(bundle_id, Resource::Invalid);
        }
    });
    let mut args = vec![
        trace::trace_id(client.client, bundle_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("renderBundle"),
    ];
    args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", args);
}

#[derive(Clone)]
struct ImmediateReplayState {
    data: Vec<u8>,
    slots: u64,
}

impl ImmediateReplayState {
    fn new(max_size: u32) -> Self {
        Self {
            data: vec![0u8; max_size as usize],
            slots: 0,
        }
    }

    fn reset_slots(&mut self) {
        self.slots = 0;
        self.data.fill(0);
    }

    fn validate_and_record(
        &mut self,
        offset: u32,
        data: &[u8],
        max_size: u32,
    ) -> Result<(), String> {
        if !offset.is_multiple_of(4) || !data.len().is_multiple_of(4) {
            return Err(String::from("setImmediates range is not 4-byte aligned"));
        }
        let end = u64::from(offset).saturating_add(data.len() as u64);
        if end > u64::from(max_size) {
            return Err(String::from("setImmediates range exceeds maxImmediateSize"));
        }
        let start = offset as usize;
        let end = start + data.len();
        if end > self.data.len() {
            return Err(String::from("setImmediates range exceeds maxImmediateSize"));
        }
        self.data[start..end].copy_from_slice(data);
        let first_slot = offset / 4;
        let slot_count = data.len() / 4;
        for index in 0..slot_count {
            let slot = first_slot + index as u32;
            if slot >= 64 {
                return Err(String::from("setImmediates range exceeds maxImmediateSize"));
            }
            self.slots |= 1u64 << slot;
        }
        Ok(())
    }

    fn contains(&self, required: naga::valid::ImmediateSlots) -> bool {
        naga::valid::ImmediateSlots::from_raw(self.slots).contains(required)
    }

    fn apply_to(&self, layout_immediate_size: u32, mut apply: impl FnMut(u32, &[u8])) {
        let slot_limit = (layout_immediate_size / 4).min(64);
        let mut slot = 0u32;
        while slot < slot_limit {
            if self.slots & (1u64 << slot) == 0 {
                slot += 1;
                continue;
            }
            let start_slot = slot;
            while slot < slot_limit && self.slots & (1u64 << slot) != 0 {
                slot += 1;
            }
            let start = (start_slot * 4) as usize;
            let end = (slot * 4) as usize;
            if start < self.data.len() {
                let end = end.min(self.data.len());
                if end > start {
                    apply(start_slot * 4, &self.data[start..end]);
                }
            }
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
/// Device timeline steps:
pub(super) fn handle_finish(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    command_buffer_id: ObjectId,
    encoder_id: ObjectId,
) {
    let dependencies: Vec<ObjectId> = match client.objects.get(&encoder_id) {
        Some(Resource::CommandEncoder(encoder)) => {
            collect_command_buffer_resources(&client.objects, &encoder.operations)
                .uses
                .iter()
                .map(|resource| resource.object_id())
                .collect()
        }
        _ => Vec::new(),
    };
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(command_buffer_id, Resource::Invalid);
            return;
        };
        let device = state.borrow().device.clone();
        if state.borrow().lost {
            client.objects.insert(command_buffer_id, Resource::Invalid);
            return;
        }
        let (validation_succeeded, operations, validation_error) =
            match client.objects.get_mut(&encoder_id) {
                Some(Resource::CommandEncoder(encoder)) if encoder.device == device_id => {
                    // Step 1: Let validationSucceeded be true if all of the following requirements are met, and false otherwise.
                    let validation_succeeded = encoder.valid
                        && encoder.state == CommandEncoderState::Open
                        && encoder.debug_group_depth == 0;
                    // Step 2: Set this.[[state]] to "ended".
                    encoder.state = CommandEncoderState::Ended;
                    encoder.pass = None;
                    let operations = if validation_succeeded {
                        std::mem::take(&mut encoder.operations)
                    } else {
                        Vec::new()
                    };
                    (
                        validation_succeeded,
                        operations,
                        (!validation_succeeded).then(|| String::from("command encoder is invalid")),
                    )
                }
                _ => (
                    false,
                    Vec::new(),
                    Some(String::from("command encoder is invalid")),
                ),
            };
        if !validation_succeeded {
            if let Some(message) = validation_error {
                dispatch_one_error(
                    client,
                    device_id,
                    &state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message,
                    },
                );
            }
            client.objects.insert(command_buffer_id, Resource::Invalid);
            return;
        }
        // Step 3: If validationSucceeded is false, then: Generate a validation error. Return an invalidated GPUCommandBuffer.
        // Step 4: Set commandBuffer.[[command_list]] to this.[[commands]].
        // Note: the recorded operations are encoded into a wgpu command buffer;
        // any error generated here leaves the command buffer invalid
        // (graphics/README.md).
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut resources = CommandBufferResources::default();
        for operation in operations {
            match operation {
                EncoderOp::ComputePass {
                    operations: ops,
                    timestamp_query_set,
                } => {
                    if let Some(query_set) = timestamp_query_set {
                        match client.objects.get(&query_set) {
                            Some(Resource::QuerySet(_)) => resources.record_query_set(query_set),
                            _ => dispatch_one_error(
                                client,
                                device_id,
                                &state,
                                GpuErrorData {
                                    kind: GpuErrorKind::Validation,
                                    message: String::from(
                                        "compute pass timestamp query set is invalid",
                                    ),
                                },
                            ),
                        }
                    }
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    let mut immediate_state =
                        ImmediateReplayState::new(state.borrow().webgpu_limits.max_immediate_size);
                    let mut current_pipeline: Option<(naga::valid::ImmediateSlots, u32)> = None;
                    let mut wgpu_immediate_dirty = false;
                    for op in ops {
                        match op {
                            ComputeOp::SetPipeline(pipeline_id) => {
                                match client.objects.get(&pipeline_id) {
                                    Some(Resource::ComputePipeline(pipeline)) => {
                                        pass.set_pipeline(&pipeline.pipeline);
                                        current_pipeline = Some((
                                            pipeline.immediate_slots_used,
                                            pipeline.immediate_size,
                                        ));
                                        wgpu_immediate_dirty = true;
                                    }
                                    _ => {
                                        current_pipeline = None;
                                        dispatch_one_error(
                                            client,
                                            device_id,
                                            &state,
                                            GpuErrorData {
                                                kind: GpuErrorKind::Validation,
                                                message: String::from(
                                                    "compute pipeline is invalid",
                                                ),
                                            },
                                        );
                                    }
                                }
                            }
                            ComputeOp::SetImmediates { offset, data } => {
                                let max_size = state.borrow().webgpu_limits.max_immediate_size;
                                if let Err(message) =
                                    immediate_state.validate_and_record(offset, &data, max_size)
                                {
                                    dispatch_one_error(
                                        client,
                                        device_id,
                                        &state,
                                        GpuErrorData {
                                            kind: GpuErrorKind::Validation,
                                            message,
                                        },
                                    );
                                }
                                wgpu_immediate_dirty = true;
                            }
                            ComputeOp::SetBindGroup {
                                index,
                                group,
                                offsets,
                            } => {
                                let bind_group = group.and_then(|group_id| {
                                    match client.objects.get(&group_id) {
                                        Some(Resource::BindGroup(group, _, used_resources, _)) => {
                                            for resource in used_resources {
                                                resources.record(*resource);
                                            }
                                            Some(group.clone())
                                        }
                                        _ => {
                                            dispatch_one_error(
                                                client,
                                                device_id,
                                                &state,
                                                GpuErrorData {
                                                    kind: GpuErrorKind::Validation,
                                                    message: String::from(
                                                        "compute bind group is invalid",
                                                    ),
                                                },
                                            );
                                            None
                                        }
                                    }
                                });
                                pass.set_bind_group(index, bind_group.as_ref(), &offsets);
                            }
                            ComputeOp::Dispatch { x, y, z } => {
                                if let Some((required, immediate_size)) = current_pipeline {
                                    if !immediate_state.contains(required) {
                                        dispatch_one_error(
                                            client,
                                            device_id,
                                            &state,
                                            GpuErrorData {
                                                kind: GpuErrorKind::Validation,
                                                message: String::from(
                                                    "required immediate data has not been set",
                                                ),
                                            },
                                        );
                                        continue;
                                    }
                                    if wgpu_immediate_dirty {
                                        immediate_state.apply_to(immediate_size, |offset, data| {
                                            pass.set_immediates(offset, data);
                                        });
                                        wgpu_immediate_dirty = false;
                                    }
                                }
                                pass.dispatch_workgroups(x, y, z);
                            }
                            ComputeOp::DispatchIndirect { buffer, offset } => {
                                if let Some((required, immediate_size)) = current_pipeline {
                                    if !immediate_state.contains(required) {
                                        dispatch_one_error(
                                            client,
                                            device_id,
                                            &state,
                                            GpuErrorData {
                                                kind: GpuErrorKind::Validation,
                                                message: String::from(
                                                    "required immediate data has not been set",
                                                ),
                                            },
                                        );
                                        continue;
                                    }
                                    if wgpu_immediate_dirty {
                                        immediate_state.apply_to(immediate_size, |offset, data| {
                                            pass.set_immediates(offset, data);
                                        });
                                        wgpu_immediate_dirty = false;
                                    }
                                }
                                let Some(Resource::Buffer(buffer_resource)) =
                                    client.objects.get(&buffer)
                                else {
                                    dispatch_one_error(
                                        client,
                                        device_id,
                                        &state,
                                        GpuErrorData {
                                            kind: GpuErrorKind::Validation,
                                            message: String::from(
                                                "indirect dispatch buffer is invalid",
                                            ),
                                        },
                                    );
                                    continue;
                                };
                                if !offset.is_multiple_of(4)
                                    || offset
                                        .checked_add(12)
                                        .is_none_or(|end| end > buffer_resource.size)
                                {
                                    dispatch_one_error(
                                        client,
                                        device_id,
                                        &state,
                                        GpuErrorData {
                                            kind: GpuErrorKind::Validation,
                                            message: String::from(
                                                "indirect dispatch buffer range is invalid",
                                            ),
                                        },
                                    );
                                    continue;
                                }
                                resources.record_buffer(buffer);
                                pass.dispatch_workgroups_indirect(&buffer_resource.buffer, offset);
                            }
                        }
                    }
                    drop(pass);
                }
                EncoderOp::RenderPass {
                    descriptor,
                    operations,
                } => {
                    handle_render_pass(
                        client,
                        device_id,
                        &state,
                        &mut encoder,
                        descriptor,
                        operations,
                        &mut resources,
                    );
                }
                EncoderOp::CopyBufferToBuffer {
                    source,
                    source_offset,
                    destination,
                    destination_offset,
                    size,
                } => {
                    let source_resource = match client.objects.get(&source) {
                        Some(Resource::Buffer(buffer_resource))
                            if buffer_resource.device == device_id =>
                        {
                            Some((
                                buffer_resource.buffer.clone(),
                                buffer_resource.size,
                                buffer_resource.usage,
                            ))
                        }
                        _ => None,
                    };
                    let destination_resource = match client.objects.get(&destination) {
                        Some(Resource::Buffer(buffer_resource))
                            if buffer_resource.device == device_id =>
                        {
                            Some((
                                buffer_resource.buffer.clone(),
                                buffer_resource.size,
                                buffer_resource.usage,
                            ))
                        }
                        _ => None,
                    };
                    let (
                        Some((source_buffer, source_size, source_usage)),
                        Some((destination_buffer, destination_size, destination_usage)),
                    ) = (source_resource, destination_resource)
                    else {
                        dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("copy buffer is invalid"),
                            },
                        );
                        continue;
                    };
                    let size = size.unwrap_or_else(|| source_size.saturating_sub(source_offset));
                    let valid = source_usage.contains(wgpu::BufferUsages::COPY_SRC)
                        && destination_usage.contains(wgpu::BufferUsages::COPY_DST)
                        && source_offset.is_multiple_of(4)
                        && destination_offset.is_multiple_of(4)
                        && size.is_multiple_of(4)
                        && source_offset
                            .checked_add(size)
                            .is_some_and(|end| end <= source_size)
                        && destination_offset
                            .checked_add(size)
                            .is_some_and(|end| end <= destination_size)
                        && source != destination;
                    if !valid {
                        dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("copyBufferToBuffer range is invalid"),
                            },
                        );
                        continue;
                    }
                    resources.record_buffer(source);
                    resources.record_buffer(destination);
                    encoder.copy_buffer_to_buffer(
                        &source_buffer,
                        source_offset,
                        &destination_buffer,
                        destination_offset,
                        Some(size),
                    );
                }
                EncoderOp::CopyBufferToTexture {
                    source,
                    destination,
                    copy_size,
                } => {
                    let src_buffer = match client.objects.get(&source.buffer) {
                        Some(Resource::Buffer(buffer_resource)) => {
                            Some(buffer_resource.buffer.clone())
                        }
                        _ => None,
                    };
                    let dst_texture = match client.objects.get(&destination.texture) {
                        Some(Resource::Texture(texture_resource)) => {
                            Some(texture_resource.texture.clone())
                        }
                        _ => None,
                    };
                    match (src_buffer, dst_texture) {
                        (Some(src_buffer), Some(dst_texture)) => {
                            resources.record_buffer(source.buffer);
                            resources.record_texture(destination.texture);
                            encoder.copy_buffer_to_texture(
                                wgpu::TexelCopyBufferInfo {
                                    buffer: &src_buffer,
                                    layout: source.layout,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: &dst_texture,
                                    mip_level: destination.mip_level,
                                    origin: destination.origin,
                                    aspect: destination.aspect,
                                },
                                copy_size,
                            );
                        }
                        _ => dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("copyBufferToTexture resource is invalid"),
                            },
                        ),
                    }
                }
                EncoderOp::CopyTextureToBuffer {
                    source,
                    destination,
                    copy_size,
                } => {
                    let src_texture = match client.objects.get(&source.texture) {
                        Some(Resource::Texture(texture_resource)) => {
                            Some(texture_resource.texture.clone())
                        }
                        _ => None,
                    };
                    let dst_buffer = match client.objects.get(&destination.buffer) {
                        Some(Resource::Buffer(buffer_resource)) => {
                            Some(buffer_resource.buffer.clone())
                        }
                        _ => None,
                    };
                    match (src_texture, dst_buffer) {
                        (Some(src_texture), Some(dst_buffer)) => {
                            resources.record_texture(source.texture);
                            resources.record_buffer(destination.buffer);
                            encoder.copy_texture_to_buffer(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &src_texture,
                                    mip_level: source.mip_level,
                                    origin: source.origin,
                                    aspect: source.aspect,
                                },
                                wgpu::TexelCopyBufferInfo {
                                    buffer: &dst_buffer,
                                    layout: destination.layout,
                                },
                                copy_size,
                            );
                        }
                        _ => dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("copyTextureToBuffer resource is invalid"),
                            },
                        ),
                    }
                }
                EncoderOp::CopyTextureToTexture {
                    source,
                    destination,
                    copy_size,
                } => {
                    let src_texture = match client.objects.get(&source.texture) {
                        Some(Resource::Texture(texture_resource)) => {
                            Some(texture_resource.texture.clone())
                        }
                        _ => None,
                    };
                    let dst_texture = match client.objects.get(&destination.texture) {
                        Some(Resource::Texture(texture_resource)) => {
                            Some(texture_resource.texture.clone())
                        }
                        _ => None,
                    };
                    match (src_texture, dst_texture) {
                        (Some(src_texture), Some(dst_texture)) => {
                            resources.record_texture(source.texture);
                            resources.record_texture(destination.texture);
                            encoder.copy_texture_to_texture(
                                wgpu::TexelCopyTextureInfo {
                                    texture: &src_texture,
                                    mip_level: source.mip_level,
                                    origin: source.origin,
                                    aspect: source.aspect,
                                },
                                wgpu::TexelCopyTextureInfo {
                                    texture: &dst_texture,
                                    mip_level: destination.mip_level,
                                    origin: destination.origin,
                                    aspect: destination.aspect,
                                },
                                copy_size,
                            );
                        }
                        _ => dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("copyTextureToTexture resource is invalid"),
                            },
                        ),
                    }
                }
                EncoderOp::ClearBuffer {
                    buffer,
                    offset,
                    size,
                } => {
                    let buffer_resource = match client.objects.get(&buffer) {
                        Some(Resource::Buffer(buffer_resource)) => {
                            Some((buffer_resource.buffer.clone(), buffer_resource.size))
                        }
                        _ => None,
                    };
                    let Some((buffer_handle, buffer_size)) = buffer_resource else {
                        dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("clearBuffer buffer is invalid"),
                            },
                        );
                        continue;
                    };
                    let size = size.unwrap_or_else(|| buffer_size.saturating_sub(offset));
                    let valid = offset.is_multiple_of(4)
                        && size.is_multiple_of(4)
                        && offset
                            .checked_add(size)
                            .is_some_and(|end| end <= buffer_size);
                    if !valid {
                        dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("clearBuffer range is invalid"),
                            },
                        );
                        continue;
                    }
                    resources.record_buffer(buffer);
                    encoder.clear_buffer(&buffer_handle, offset, Some(size));
                }
                EncoderOp::ResolveQuerySet {
                    query_set,
                    first_query,
                    query_count,
                    destination,
                    destination_offset,
                } => {
                    let query_set_handle = match client.objects.get(&query_set) {
                        Some(Resource::QuerySet(resource)) => Some(resource.query_set.clone()),
                        _ => None,
                    };
                    let destination_handle = match client.objects.get(&destination) {
                        Some(Resource::Buffer(buffer)) => Some(buffer.buffer.clone()),
                        _ => None,
                    };
                    match (query_set_handle, destination_handle) {
                        (Some(query_set_handle), Some(destination_handle)) => {
                            resources.record_query_set(query_set);
                            resources.record_buffer(destination);
                            encoder.resolve_query_set(
                                &query_set_handle,
                                first_query..first_query.saturating_add(query_count),
                                &destination_handle,
                                destination_offset,
                            )
                        }
                        _ => dispatch_one_error(
                            client,
                            device_id,
                            &state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("resolveQuerySet resource is invalid"),
                            },
                        ),
                    }
                }
            }
        }
        if client.error_generated.get() {
            client.objects.insert(command_buffer_id, Resource::Invalid);
            return;
        }
        let command_buffer = encoder.finish();
        // Step 5: Set commandBuffer.[[used_bind_groups]] to this.[[used_bind_groups]].
        // Note: the resources the command buffer uses are checked for availability
        // at submit, not here.
        client.objects.insert(
            command_buffer_id,
            Resource::CommandBuffer {
                device: device_id,
                buffer: Some(command_buffer),
                resources,
            },
        );
    });
    let mut args = vec![
        trace::trace_id(client.client, command_buffer_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("commandBuffer"),
    ];
    args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Finish", args);
}

/// Encodes the recorded render pass operations into the wgpu command encoder
/// for step 4 of <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>.
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_render_pass(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    state: &Rc<RefCell<DeviceState>>,
    encoder: &mut wgpu::CommandEncoder,
    descriptor: RenderPassDescriptorData,
    operations: Vec<RenderOp>,
    resources: &mut CommandBufferResources,
) {
    struct ResolvedColor {
        view: wgpu::TextureView,
        resolve_target: Option<wgpu::TextureView>,
        depth_slice: Option<u32>,
        clear_value: Color,
        load_op: LoadOp<()>,
        store_op: StoreOp,
    }
    let mut pass_color_formats: Vec<Option<TextureFormat>> =
        Vec::with_capacity(descriptor.color_attachments.len());
    let mut pass_sample_count: Option<u32> = None;
    for attachment in &descriptor.color_attachments {
        let info =
            attachment
                .as_ref()
                .and_then(|attachment| match client.objects.get(&attachment.view) {
                    Some(Resource::TextureView(view)) => Some((view.format, view.sample_count)),
                    _ => None,
                });
        match info {
            Some((format, sample_count)) => {
                pass_color_formats.push(Some(format));
                pass_sample_count.get_or_insert(sample_count);
            }
            None => pass_color_formats.push(None),
        }
    }
    let mut pass_depth_stencil_format = None;
    let mut pass_depth_read_only = false;
    let mut pass_stencil_read_only = false;
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        pass_depth_read_only = attachment.depth_read_only;
        pass_stencil_read_only = attachment.stencil_read_only;
        if let Some(Resource::TextureView(view)) = client.objects.get(&attachment.view) {
            pass_depth_stencil_format = Some(view.format);
            pass_sample_count.get_or_insert(view.sample_count);
        }
    }
    let pass_sample_count = pass_sample_count.unwrap_or(1);
    let mut colors: Vec<Option<ResolvedColor>> =
        Vec::with_capacity(descriptor.color_attachments.len());
    for attachment in &descriptor.color_attachments {
        let Some(attachment) = attachment else {
            colors.push(None);
            continue;
        };
        let view = match client.objects.get(&attachment.view) {
            Some(Resource::TextureView(view)) => {
                resources.record_texture(view.texture);
                Some(view.view.clone())
            }
            _ => None,
        };
        let resolve_target =
            attachment
                .resolve_target
                .and_then(|target| match client.objects.get(&target) {
                    Some(Resource::TextureView(view)) => {
                        resources.record_texture(view.texture);
                        Some(view.view.clone())
                    }
                    _ => {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("render pass resolve target is invalid"),
                            },
                        );
                        None
                    }
                });
        match view {
            Some(view) => colors.push(Some(ResolvedColor {
                view,
                resolve_target,
                depth_slice: attachment.depth_slice,
                clear_value: attachment.clear_value,
                load_op: attachment.load_op,
                store_op: attachment.store_op,
            })),
            None => {
                dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render pass color attachment view is invalid"),
                    },
                );
                colors.push(None);
            }
        }
    }
    struct ResolvedDepthStencil {
        view: wgpu::TextureView,
        depth_clear: f32,
        stencil_clear: u32,
        depth_load: Option<LoadOp<()>>,
        depth_store: Option<StoreOp>,
        stencil_load: Option<LoadOp<()>>,
        stencil_store: Option<StoreOp>,
    }
    let mut depth_stencil: Option<ResolvedDepthStencil> = None;
    if let Some(attachment) = &descriptor.depth_stencil_attachment {
        match client.objects.get(&attachment.view) {
            Some(Resource::TextureView(view)) => {
                resources.record_texture(view.texture);
                let (has_depth, has_stencil) = match view.aspect {
                    TextureAspect::DepthOnly => (true, false),
                    TextureAspect::StencilOnly => (false, true),
                    TextureAspect::All => (
                        view.format.has_depth_aspect(),
                        view.format.has_stencil_aspect(),
                    ),
                    TextureAspect::Plane0 | TextureAspect::Plane1 | TextureAspect::Plane2 => {
                        (false, false)
                    }
                };
                let depth_ops_ok = if has_depth && !attachment.depth_read_only {
                    attachment.depth_load_op.is_some() && attachment.depth_store_op.is_some()
                } else {
                    attachment.depth_load_op.is_none() && attachment.depth_store_op.is_none()
                };
                let stencil_ops_ok = if has_stencil && !attachment.stencil_read_only {
                    attachment.stencil_load_op.is_some() && attachment.stencil_store_op.is_some()
                } else {
                    attachment.stencil_load_op.is_none() && attachment.stencil_store_op.is_none()
                };
                let transient_ok = !view.usage.contains(TextureUsages::TRANSIENT_ATTACHMENT)
                    || ((!has_depth
                        || (attachment.depth_load_op == Some(LoadOp::Clear(()))
                            && attachment.depth_store_op == Some(StoreOp::Discard)))
                        && (!has_stencil
                            || (attachment.stencil_load_op == Some(LoadOp::Clear(()))
                                && attachment.stencil_store_op == Some(StoreOp::Discard))));
                if !depth_ops_ok || !stencil_ops_ok || !transient_ok {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("depth/stencil attachment settings are invalid"),
                        },
                    );
                }
                depth_stencil = Some(ResolvedDepthStencil {
                    view: view.view.clone(),
                    depth_clear: attachment.depth_clear_value,
                    stencil_clear: attachment.stencil_clear_value,
                    depth_load: attachment.depth_load_op,
                    depth_store: attachment.depth_store_op,
                    stencil_load: attachment.stencil_load_op,
                    stencil_store: attachment.stencil_store_op,
                });
            }
            _ => dispatch_one_error(
                client,
                device_id,
                state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("render pass depth attachment view is invalid"),
                },
            ),
        }
    }
    let color_attachments: Vec<Option<wgpu::RenderPassColorAttachment>> = colors
        .iter()
        .map(|attachment| {
            attachment
                .as_ref()
                .map(|attachment| wgpu::RenderPassColorAttachment {
                    view: &attachment.view,
                    depth_slice: attachment.depth_slice,
                    resolve_target: attachment.resolve_target.as_ref(),
                    ops: wgpu::Operations {
                        load: match attachment.load_op {
                            LoadOp::Load => wgpu::LoadOp::Load,
                            LoadOp::Clear(()) => wgpu::LoadOp::Clear(attachment.clear_value),
                            LoadOp::DontCare(token) => wgpu::LoadOp::DontCare(token),
                        },
                        store: attachment.store_op,
                    },
                })
        })
        .collect();
    let depth_attachment =
        depth_stencil
            .as_ref()
            .map(|ds| wgpu::RenderPassDepthStencilAttachment {
                view: &ds.view,
                depth_ops: depth_load_store(ds.depth_load, ds.depth_store, ds.depth_clear),
                stencil_ops: depth_load_store(ds.stencil_load, ds.stencil_store, ds.stencil_clear),
            });
    let occlusion_query_set =
        descriptor
            .occlusion_query_set
            .and_then(|id| match client.objects.get(&id) {
                Some(Resource::QuerySet(resource)) => {
                    resources.record_query_set(id);
                    Some(resource.query_set.clone())
                }
                _ => {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("render pass occlusion query set is invalid"),
                        },
                    );
                    None
                }
            });
    let timestamp_query_set = descriptor
        .timestamp_writes
        .as_ref()
        .and_then(|writes| match client.objects.get(&writes.query_set) {
            Some(Resource::QuerySet(resource)) => {
                resources.record_query_set(writes.query_set);
                Some(resource.query_set.clone())
            }
            _ => {
                dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render pass timestamp query set is invalid"),
                    },
                );
                None
            }
        });
    let timestamp_writes = descriptor.timestamp_writes.as_ref().and_then(|writes| {
        timestamp_query_set
            .as_ref()
            .map(|query_set| wgpu::RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                end_of_pass_write_index: writes.end_of_pass_write_index,
            })
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(descriptor.label.as_str()),
        color_attachments: &color_attachments,
        depth_stencil_attachment: depth_attachment,
        timestamp_writes,
        occlusion_query_set: occlusion_query_set.as_ref(),
        multiview_mask: None,
    });
    let empty_vertex_buffer = state.borrow().empty_vertex_buffer.clone();
    let mut current_index_buffer: Option<(u64, u64)> = None;
    let mut current_vertex_buffers: Vec<Option<VertexBufferLayoutData>> = Vec::new();
    let mut bound_vertex_buffers: HashMap<u32, u64> = HashMap::new();
    let mut draw_count: u64 = 0;
    let max_immediate_size = state.borrow().webgpu_limits.max_immediate_size;
    let mut immediate_state = ImmediateReplayState::new(max_immediate_size);
    let mut current_pipeline: Option<(naga::valid::ImmediateSlots, u32)> = None;
    let mut wgpu_immediate_dirty = false;
    enum RenderReplayOp {
        Op(RenderOp),
        ResetImmediateState,
    }
    let mut pending: std::collections::VecDeque<RenderReplayOp> =
        operations.into_iter().map(RenderReplayOp::Op).collect();
    while let Some(replay_op) = pending.pop_front() {
        let operation = match replay_op {
            RenderReplayOp::ResetImmediateState => {
                immediate_state.reset_slots();
                wgpu_immediate_dirty = true;
                continue;
            }
            RenderReplayOp::Op(operation) => operation,
        };
        match operation {
            RenderOp::ExecuteBundle(bundle_id) => match client.objects.get(&bundle_id) {
                Some(Resource::RenderBundle(bundle)) => {
                    let compatible = bundle.device == device_id
                        && render_pass_layouts_equal(
                            &pass_color_formats,
                            &bundle.color_formats,
                            pass_depth_stencil_format == bundle.depth_stencil_format,
                            pass_sample_count == bundle.sample_count,
                        )
                        && (!pass_depth_read_only || bundle.depth_read_only)
                        && (!pass_stencil_read_only || bundle.stencil_read_only);
                    if compatible {
                        pending.push_front(RenderReplayOp::ResetImmediateState);
                        for op in bundle.operations.iter().rev() {
                            pending.push_front(RenderReplayOp::Op(op.clone()));
                        }
                        pending.push_front(RenderReplayOp::ResetImmediateState);
                    } else {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from(
                                    "render bundle is not compatible with the render pass",
                                ),
                            },
                        );
                    }
                }
                _ => dispatch_one_error(
                    client,
                    device_id,
                    state,
                    GpuErrorData {
                        kind: GpuErrorKind::Validation,
                        message: String::from("render bundle is invalid"),
                    },
                ),
            },
            RenderOp::BeginOcclusionQuery(query_index) => {
                pass.begin_occlusion_query(query_index);
            }
            RenderOp::EndOcclusionQuery => {
                pass.end_occlusion_query();
            }
            RenderOp::SetPipeline(pipeline_id) => match client.objects.get(&pipeline_id) {
                Some(Resource::RenderPipeline(pipeline)) => {
                    pass.set_pipeline(&pipeline.pipeline);
                    current_vertex_buffers = pipeline.vertex_buffers.clone();
                    current_pipeline =
                        Some((pipeline.immediate_slots_used, pipeline.immediate_size));
                    wgpu_immediate_dirty = true;
                }
                _ => {
                    current_pipeline = None;
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("render pipeline is invalid"),
                        },
                    );
                }
            },
            RenderOp::SetImmediates { offset, data } => {
                if let Err(message) =
                    immediate_state.validate_and_record(offset, &data, max_immediate_size)
                {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message,
                        },
                    );
                }
                wgpu_immediate_dirty = true;
            }
            RenderOp::SetBindGroup {
                index,
                group,
                offsets,
            } => {
                let bind_group = group.and_then(|group_id| match client.objects.get(&group_id) {
                    Some(Resource::BindGroup(group, _, used_resources, _)) => {
                        for resource in used_resources {
                            resources.record(*resource);
                        }
                        Some(group.clone())
                    }
                    _ => {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("render bind group is invalid"),
                            },
                        );
                        None
                    }
                });
                pass.set_bind_group(index, bind_group.as_ref(), &offsets);
            }
            RenderOp::SetVertexBuffer {
                slot,
                buffer,
                offset,
                size,
            } => {
                bound_vertex_buffers.remove(&slot);
                if let Some(buffer_id) = buffer
                    && let Some(slice_size) = with_buffer_slice(
                        client,
                        state,
                        device_id,
                        buffer_id,
                        offset,
                        size,
                        4,
                        resources,
                        |slice| match slice {
                            Some(slice) => pass.set_vertex_buffer(slot, slice),
                            None => pass.set_vertex_buffer(slot, empty_vertex_buffer.slice(0..4)),
                        },
                    )
                {
                    bound_vertex_buffers.insert(slot, slice_size);
                }
            }
            RenderOp::SetIndexBuffer {
                buffer,
                format,
                offset,
                size,
            } => {
                let index_size = match format {
                    IndexFormat::Uint16 => 2,
                    IndexFormat::Uint32 => 4,
                };
                if let Some(slice_size) = with_buffer_slice(
                    client,
                    state,
                    device_id,
                    buffer,
                    offset,
                    size,
                    index_size,
                    resources,
                    |slice| {
                        if let Some(slice) = slice {
                            pass.set_index_buffer(slice, format);
                        }
                    },
                ) {
                    current_index_buffer = Some((slice_size, index_size));
                }
            }
            RenderOp::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if vertex_buffers_out_of_bounds(
                    &current_vertex_buffers,
                    &bound_vertex_buffers,
                    true,
                    first_vertex as u64 + vertex_count as u64,
                    first_instance as u64 + instance_count as u64,
                ) {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("vertex buffer is out of bounds"),
                        },
                    );
                    continue;
                }
                draw_count += 1;
                pass.draw(
                    first_vertex..first_vertex.saturating_add(vertex_count),
                    first_instance..first_instance.saturating_add(instance_count),
                );
            }
            RenderOp::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                base_vertex,
                first_instance,
            } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if let Some((buffer_size, index_size)) = current_index_buffer {
                    let required = (first_index as u64)
                        .checked_add(index_count as u64)
                        .and_then(|count| count.checked_mul(index_size));
                    if required.is_none_or(|end| end > buffer_size) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("drawIndexed range exceeds index buffer"),
                            },
                        );
                        continue;
                    }
                    if buffer_size == 0 {
                        continue;
                    }
                }
                if vertex_buffers_out_of_bounds(
                    &current_vertex_buffers,
                    &bound_vertex_buffers,
                    false,
                    0,
                    first_instance as u64 + instance_count as u64,
                ) {
                    dispatch_one_error(
                        client,
                        device_id,
                        state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("instance vertex buffer is out of bounds"),
                        },
                    );
                    continue;
                }
                draw_count += 1;
                pass.draw_indexed(
                    first_index..first_index.saturating_add(index_count),
                    base_vertex,
                    first_instance..first_instance.saturating_add(instance_count),
                );
            }
            RenderOp::DrawIndirect { buffer, offset } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 16, resources)
                {
                    draw_count += 1;
                    pass.draw_indirect(&buffer, offset);
                }
            }
            RenderOp::DrawIndexedIndirect { buffer, offset } => {
                if let Some((required, immediate_size)) = current_pipeline {
                    if !immediate_state.contains(required) {
                        dispatch_one_error(
                            client,
                            device_id,
                            state,
                            GpuErrorData {
                                kind: GpuErrorKind::Validation,
                                message: String::from("required immediate data has not been set"),
                            },
                        );
                        continue;
                    }
                    if wgpu_immediate_dirty {
                        immediate_state.apply_to(immediate_size, |offset, data| {
                            pass.set_immediates(offset, data);
                        });
                        wgpu_immediate_dirty = false;
                    }
                }
                if let Some((buffer, _)) =
                    buffer_for_indirect(client, state, device_id, buffer, offset, 20, resources)
                {
                    draw_count += 1;
                    pass.draw_indexed_indirect(&buffer, offset);
                }
            }
            RenderOp::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => {
                pass.set_viewport(x, y, width, height, min_depth, max_depth);
            }
            RenderOp::SetScissorRect {
                x,
                y,
                width,
                height,
            } => {
                pass.set_scissor_rect(x, y, width, height);
            }
            RenderOp::SetBlendConstant(color) => {
                pass.set_blend_constant(wgpu::Color {
                    r: color[0],
                    g: color[1],
                    b: color[2],
                    a: color[3],
                });
            }
            RenderOp::SetStencilReference(reference) => {
                pass.set_stencil_reference(reference);
            }
        }
    }
    if draw_count > descriptor.max_draw_count {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("render pass draw count exceeds maxDrawCount"),
            },
        );
    }
}

fn render_pass_layouts_equal(
    pass_colors: &[Option<TextureFormat>],
    bundle_colors: &[Option<TextureFormat>],
    same_depth_stencil_format: bool,
    same_sample_count: bool,
) -> bool {
    if !same_depth_stencil_format || !same_sample_count {
        return false;
    }
    let trimmed = |formats: &[Option<TextureFormat>]| {
        let mut end = formats.len();
        while end > 0 && formats[end - 1].is_none() {
            end -= 1;
        }
        formats[..end].to_vec()
    };
    trimmed(pass_colors) == trimmed(bundle_colors)
}

fn vertex_buffers_out_of_bounds(
    vertex_buffers: &[Option<VertexBufferLayoutData>],
    bound_sizes: &HashMap<u32, u64>,
    validate_vertex_step: bool,
    vertex_stride_count: u64,
    instance_stride_count: u64,
) -> bool {
    for (slot, layout) in vertex_buffers.iter().enumerate() {
        let Some(layout) = layout else {
            continue;
        };
        let stride_count = match layout.step_mode {
            wgpu::VertexStepMode::Vertex if !validate_vertex_step => continue,
            wgpu::VertexStepMode::Vertex => vertex_stride_count,
            wgpu::VertexStepMode::Instance => instance_stride_count,
        };
        if stride_count == 0 {
            continue;
        }
        let Some(buffer_size) = bound_sizes.get(&(slot as u32)) else {
            continue;
        };
        let last_stride = layout
            .attributes
            .iter()
            .map(|attribute| attribute.offset + attribute.format.size())
            .max()
            .unwrap_or(0);
        let required = (stride_count - 1)
            .saturating_mul(layout.array_stride)
            .saturating_add(last_stride);
        if required > *buffer_size {
            return true;
        }
    }
    false
}

fn depth_load_store<T: Copy>(
    load: Option<LoadOp<()>>,
    store: Option<StoreOp>,
    clear: T,
) -> Option<wgpu::Operations<T>> {
    if load.is_none() && store.is_none() {
        return None;
    }
    Some(wgpu::Operations {
        load: match load.unwrap_or(LoadOp::Load) {
            LoadOp::Load => wgpu::LoadOp::Load,
            LoadOp::Clear(()) => wgpu::LoadOp::Clear(clear),
            LoadOp::DontCare(token) => wgpu::LoadOp::DontCare(token),
        },
        store: store.unwrap_or(StoreOp::Store),
    })
}

#[allow(clippy::too_many_arguments)]
fn with_buffer_slice(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    size: Option<u64>,
    offset_alignment: u64,
    resources: &mut CommandBufferResources,
    f: impl FnOnce(Option<wgpu::BufferSlice<'_>>),
) -> Option<u64> {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex/index buffer is invalid"),
            },
        );
        return None;
    };
    let end = size
        .map(|size| offset.saturating_add(size))
        .unwrap_or(buffer_resource.size);
    if offset > buffer_resource.size
        || end > buffer_resource.size
        || offset > end
        || !offset.is_multiple_of(offset_alignment)
    {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("vertex/index buffer range is invalid"),
            },
        );
        return None;
    }
    resources.record_buffer(buffer_id);
    let buffer = buffer_resource.buffer.clone();
    let slice_size = end - offset;
    let slice = (slice_size > 0).then(|| buffer.slice(offset..end));
    f(slice);
    Some(slice_size)
}

fn buffer_for_indirect(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    size: u64,
    resources: &mut CommandBufferResources,
) -> Option<(wgpu::Buffer, u64)> {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("indirect buffer is invalid"),
            },
        );
        return None;
    };
    if !offset.is_multiple_of(4)
        || offset
            .checked_add(size)
            .is_none_or(|end| end > buffer_resource.size)
    {
        dispatch_one_error(
            client,
            device_id,
            state,
            GpuErrorData {
                kind: GpuErrorKind::Validation,
                message: String::from("indirect buffer range is invalid"),
            },
        );
        return None;
    }
    resources.record_buffer(buffer_id);
    Some((buffer_resource.buffer.clone(), offset))
}

pub(super) fn resource_use_is_available(
    client: &ContentTimeline,
    resource: ResourceUse,
    device_id: ObjectId,
) -> bool {
    match resource {
        ResourceUse::Buffer(buffer_id) => matches!(
            client.objects.get(&buffer_id),
            Some(Resource::Buffer(buffer))
                if buffer.device == device_id
                    && !buffer.destroyed
                    && !buffer.mapped
                    && buffer.current_map.is_none()
        ),
        ResourceUse::Texture(texture_id) => matches!(
            client.objects.get(&texture_id),
            Some(Resource::Texture(texture))
                if texture.device == device_id && !texture.destroyed
        ),
        ResourceUse::QuerySet(query_set_id) => matches!(
            client.objects.get(&query_set_id),
            Some(Resource::QuerySet(query_set))
                if query_set.device == device_id && !query_set.destroyed
        ),
    }
}
