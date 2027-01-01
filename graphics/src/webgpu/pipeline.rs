use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;

use crossbeam_channel::Sender;
use ipc_messages::webgpu::{
    BindGroupDescriptor, BindGroupLayoutDescriptor, BindGroupResourceDescriptor,
    CompilationMessageData, CompilationMessageKind, ComputePipelineDescriptor,
    ComputePipelineResult, ContentTimelineSteps, ObjectId, PipelineLayoutDescriptor,
    RenderPipelineDescriptor, RenderPipelineResult, RequestId, ShaderModuleDescriptor,
};
use log::error;
use wgpu::naga;
use wgpu::{
    BindGroupLayoutEntry, BindingType, ExternalTexture, ExternalTextureDescriptor,
    ExternalTextureFormat, ExternalTextureTransferFunction, PipelineCompilationOptions,
    TextureAspect, TextureDimension, TextureFormat, TextureUsages, TextureViewDimension,
};
use wgpu_types::{SamplerDescriptor, TextureFormatFeatureFlags};

use super::shader_validation;
use super::usage::{Subresource, UsageScope};
use super::{
    BackendEvent, BindGroupLayoutResource, ComputePipelineResource, ContentTimeline, DeviceState,
    FuturePool, GpuErrorData, GpuErrorKind, PipelineLayoutResource, RenderPipelineResource,
    Resource, ResourceUse, SamplerResource, ShaderModuleResource, TextureViewResource,
    TimelineEventData, TimelineEventOutcome, TimelineListenerKind, binding_entry_usage,
    describe_wgpu_error, device_state, dispatch_one_error, drain_wgpu_errors,
    listen_for_timeline_event, run_device_operation, texture_aspect_label, trace, trace_event,
};

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
/// Device timeline steps:
/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createshadermodule>
/// Device timeline steps:
pub(super) fn handle_create_shader_module(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    module_id: ObjectId,
    descriptor: ShaderModuleDescriptor,
) {
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(module_id, Resource::Invalid);
            return;
        };
        // Step 1: Let error be any error that results from shader module creation with the WGSL source descriptor.code, or null if no errors occurred.
        // Step 2: If any of the following requirements are unmet, generate a validation error, invalidate sm, and return.
        // Note: WGSL errors are reported through getCompilationInfo and at
        // pipeline creation; this handler does not dispatch them as device errors
        // during shader module creation.
        let (device, internal_features, downlevel_flags) = {
            let state = state.borrow();
            (
                state.device.clone(),
                state.internal_features,
                state.downlevel_flags,
            )
        };
        let parsed = shader_validation::parse_shader_module(
            &descriptor.code,
            internal_features,
            downlevel_flags,
        )
        .map(Rc::new);
        let module = {
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = match &parsed {
                Ok(parsed) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(descriptor.label.as_str()),
                    source: wgpu::ShaderSource::Naga(Cow::Owned(parsed.module.clone())),
                }),
                Err(_) => device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(descriptor.label.as_str()),
                    source: wgpu::ShaderSource::Wgsl(descriptor.code.clone().into()),
                }),
            };
            drop(guard);
            module
        };
        if let Err(error) = &parsed {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: format!("shader module creation failed: {error}"),
                },
            );
        }
        client.objects.insert(
            module_id,
            Resource::ShaderModule(ShaderModuleResource {
                device: device_id,
                module,
                source: descriptor.code,
                parsed,
            }),
        );
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, module_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("shaderModule"),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
/// Device timeline steps:
pub(super) fn handle_get_compilation_info(
    event_tx: &Sender<BackendEvent>,
    future_pool: &FuturePool,
    client: &mut ContentTimeline,
    device_id: ObjectId,
    module_id: ObjectId,
    request: RequestId,
) {
    let Some(Resource::ShaderModule(module_resource)) = client.objects.get(&module_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::CompilationInfo {
                request,
                messages: Vec::new(),
            },
        );
        return;
    };
    let source = module_resource.source.clone();
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::CompilationInfo {
                request,
                messages: Vec::new(),
            },
        );
        return;
    };
    trace_event(
        client,
        "GetCompilationInfoDevice",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            trace::trace_id(client.client, module_id),
        ],
    );
    let client_id = client.client;
    let steps_sender = client.steps_sender();
    // Step 1: Let event occur upon the (successful or unsuccessful) completion of shader module creation for this.
    // Note: the future worker waits for compilation and sends the completion
    // through BackendEvent::TimelineEvent.
    let device = state.borrow().device.clone();
    let event_tx = event_tx.clone();
    future_pool.spawn(move || {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        drop(guard);
        let info = pollster::block_on(module.get_compilation_info());
        let messages = info
            .messages
            .into_iter()
            .map(|message| {
                let (line_num, line_pos, offset, length) = match message.location {
                    Some(location) => (
                        location.line_number as u64,
                        location.line_position as u64,
                        location.offset as u64,
                        location.length as u64,
                    ),
                    None => (0, 0, 0, 0),
                };
                CompilationMessageData {
                    message: message.message,
                    kind: match message.message_type {
                        wgpu::CompilationMessageType::Error => CompilationMessageKind::Error,
                        wgpu::CompilationMessageType::Warning => CompilationMessageKind::Warning,
                        wgpu::CompilationMessageType::Info => CompilationMessageKind::Info,
                    },
                    line_num,
                    line_pos,
                    offset,
                    length,
                }
            })
            .collect();
        if let Err(send_error) = event_tx.send(BackendEvent::TimelineEvent {
            client: client_id,
            device: device_id,
            event: request,
            data: TimelineEventData::CompilationInfo(messages),
        }) {
            error!("[webgpu] failed to deliver compilation info event: {send_error}");
        }
    });
    // Step 2: Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline.
    listen_for_timeline_event(
        &state,
        request,
        TimelineListenerKind::CompilationInfo,
        Box::new(move |outcome| {
            let messages = match outcome {
                TimelineEventOutcome::Completed(TimelineEventData::CompilationInfo(messages)) => {
                    messages
                }
                TimelineEventOutcome::DeviceLost => Vec::new(),
                _ => unreachable!("compilation info listener received another timeline event"),
            };
            steps_sender.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::CompilationInfo { request, messages },
            );
        }),
    );
}

struct ResolvedPipelineLayout {
    layout: Option<wgpu::PipelineLayout>,
    bindings: Option<Vec<Option<Vec<u32>>>>,
    immediate_size: Option<u32>,
    bind_group_count: usize,
}

fn resolve_pipeline_layout(
    client: &ContentTimeline,
    device_id: ObjectId,
    layout_id: Option<ObjectId>,
) -> Result<ResolvedPipelineLayout, String> {
    let Some(layout_id) = layout_id else {
        return Ok(ResolvedPipelineLayout {
            layout: None,
            bindings: None,
            immediate_size: None,
            bind_group_count: 0,
        });
    };
    let Some(Resource::PipelineLayout(layout)) = client.objects.get(&layout_id) else {
        return Err(String::from("pipeline layout is invalid"));
    };
    if layout.device != device_id {
        return Err(String::from("pipeline layout belongs to another device"));
    }
    let mut bindings = Vec::with_capacity(layout.bind_group_layouts.len());
    for bind_group_layout_id in &layout.bind_group_layouts {
        match bind_group_layout_id {
            None => bindings.push(None),
            Some(id) => match client.objects.get(id) {
                Some(Resource::BindGroupLayout(bgl)) if bgl.device == device_id => {
                    bindings.push(Some(bgl.bindings.clone()));
                }
                _ => {
                    return Err(String::from("pipeline layout bind group layout is invalid"));
                }
            },
        }
    }
    Ok(ResolvedPipelineLayout {
        layout: Some(layout.layout.clone()),
        bindings: Some(bindings),
        immediate_size: Some(layout.immediate_size),
        bind_group_count: layout.bind_group_layouts.len(),
    })
}

fn parsed_shader_module(
    client: &ContentTimeline,
    module_id: ObjectId,
    device_id: ObjectId,
) -> Result<Rc<shader_validation::ParsedShaderModule>, String> {
    match client.objects.get(&module_id) {
        Some(Resource::ShaderModule(module)) if module.device == device_id => module
            .parsed
            .clone()
            .map_err(|error| format!("shader module is invalid: {error}")),
        Some(Resource::ShaderModule(_)) => Err(String::from(
            "pipeline shader module belongs to another device",
        )),
        _ => Err(String::from("pipeline shader module is invalid")),
    }
}

fn wgpu_shader_module(
    client: &ContentTimeline,
    module_id: ObjectId,
    device_id: ObjectId,
) -> Result<wgpu::ShaderModule, String> {
    match client.objects.get(&module_id) {
        Some(Resource::ShaderModule(module)) if module.device == device_id => {
            Ok(module.module.clone())
        }
        Some(Resource::ShaderModule(_)) => Err(String::from(
            "pipeline shader module belongs to another device",
        )),
        _ => Err(String::from("pipeline shader module is invalid")),
    }
}

fn round_up_4(value: u32) -> u32 {
    value.next_multiple_of(4)
}

fn layout_reflection<'a>(
    layout: &'a ResolvedPipelineLayout,
) -> Option<shader_validation::LayoutReflection<'a>> {
    layout
        .bindings
        .as_ref()
        .map(|bindings| shader_validation::LayoutReflection {
            bind_group_layouts: bindings,
            immediate_size: layout.immediate_size.unwrap_or(0),
        })
}

struct PreparedComputePipeline {
    module: wgpu::ShaderModule,
    layout: Option<wgpu::PipelineLayout>,
    reflection: shader_validation::PipelineReflection,
    immediate_size: u32,
}

fn prepare_compute_pipeline(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &ComputePipelineDescriptor,
) -> Result<PreparedComputePipeline, GpuErrorData> {
    let validation_error = |message: String| GpuErrorData {
        kind: GpuErrorKind::Validation,
        message,
    };
    let parsed =
        parsed_shader_module(client, descriptor.module, device_id).map_err(validation_error)?;
    let module =
        wgpu_shader_module(client, descriptor.module, device_id).map_err(validation_error)?;
    let layout =
        resolve_pipeline_layout(client, device_id, descriptor.layout).map_err(validation_error)?;
    let reflection = shader_validation::reflect_entry_point(
        &parsed,
        naga::ShaderStage::Compute,
        descriptor.entry_point.as_deref(),
        &descriptor.constants,
    )
    .map_err(validation_error)?;
    let limits = state.borrow().webgpu_limits.clone();
    shader_validation::validate_compute_workgroup(&reflection, &limits)
        .map_err(validation_error)?;
    let reflection_layout = layout_reflection(&layout);
    shader_validation::validate_shader_bindings(
        &[&reflection],
        reflection_layout.as_ref(),
        limits.max_bind_groups,
    )
    .map_err(validation_error)?;
    shader_validation::validate_storage_texture_access(
        &[&reflection],
        state.borrow().webgpu_features,
    )
    .map_err(validation_error)?;
    let immediate_size = layout
        .immediate_size
        .unwrap_or_else(|| round_up_4(reflection.immediate_required_size));
    Ok(PreparedComputePipeline {
        module,
        layout: layout.layout,
        reflection,
        immediate_size,
    })
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipeline>
/// Device timeline steps:
pub(super) fn handle_create_compute_pipeline(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    descriptor: ComputePipelineDescriptor,
) {
    let dependencies: Vec<ObjectId> = descriptor
        .layout
        .iter()
        .copied()
        .chain([descriptor.module])
        .collect();
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(pipeline_id, Resource::Invalid);
            return;
        };
        // Step 1: Let layout be a new default pipeline layout for pipeline if descriptor.layout is "auto", and descriptor.layout otherwise.
        // Step 2: All of the requirements in the following steps must be met. If any are unmet, generate a validation error, invalidate pipeline and return.
        // Note: the shader-module, layout, workgroup and binding checks run
        // through shader reflection before wgpu pipeline creation.
        let prepared = match prepare_compute_pipeline(client, &state, device_id, &descriptor) {
            Ok(prepared) => prepared,
            Err(error) => {
                dispatch_one_error(client, device_id, &state, error);
                client.objects.insert(pipeline_id, Resource::Invalid);
                return;
            }
        };
        let device = state.borrow().device.clone();
        let constants: Vec<(&str, f64)> = descriptor
            .constants
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect();
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(descriptor.label.as_str()),
            layout: prepared.layout.as_ref(),
            module: &prepared.module,
            entry_point: descriptor.entry_point.as_deref(),
            compilation_options: PipelineCompilationOptions {
                constants: &constants,
                zero_initialize_workgroup_memory: true,
            },
            cache: None,
        });
        // Step 3: If any pipeline-creation uncategorized errors result from the implementation of pipeline creation, generate an internal error, invalidate pipeline and return.
        // Step 4: Set pipeline.[[layout]] to layout.
        // Note: uncaptured errors from pipeline creation are delivered to the
        // device's error handler and dispatched by dispatch_all_errors.
        client.objects.insert(
            pipeline_id,
            Resource::ComputePipeline(ComputePipelineResource {
                pipeline,
                immediate_slots_used: prepared.reflection.immediate_slots_used,
                immediate_size: prepared.immediate_size,
            }),
        );
    });
    let mut args = vec![
        trace::trace_id(client.client, pipeline_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("computePipeline"),
    ];
    args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", args);
}

/// Creates the wgpu compute pipeline for device-timeline step 1 of
/// GPUDevice.createComputePipelineAsync, capturing validation errors instead of
/// dispatching them to the device.
fn create_compute_pipeline_capturing_error(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &ComputePipelineDescriptor,
) -> Result<ComputePipelineResource, ComputePipelineResult> {
    if state.borrow().lost {
        return Err(ComputePipelineResult::Lost);
    }
    let prepared = prepare_compute_pipeline(client, state, device_id, descriptor)
        .map_err(ComputePipelineResult::ValidationError)?;
    let device = state.borrow().device.clone();
    let constants: Vec<(&str, f64)> = descriptor
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: prepared.layout.as_ref(),
        module: &prepared.module,
        entry_point: descriptor.entry_point.as_deref(),
        compilation_options: PipelineCompilationOptions {
            constants: &constants,
            zero_initialize_workgroup_memory: true,
        },
        cache: None,
    });
    let errors = drain_wgpu_errors(state);
    if let Some(first) = errors.into_iter().next() {
        return Err(ComputePipelineResult::ValidationError(describe_wgpu_error(
            first,
        )));
    }
    Ok(ComputePipelineResource {
        pipeline,
        immediate_slots_used: prepared.reflection.immediate_slots_used,
        immediate_size: prepared.immediate_size,
    })
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
/// Device timeline steps:
pub(super) fn handle_create_compute_pipeline_async(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    request: RequestId,
    descriptor: ComputePipelineDescriptor,
) {
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::ComputePipeline {
                request,
                result: ComputePipelineResult::Lost,
            },
        );
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    // Step 1: Let pipeline be a new GPUComputePipeline created as if this.createComputePipeline() was called with descriptor, except capturing any errors as error, rather than dispatching them to the device.
    let dependencies: Vec<ObjectId> = descriptor
        .layout
        .into_iter()
        .chain([descriptor.module])
        .collect();
    let creation = create_compute_pipeline_capturing_error(client, &state, device_id, &descriptor);
    let (resource, result) = match creation {
        Ok(pipeline) => (
            Resource::ComputePipeline(pipeline),
            ComputePipelineResult::Created,
        ),
        Err(result) => (Resource::Invalid, result),
    };
    // Step 2: Let event occur upon the (successful or unsuccessful) completion of pipeline creation for pipeline.
    // Step 3: Listen for timeline event event on this.[[device]], handled by the subsequent steps on the device timeline of this.
    // Note: wgpu pipeline creation completes synchronously on this device
    // timeline, so the event is already complete and the subsequent device
    // timeline steps run now.
    client.objects.insert(pipeline_id, resource);
    // Step 1: If pipeline is valid or this is lost:
    // Step 1.1: Issue the following steps on contentTimeline:
    // Step 1.1.1: Resolve promise with pipeline.
    // Step 1.2: Return.
    // Step 2: If pipeline is invalid and error is an internal error, issue the following steps on contentTimeline, and return.
    // Step 2.1: Reject promise with a GPUPipelineError with reason "internal".
    // Step 3: If pipeline is invalid and error is a validation error, issue the following steps on contentTimeline, and return.
    // Step 3.1: Reject promise with a GPUPipelineError with reason "validation".
    // Note: content selects the promise outcome from the result; Lost resolves
    // with the pipeline object and ValidationError carries the error kind that
    // selects the GPUPipelineError reason.
    let errored = matches!(&result, ComputePipelineResult::ValidationError(_));
    let outcome = match &result {
        ComputePipelineResult::Created => "created",
        ComputePipelineResult::Lost => "lost",
        ComputePipelineResult::ValidationError(error) => {
            if error.kind == GpuErrorKind::Validation {
                "validation-error"
            } else {
                "internal-error"
            }
        }
    };
    let mut create_args = vec![
        trace::trace_id(client.client, pipeline_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("computePipeline"),
    ];
    create_args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", create_args);
    trace_event(
        client,
        "PipelineComplete",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            String::from(outcome),
        ],
    );
    if errored {
        client.record_operation_error(device_id);
    }
    client.queue_global_task_for_gpudevice(
        device_id,
        ContentTimelineSteps::ComputePipeline { request, result },
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpupipelinebase-getbindgrouplayout>
/// Device timeline steps:
pub(super) fn handle_get_bind_group_layout(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    layout_id: ObjectId,
    index: u32,
) {
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        };
        // Step 1: Let limits be this.[[device]].[[limits]].
        // Step 2: If any of the following conditions are unsatisfied generate a validation error, invalidate layout and return. this must be valid. index < limits.maxBindGroups.
        // Note: the index < limits.maxBindGroups check is not performed here; an
        // unknown pipeline id is reported as a validation error.
        let layout = match client.objects.get(&pipeline_id) {
            Some(Resource::ComputePipeline(pipeline)) => {
                Some(pipeline.pipeline.get_bind_group_layout(index))
            }
            Some(Resource::RenderPipeline(pipeline)) => {
                Some(pipeline.pipeline.get_bind_group_layout(index))
            }
            _ => None,
        };
        let Some(layout) = layout else {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline is invalid"),
                },
            );
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        };
        // Step 3: Initialize layout so it is a copy of this.[[layout]].[[bindGroupLayouts]][index].
        client.objects.insert(
            layout_id,
            Resource::BindGroupLayout(BindGroupLayoutResource {
                device: device_id,
                layout,
                bindings: Vec::new(),
                external_texture_bindings: Vec::new(),
                binding_usages: Vec::new(),
            }),
        );
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, layout_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("bindGroupLayout"),
            trace::trace_id(client.client, pipeline_id),
        ],
    );
}

fn external_texture_validation_message(view: &TextureViewResource) -> Option<String> {
    if !view.usage.contains(TextureUsages::TEXTURE_BINDING) {
        return Some(String::from(
            "external texture view usage lacks TEXTURE_BINDING",
        ));
    }
    if view.dimension != TextureViewDimension::D2 {
        return Some(String::from("external texture view dimension must be 2d"));
    }
    if view.mip_level_count != 1 {
        return Some(String::from(
            "external texture view mip level count must be 1",
        ));
    }
    if !matches!(
        view.format,
        TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm | TextureFormat::Rgba16Float
    ) {
        return Some(String::from(
            "external texture view format is not supported",
        ));
    }
    if view.sample_count != 1 {
        return Some(String::from("external texture sample count must be 1"));
    }
    None
}

fn create_external_texture(device: &wgpu::Device, view: &TextureViewResource) -> ExternalTexture {
    let descriptor = ExternalTextureDescriptor {
        label: None,
        width: view.width,
        height: view.height,
        format: ExternalTextureFormat::Rgba,
        yuv_conversion_matrix: [
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
        gamut_conversion_matrix: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        src_transfer_function: ExternalTextureTransferFunction::default(),
        dst_transfer_function: ExternalTextureTransferFunction::default(),
        sample_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        load_transform: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    };
    device.create_external_texture(&descriptor, &[&view.view])
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgroup>
/// Device timeline steps:
pub(super) fn handle_create_bind_group(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    group_id: ObjectId,
    descriptor: BindGroupDescriptor,
) {
    let dependencies: Vec<ObjectId> = std::iter::once(descriptor.layout)
        .chain(
            descriptor
                .entries
                .iter()
                .map(|entry| match &entry.resource {
                    BindGroupResourceDescriptor::Buffer { buffer, .. } => *buffer,
                    BindGroupResourceDescriptor::Sampler(id)
                    | BindGroupResourceDescriptor::Texture(id)
                    | BindGroupResourceDescriptor::TextureView(id) => *id,
                }),
        )
        .collect();
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(group_id, Resource::Invalid);
            return;
        };
        // Step 1: Let limits be this.[[device]].[[limits]].
        // Step 2: If any of the following conditions are unsatisfied generate a validation error, invalidate bindGroup and return.
        // Note: this handler checks the layout and resource existence, buffer range
        // and external-texture view shape; the remaining binding requirements of
        // step 2 are left to wgpu::Device::create_bind_group validation.
        let device = state.borrow().device.clone();
        let (layout, external_texture_bindings, binding_usages) =
            match client.objects.get(&descriptor.layout) {
                Some(Resource::BindGroupLayout(layout)) if layout.device == device_id => (
                    layout.layout.clone(),
                    layout.external_texture_bindings.clone(),
                    layout.binding_usages.clone(),
                ),
                _ => {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("bind group layout is invalid"),
                        },
                    );
                    client.objects.insert(group_id, Resource::Invalid);
                    return;
                }
            };
        enum OwnedBindingResource {
            Buffer(wgpu::Buffer, u64, Option<wgpu::BufferSize>),
            Sampler(wgpu::Sampler),
            TextureView(TextureViewResource),
            ExternalTexture(usize),
        }
        let mut resources: Vec<OwnedBindingResource> = Vec::with_capacity(descriptor.entries.len());
        let mut external_textures: Vec<ExternalTexture> = Vec::new();
        let mut used_resources: Vec<ResourceUse> = Vec::new();
        let mut usage_scope = UsageScope::default();
        let mut validation_message = None;
        for entry in &descriptor.entries {
            let expects_external_texture = external_texture_bindings.contains(&entry.binding);
            match &entry.resource {
                BindGroupResourceDescriptor::Buffer {
                    buffer,
                    offset,
                    size,
                } => match client.objects.get(buffer) {
                    Some(Resource::Buffer(buffer_resource))
                        if buffer_resource.device == device_id =>
                    {
                        let effective_size = match size {
                            Some(size) => *size,
                            None => buffer_resource.size.saturating_sub(*offset),
                        };
                        let end = offset.saturating_add(effective_size);
                        if *offset > buffer_resource.size
                            || effective_size == 0
                            || end > buffer_resource.size
                        {
                            validation_message = Some(String::from(
                                "bind group buffer range is outside the buffer",
                            ));
                            break;
                        }
                        resources.push(OwnedBindingResource::Buffer(
                            buffer_resource.buffer.clone(),
                            *offset,
                            size.and_then(std::num::NonZeroU64::new),
                        ));
                        used_resources.push(ResourceUse::Buffer(*buffer));
                        if let Some((_, usage)) = binding_usages
                            .iter()
                            .find(|(binding, _)| *binding == entry.binding)
                        {
                            usage_scope.add(Subresource::Buffer(*buffer), *usage);
                        }
                    }
                    _ => {
                        validation_message = Some(String::from("bind group buffer is invalid"));
                        break;
                    }
                },
                BindGroupResourceDescriptor::Sampler(sampler_id) => {
                    match client.objects.get(sampler_id) {
                        Some(Resource::Sampler(sampler)) if sampler.device == device_id => {
                            resources.push(OwnedBindingResource::Sampler(sampler.sampler.clone()));
                        }
                        _ => {
                            validation_message =
                                Some(String::from("bind group sampler is invalid"));
                            break;
                        }
                    }
                }
                BindGroupResourceDescriptor::TextureView(view_id) => {
                    match client.objects.get(view_id) {
                        Some(Resource::TextureView(view)) if view.device == device_id => {
                            used_resources.push(ResourceUse::Texture(view.texture));
                            if let Some((_, usage)) = binding_usages
                                .iter()
                                .find(|(binding, _)| *binding == entry.binding)
                            {
                                usage_scope.add(
                                    Subresource::Texture {
                                        texture: view.texture,
                                        aspect: texture_aspect_label(view.aspect),
                                    },
                                    *usage,
                                );
                            }
                            if expects_external_texture {
                                if let Some(message) = external_texture_validation_message(view) {
                                    validation_message = Some(message);
                                    break;
                                }
                                let index = external_textures.len();
                                external_textures.push(create_external_texture(&device, view));
                                resources.push(OwnedBindingResource::ExternalTexture(index));
                            } else {
                                resources.push(OwnedBindingResource::TextureView(view.clone()));
                            }
                        }
                        _ => {
                            validation_message =
                                Some(String::from("bind group texture view is invalid"));
                            break;
                        }
                    }
                }
                BindGroupResourceDescriptor::Texture(texture_id) => {
                    match client.objects.get(texture_id) {
                        Some(Resource::Texture(texture)) if texture.device == device_id => {
                            let dimension = match texture.descriptor.dimension {
                                TextureDimension::D1 => TextureViewDimension::D1,
                                TextureDimension::D2 => TextureViewDimension::D2,
                                TextureDimension::D3 => TextureViewDimension::D3,
                            };
                            let view = TextureViewResource {
                                device: device_id,
                                texture: *texture_id,
                                view: texture
                                    .texture
                                    .create_view(&wgpu::TextureViewDescriptor::default()),
                                format: texture.descriptor.format,
                                aspect: TextureAspect::All,
                                dimension,
                                mip_level_count: texture.descriptor.mip_level_count,
                                sample_count: texture.descriptor.sample_count,
                                usage: texture.descriptor.usage,
                                width: texture.descriptor.size.width,
                                height: texture.descriptor.size.height,
                            };
                            used_resources.push(ResourceUse::Texture(*texture_id));
                            if let Some((_, usage)) = binding_usages
                                .iter()
                                .find(|(binding, _)| *binding == entry.binding)
                            {
                                usage_scope.add(
                                    Subresource::Texture {
                                        texture: *texture_id,
                                        aspect: "all",
                                    },
                                    *usage,
                                );
                            }
                            if expects_external_texture {
                                if let Some(message) = external_texture_validation_message(&view) {
                                    validation_message = Some(message);
                                    break;
                                }
                                let index = external_textures.len();
                                external_textures.push(create_external_texture(&device, &view));
                                resources.push(OwnedBindingResource::ExternalTexture(index));
                            } else {
                                resources.push(OwnedBindingResource::TextureView(view));
                            }
                        }
                        _ => {
                            validation_message =
                                Some(String::from("bind group texture is invalid"));
                            break;
                        }
                    }
                }
            }
        }
        if let Some(message) = validation_message {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message,
                },
            );
            client.objects.insert(group_id, Resource::Invalid);
            return;
        }
        let entries: Vec<wgpu::BindGroupEntry<'_>> = descriptor
            .entries
            .iter()
            .zip(resources.iter())
            .map(|(entry, resource)| wgpu::BindGroupEntry {
                binding: entry.binding,
                resource: match resource {
                    OwnedBindingResource::Buffer(buffer, offset, size) => {
                        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer,
                            offset: *offset,
                            size: *size,
                        })
                    }
                    OwnedBindingResource::Sampler(sampler) => {
                        wgpu::BindingResource::Sampler(sampler)
                    }
                    OwnedBindingResource::TextureView(view) => {
                        wgpu::BindingResource::TextureView(&view.view)
                    }
                    OwnedBindingResource::ExternalTexture(index) => {
                        wgpu::BindingResource::ExternalTexture(&external_textures[*index])
                    }
                },
            })
            .collect();
        // Step 3: Let bindGroup.[[layout]] = descriptor.layout.
        // Step 4: Let bindGroup.[[entries]] = descriptor.entries.
        // Step 5: Let bindGroup.[[usedResources]] = {}.
        // Step 6: For each GPUBindGroupEntry bindingDescriptor in descriptor.entries: ...
        // Note: the layout, entries and external textures are held by the wgpu
        // bind group; [[prevalidatedSize]] is not modeled.
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(descriptor.label.as_str()),
            layout: &layout,
            entries: &entries,
        });
        client.objects.insert(
            group_id,
            Resource::BindGroup(group, external_textures, used_resources, usage_scope),
        );
    });
    let mut args = vec![
        trace::trace_id(client.client, group_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("bindGroup"),
    ];
    args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", args);
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createsampler>
/// Device timeline steps:
pub(super) fn handle_create_sampler(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    sampler_id: ObjectId,
    descriptor: SamplerDescriptor<String>,
) {
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(sampler_id, Resource::Invalid);
            return;
        };
        // Step 1: If any of the following conditions are unsatisfied generate a validation error, invalidate s and return.
        // Step 2: Set s.[[descriptor]] to descriptor.
        // Step 3: Set s.[[isComparison]] to false if the compare attribute of s.[[descriptor]] is null or undefined. Otherwise, set it to true.
        // Step 4: Set s.[[isFiltering]] to false if none of minFilter, magFilter, or mipmapFilter has the value of "linear". Otherwise, set it to true.
        // Note: the step 1 checks are left to wgpu's sampler validation (errors
        // surface through the device error handler); the sampler descriptor is
        // held by the wgpu sampler and isComparison/isFiltering are not modeled.
        let device = state.borrow().device.clone();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(descriptor.label.as_str()),
            address_mode_u: descriptor.address_mode_u,
            address_mode_v: descriptor.address_mode_v,
            address_mode_w: descriptor.address_mode_w,
            mag_filter: descriptor.mag_filter,
            min_filter: descriptor.min_filter,
            mipmap_filter: descriptor.mipmap_filter,
            lod_min_clamp: descriptor.lod_min_clamp,
            lod_max_clamp: descriptor.lod_max_clamp,
            compare: descriptor.compare,
            anisotropy_clamp: descriptor.anisotropy_clamp,
            border_color: None,
        });
        client.objects.insert(
            sampler_id,
            Resource::Sampler(SamplerResource {
                device: device_id,
                sampler,
            }),
        );
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, sampler_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("sampler"),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbindgrouplayout>
/// Device timeline steps:
pub(super) fn handle_create_bind_group_layout(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    layout_id: ObjectId,
    descriptor: BindGroupLayoutDescriptor,
) {
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        };
        // Step 1: If any of the following conditions are unsatisfied generate a validation error, invalidate layout and return.
        // Note: this handler checks that each entry provides exactly one binding
        // type; the remaining step 1 checks are validated by
        // wgpu::Device::create_bind_group_layout and surface through the device
        // error handler.
        if descriptor
            .entries
            .iter()
            .any(|entry| entry.binding_type_count != 1)
        {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from(
                        "exactly one of buffer, sampler, texture, storageTexture, or externalTexture must be specified",
                    ),
                },
            );
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        }
        let features = state.borrow().webgpu_features;
        for entry in &descriptor.entries {
            if let BindingType::StorageTexture { access, format, .. } = entry.entry.ty {
                let format_features = format.guaranteed_format_features(features);
                let supported = format_features
                    .allowed_usages
                    .contains(TextureUsages::STORAGE_BINDING)
                    && match access {
                        wgpu::StorageTextureAccess::WriteOnly => format_features
                            .flags
                            .contains(TextureFormatFeatureFlags::STORAGE_WRITE_ONLY),
                        wgpu::StorageTextureAccess::ReadOnly => format_features
                            .flags
                            .contains(TextureFormatFeatureFlags::STORAGE_READ_ONLY),
                        wgpu::StorageTextureAccess::ReadWrite => format_features
                            .flags
                            .contains(TextureFormatFeatureFlags::STORAGE_READ_WRITE),
                        _ => false,
                    };
                if !supported {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from(
                                "storage texture format does not support the requested access",
                            ),
                        },
                    );
                    client.objects.insert(layout_id, Resource::Invalid);
                    return;
                }
            }
        }
        let entries: Vec<BindGroupLayoutEntry> =
            descriptor.entries.iter().map(|entry| entry.entry).collect();
        let bindings = entries.iter().map(|entry| entry.binding).collect();
        let external_texture_bindings = entries
            .iter()
            .filter(|entry| matches!(entry.ty, BindingType::ExternalTexture))
            .map(|entry| entry.binding)
            .collect();
        let binding_usages = entries
            .iter()
            .filter_map(|entry| binding_entry_usage(entry).map(|usage| (entry.binding, usage)))
            .collect();
        let device = state.borrow().device.clone();
        // Step 2: Set layout.[[descriptor]] to descriptor.
        // Step 3: Set layout.[[dynamicOffsetCount]] to the number of entries in descriptor where buffer is provided and buffer.hasDynamicOffset is true.
        // Step 4: Set layout.[[exclusivePipeline]] to null.
        // Step 5: For each GPUBindGroupLayoutEntry entry in descriptor.entries: Insert entry into layout.[[entryMap]] with the key of entry.binding.
        // Note: the wgpu layout holds the descriptor and entries; external texture
        // binding ids are tracked separately.
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(descriptor.label.as_str()),
            entries: &entries,
        });
        client.objects.insert(
            layout_id,
            Resource::BindGroupLayout(BindGroupLayoutResource {
                device: device_id,
                layout,
                bindings,
                external_texture_bindings,
                binding_usages,
            }),
        );
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, layout_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("bindGroupLayout"),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createpipelinelayout>
/// Device timeline steps:
pub(super) fn handle_create_pipeline_layout(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    layout_id: ObjectId,
    descriptor: PipelineLayoutDescriptor,
) {
    let dependencies: Vec<ObjectId> = descriptor
        .bind_group_layouts
        .iter()
        .flatten()
        .copied()
        .collect();
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        };
        // Step 1: Let limits be this.[[device]].[[limits]].
        // Step 2: Let bindGroupLayouts be a list of null GPUBindGroupLayouts with size equal to limits.maxBindGroups.
        // Step 5: If any of the following conditions are unsatisfied generate a validation error, invalidate pl and return.
        // Note: this handler checks the bindGroupLayouts size, layout validity and
        // immediateSize; the binding-slot and exclusivePipeline requirements of
        // step 5 are left to wgpu's pipeline-layout validation.
        let max_bind_groups = state.borrow().webgpu_limits.max_bind_groups as usize;
        let max_immediate_size = state.borrow().webgpu_limits.max_immediate_size;
        if !descriptor.immediate_size.is_multiple_of(4)
            || descriptor.immediate_size > max_immediate_size
        {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("pipeline layout immediateSize is invalid"),
                },
            );
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        }
        if descriptor.bind_group_layouts.len() > max_bind_groups {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("too many bind group layouts in pipeline layout"),
                },
            );
            client.objects.insert(layout_id, Resource::Invalid);
            return;
        }
        let mut layouts = Vec::with_capacity(descriptor.bind_group_layouts.len());
        for layout in &descriptor.bind_group_layouts {
            let Some(layout) = layout else {
                layouts.push(None);
                continue;
            };
            match client.objects.get(layout) {
                Some(Resource::BindGroupLayout(layout)) if layout.device == device_id => {
                    layouts.push(Some(layout.layout.clone()));
                }
                _ => {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: String::from("pipeline layout bind group layout is invalid"),
                        },
                    );
                    client.objects.insert(layout_id, Resource::Invalid);
                    return;
                }
            }
        }
        let device = state.borrow().device.clone();
        let layout_refs: Vec<Option<&wgpu::BindGroupLayout>> =
            layouts.iter().map(|layout| layout.as_ref()).collect();
        // Step 3: For each bindGroupLayout at index i in descriptor.bindGroupLayouts: If bindGroupLayout is not null and bindGroupLayout.[[descriptor]].entries is not empty: Set bindGroupLayouts[i] to bindGroupLayout.
        // Step 4: Let allEntries be the result of concatenating bgl.[[descriptor]].entries for all non-null bgl in bindGroupLayouts.
        // Step 6: Set the pl.[[bindGroupLayouts]] to bindGroupLayouts.
        // Step 7: Set the pl.[[immediateSize]] to descriptor.immediateSize.
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(descriptor.label.as_str()),
            bind_group_layouts: &layout_refs,
            immediate_size: descriptor.immediate_size,
        });
        client.objects.insert(
            layout_id,
            Resource::PipelineLayout(PipelineLayoutResource {
                device: device_id,
                layout,
                bind_group_layouts: descriptor.bind_group_layouts,
                immediate_size: descriptor.immediate_size,
            }),
        );
    });
    let mut args = vec![
        trace::trace_id(client.client, layout_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("pipelineLayout"),
    ];
    args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", args);
}

/// <https://www.w3.org/TR/webgpu/#dom-gputexturedescriptor-viewformats>
pub(super) fn texture_view_format_compatible(
    format: TextureFormat,
    view_format: TextureFormat,
) -> bool {
    // Two GPUTextureFormats format and viewFormat are texture view format compatible on a given device if:
    // Step 1: format equals viewFormat, or
    if format == view_format {
        return true;
    }
    // Step 2: format and viewFormat differ only in whether they are srgb formats (have the -srgb suffix) and device.[[features]] contains "core-features-and-limits".
    // Note: formal-web devices expose "core-features-and-limits".
    matches!(
        (format, view_format),
        (TextureFormat::Rgba8Unorm, TextureFormat::Rgba8UnormSrgb)
            | (TextureFormat::Rgba8UnormSrgb, TextureFormat::Rgba8Unorm)
            | (TextureFormat::Bgra8Unorm, TextureFormat::Bgra8UnormSrgb)
            | (TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm)
    )
}

/// <https://www.w3.org/TR/webgpu/#plain-color-formats>
pub(super) fn texture_format_is_color_renderable(format: TextureFormat) -> bool {
    format.target_pixel_byte_cost().is_some()
        && !matches!(
            format,
            TextureFormat::R8Snorm | TextureFormat::Rg8Snorm | TextureFormat::Rgba8Snorm
        )
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-calculating-color-attachment-bytes-per-sample>
pub(super) fn color_attachment_bytes_per_sample(formats: &[Option<TextureFormat>]) -> u32 {
    // Step 1: Let total be 0.
    let mut total = 0u32;
    // Step 2: For each non-null format in formats
    for format in formats.iter().flatten() {
        // Step 2.1: Assert: format is a color renderable format.
        let Some(byte_cost) = format.target_pixel_byte_cost() else {
            continue;
        };
        let alignment = format.target_component_alignment().unwrap_or(1);
        // Step 2.2: Let renderTargetPixelByteCost be the render target pixel byte cost of format.
        // Step 2.3: Let renderTargetComponentAlignment be the render target component alignment of format.
        // Step 2.4: Round total up to the smallest multiple of renderTargetComponentAlignment greater than or equal to total.
        total = total.div_ceil(alignment) * alignment;
        // Step 2.5: Add renderTargetPixelByteCost to total.
        total = total.saturating_add(byte_cost);
    }
    // Step 3: Return total.
    total
}

struct PreparedRenderPipeline {
    pipeline: wgpu::RenderPipeline,
    immediate_slots_used: naga::valid::ImmediateSlots,
    immediate_size: u32,
}

fn alpha_to_coverage_format_has_alpha(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
            | TextureFormat::Rgb10a2Unorm
            | TextureFormat::Rgb10a2Uint
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba16Sint
            | TextureFormat::Rgba16Float
            | TextureFormat::Rgba32Uint
            | TextureFormat::Rgba32Sint
            | TextureFormat::Rgba32Float
    )
}

fn derived_bind_group_count(reflections: &[&shader_validation::PipelineReflection]) -> usize {
    reflections
        .iter()
        .flat_map(|reflection| reflection.resources.iter())
        .map(|resource| resource.group as usize + 1)
        .max()
        .unwrap_or(0)
}

fn build_render_pipeline(
    client: &ContentTimeline,
    state: &Rc<RefCell<DeviceState>>,
    device_id: ObjectId,
    descriptor: &RenderPipelineDescriptor,
) -> Result<PreparedRenderPipeline, GpuErrorData> {
    let validation_error = |message: String| GpuErrorData {
        kind: GpuErrorKind::Validation,
        message,
    };
    let (device, limits, features) = {
        let state = state.borrow();
        (
            state.device.clone(),
            state.webgpu_limits.clone(),
            state.webgpu_features,
        )
    };
    if let Some(fragment) = &descriptor.fragment {
        for target in fragment.targets.iter().flatten() {
            let required = target.format.required_features();
            if !required.is_empty() && !features.contains(required) {
                return Err(validation_error(format!(
                    "fragment target format {:?} requires an unsupported feature",
                    target.format
                )));
            }
        }
    }
    if let Some(depth_stencil) = &descriptor.depth_stencil {
        let required = depth_stencil.format.required_features();
        if !required.is_empty() && !features.contains(required) {
            return Err(validation_error(format!(
                "depth stencil format {:?} requires an unsupported feature",
                depth_stencil.format
            )));
        }
    }
    if descriptor.vertex.buffers.len() as u32 > limits.max_vertex_buffers {
        return Err(validation_error(String::from(
            "vertex state exceeds maxVertexBuffers",
        )));
    }
    if descriptor.multisample.count != 1 && descriptor.multisample.count != 4 {
        return Err(validation_error(String::from(
            "multisample.count must be 1 or 4",
        )));
    }
    if let Some(fragment) = &descriptor.fragment {
        let non_null_targets = fragment
            .targets
            .iter()
            .filter(|target| target.is_some())
            .count() as u32;
        if non_null_targets > limits.max_color_attachments {
            return Err(validation_error(String::from(
                "fragment state exceeds maxColorAttachments",
            )));
        }
        let formats: Vec<Option<TextureFormat>> = fragment
            .targets
            .iter()
            .map(|target| target.as_ref().map(|target| target.format))
            .collect();
        if color_attachment_bytes_per_sample(&formats)
            > limits.max_color_attachment_bytes_per_sample
        {
            return Err(validation_error(String::from(
                "fragment state exceeds maxColorAttachmentBytesPerSample",
            )));
        }
    }
    if descriptor.multisample.alpha_to_coverage_enabled {
        if descriptor.multisample.count <= 1 {
            return Err(validation_error(String::from(
                "alphaToCoverage requires multisample.count greater than 1",
            )));
        }
        let has_first_target = descriptor
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.targets.first())
            .is_some_and(Option::is_some);
        if !has_first_target {
            return Err(validation_error(String::from(
                "alphaToCoverage requires a fragment stage with a first color target",
            )));
        }
        if let Some(format) = descriptor
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.targets.first())
            .and_then(|target| target.as_ref())
            .map(|target| target.format)
        {
            let blendable = format
                .guaranteed_format_features(features)
                .flags
                .contains(TextureFormatFeatureFlags::BLENDABLE);
            if !blendable || !alpha_to_coverage_format_has_alpha(format) {
                return Err(validation_error(String::from(
                    "alphaToCoverage requires a blendable first target format with alpha",
                )));
            }
        }
    }

    let vertex_parsed = parsed_shader_module(client, descriptor.vertex.module, device_id)
        .map_err(validation_error)?;
    let vertex_module = wgpu_shader_module(client, descriptor.vertex.module, device_id)
        .map_err(validation_error)?;
    let vertex_reflection = shader_validation::reflect_entry_point(
        &vertex_parsed,
        naga::ShaderStage::Vertex,
        descriptor.vertex.entry_point.as_deref(),
        &descriptor.vertex.constants,
    )
    .map_err(validation_error)?;

    let fragment_parsed = match &descriptor.fragment {
        Some(fragment) => Some(
            parsed_shader_module(client, fragment.module, device_id).map_err(validation_error)?,
        ),
        None => None,
    };
    let fragment_module = match &descriptor.fragment {
        Some(fragment) => {
            Some(wgpu_shader_module(client, fragment.module, device_id).map_err(validation_error)?)
        }
        None => None,
    };
    let fragment_reflection = match (&descriptor.fragment, &fragment_parsed) {
        (Some(fragment), Some(parsed)) => Some(
            shader_validation::reflect_entry_point(
                parsed,
                naga::ShaderStage::Fragment,
                fragment.entry_point.as_deref(),
                &fragment.constants,
            )
            .map_err(validation_error)?,
        ),
        _ => None,
    };

    let layout =
        resolve_pipeline_layout(client, device_id, descriptor.layout).map_err(validation_error)?;
    let mut reflections = vec![&vertex_reflection];
    if let Some(fragment_reflection) = &fragment_reflection {
        reflections.push(fragment_reflection);
    }
    let reflection_layout = layout_reflection(&layout);
    shader_validation::validate_shader_bindings(
        &reflections,
        reflection_layout.as_ref(),
        limits.max_bind_groups,
    )
    .map_err(validation_error)?;
    shader_validation::validate_storage_texture_access(&reflections, features)
        .map_err(validation_error)?;

    let vertex_buffer_count = descriptor
        .vertex
        .buffers
        .iter()
        .rposition(|buffer| buffer.is_some())
        .map_or(0, |index| index + 1) as u32;
    let bind_group_count = match descriptor.layout {
        Some(_) => layout.bind_group_count as u32,
        None => derived_bind_group_count(&reflections) as u32,
    };
    if bind_group_count + vertex_buffer_count > limits.max_bind_groups_plus_vertex_buffers {
        return Err(validation_error(String::from(
            "bind groups plus vertex buffers exceed maxBindGroupsPlusVertexBuffers",
        )));
    }

    if let (Some(fragment), Some(fragment_reflection)) =
        (&descriptor.fragment, &fragment_reflection)
    {
        shader_validation::validate_fragment_outputs(
            fragment_reflection,
            &fragment.targets,
            limits.max_color_attachments,
            features,
        )
        .map_err(validation_error)?;
        if descriptor.multisample.alpha_to_coverage_enabled
            && fragment_reflection.has_builtin_output(naga::BuiltIn::SampleMask)
        {
            return Err(validation_error(String::from(
                "alphaToCoverage cannot be used with a sample_mask shader output",
            )));
        }
        if fragment_reflection.has_builtin_output(naga::BuiltIn::FragDepth)
            && !descriptor
                .depth_stencil
                .as_ref()
                .is_some_and(|depth_stencil| depth_stencil.format.has_depth_aspect())
        {
            return Err(validation_error(String::from(
                "frag_depth output requires a depthStencil format with a depth aspect",
            )));
        }
        shader_validation::validate_inter_stage(&vertex_reflection, fragment_reflection, &limits)
            .map_err(validation_error)?;
    }

    let layout_for_wgpu = layout.layout.clone();
    let vertex_buffers: Vec<Option<wgpu::VertexBufferLayout<'_>>> = descriptor
        .vertex
        .buffers
        .iter()
        .map(|buffer| {
            buffer.as_ref().map(|buffer| wgpu::VertexBufferLayout {
                array_stride: buffer.array_stride,
                step_mode: buffer.step_mode,
                attributes: &buffer.attributes,
            })
        })
        .collect();
    let vertex_constants: Vec<(&str, f64)> = descriptor
        .vertex
        .constants
        .iter()
        .map(|(name, value)| (name.as_str(), *value))
        .collect();
    let fragment_constants: Vec<(&str, f64)> = descriptor
        .fragment
        .as_ref()
        .map(|fragment| {
            fragment
                .constants
                .iter()
                .map(|(name, value)| (name.as_str(), *value))
                .collect()
        })
        .unwrap_or_default();
    let fragment_state = descriptor
        .fragment
        .as_ref()
        .map(|fragment| wgpu::FragmentState {
            module: fragment_module.as_ref().expect("validated fragment module"),
            entry_point: fragment.entry_point.as_deref(),
            compilation_options: PipelineCompilationOptions {
                constants: &fragment_constants,
                zero_initialize_workgroup_memory: true,
            },
            targets: &fragment.targets,
        });
    let wgpu_pipeline_descriptor = wgpu::RenderPipelineDescriptor {
        label: Some(descriptor.label.as_str()),
        layout: layout_for_wgpu.as_ref(),
        vertex: wgpu::VertexState {
            module: &vertex_module,
            entry_point: descriptor.vertex.entry_point.as_deref(),
            compilation_options: PipelineCompilationOptions {
                constants: &vertex_constants,
                zero_initialize_workgroup_memory: true,
            },
            buffers: &vertex_buffers,
        },
        primitive: descriptor.primitive,
        depth_stencil: descriptor.depth_stencil.clone(),
        multisample: descriptor.multisample,
        fragment: fragment_state,
        multiview_mask: None,
        cache: None,
    };
    let has_snorm_10_10_10_2 = descriptor
        .vertex
        .buffers
        .iter()
        .flatten()
        .any(|buffer| !buffer.snorm_10_10_10_2_locations.is_empty());
    let pipeline = if has_snorm_10_10_10_2 {
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_render_pipeline(&wgpu_pipeline_descriptor);
        if let Some(error) = pollster::block_on(guard.pop()) {
            return Err(describe_wgpu_error(error));
        }
        drop(pipeline);
        return Err(validation_error(String::from(
            "snorm10-10-10-2 vertex format is not supported by the backend",
        )));
    } else {
        device.create_render_pipeline(&wgpu_pipeline_descriptor)
    };
    let immediate_slots_used = reflections.iter().fold(
        naga::valid::ImmediateSlots::default(),
        |used, reflection| used | reflection.immediate_slots_used,
    );
    let immediate_size = layout.immediate_size.unwrap_or_else(|| {
        reflections
            .iter()
            .map(|reflection| round_up_4(reflection.immediate_required_size))
            .max()
            .unwrap_or(0)
    });
    Ok(PreparedRenderPipeline {
        pipeline,
        immediate_slots_used,
        immediate_size,
    })
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipeline>
/// Device timeline steps:
pub(super) fn handle_create_render_pipeline(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    descriptor: Box<RenderPipelineDescriptor>,
) {
    let dependencies: Vec<ObjectId> = descriptor
        .layout
        .iter()
        .copied()
        .chain([descriptor.vertex.module])
        .chain(descriptor.fragment.as_ref().map(|fragment| fragment.module))
        .collect();
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(pipeline_id, Resource::Invalid);
            return;
        };
        // Step 1: Let layout be a new default pipeline layout for pipeline if descriptor.layout is "auto", and descriptor.layout otherwise.
        // Step 2: All of the requirements in the following steps must be met. If any are unmet, generate a validation error, invalidate pipeline, and return.
        // Note: step 2.4 (maxBindGroupsPlusVertexBuffers) and the shader
        // validation rules run in build_render_pipeline before wgpu creation.
        let prepared = match build_render_pipeline(client, &state, device_id, &descriptor) {
            Ok(prepared) => prepared,
            Err(error) => {
                dispatch_one_error(client, device_id, &state, error);
                client.objects.insert(pipeline_id, Resource::Invalid);
                return;
            }
        };
        // Step 3: If any pipeline-creation uncategorized errors result from the implementation of pipeline creation, generate an internal error, invalidate pipeline and return.
        // Step 4: Set pipeline.[[descriptor]] to descriptor.
        // Step 5: Set pipeline.[[writesDepth]] to false.
        // Step 6: Set pipeline.[[writesStencil]] to false.
        // Step 7: Let depthStencil be descriptor.depthStencil.
        // Step 8: If depthStencil is not null: ... Set pipeline.[[writesDepth]] ... Set pipeline.[[writesStencil]] ...
        // Step 9: Set pipeline.[[layout]] to layout.
        // Note: writesDepth, writesStencil and [[descriptor]] are held by the wgpu
        // pipeline.
        let vertex_buffers = descriptor.vertex.buffers.clone();
        client.objects.insert(
            pipeline_id,
            Resource::RenderPipeline(RenderPipelineResource {
                pipeline: prepared.pipeline,
                vertex_buffers,
                immediate_slots_used: prepared.immediate_slots_used,
                immediate_size: prepared.immediate_size,
            }),
        );
    });
    let mut args = vec![
        trace::trace_id(client.client, pipeline_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("renderPipeline"),
    ];
    args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", args);
}

/// <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
/// Device timeline steps:
pub(super) fn handle_create_render_pipeline_async(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    pipeline_id: ObjectId,
    request: RequestId,
    descriptor: Box<RenderPipelineDescriptor>,
) {
    let Some(state) = device_state(client, device_id) else {
        client.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::RenderPipeline {
                request,
                result: RenderPipelineResult::Lost,
            },
        );
        client.objects.insert(pipeline_id, Resource::Invalid);
        return;
    };
    // Step 1: Let pipeline be a new GPURenderPipeline created as if this.createRenderPipeline() was called with descriptor, except capturing any errors as error, rather than dispatching them to the device.
    let dependencies: Vec<ObjectId> = descriptor
        .layout
        .into_iter()
        .chain([descriptor.vertex.module])
        .chain(descriptor.fragment.as_ref().map(|fragment| fragment.module))
        .collect();
    let creation = if state.borrow().lost {
        Err(RenderPipelineResult::Lost)
    } else {
        match build_render_pipeline(client, &state, device_id, &descriptor) {
            Ok(prepared) => {
                let errors = drain_wgpu_errors(&state);
                match errors.into_iter().next() {
                    Some(first) => Err(RenderPipelineResult::ValidationError(describe_wgpu_error(
                        first,
                    ))),
                    None => Ok(prepared),
                }
            }
            Err(error) => Err(RenderPipelineResult::ValidationError(error)),
        }
    };
    let (resource, result) = match creation {
        Ok(prepared) => (
            Resource::RenderPipeline(RenderPipelineResource {
                pipeline: prepared.pipeline,
                vertex_buffers: descriptor.vertex.buffers.clone(),
                immediate_slots_used: prepared.immediate_slots_used,
                immediate_size: prepared.immediate_size,
            }),
            RenderPipelineResult::Created,
        ),
        Err(result) => (Resource::Invalid, result),
    };
    // Step 2: Let event occur upon the (successful or unsuccessful) completion of pipeline creation for pipeline.
    // Step 3: Listen for timeline event event on this.[[device]], handled by the subsequent steps on the device timeline of this.
    // Note: wgpu pipeline creation completes synchronously on this device
    // timeline, so the event is already complete and the subsequent device
    // timeline steps run now.
    client.objects.insert(pipeline_id, resource);
    // Step 1: If pipeline is valid or this is lost:
    // Step 1.1: Issue the following steps on contentTimeline:
    // Step 1.1.1: Resolve promise with pipeline.
    // Step 1.2: Return.
    // Step 2: If pipeline is invalid and error is an internal error, issue the following steps on contentTimeline, and return.
    // Step 2.1: Reject promise with a GPUPipelineError with reason "internal".
    // Step 3: If pipeline is invalid and error is a validation error, issue the following steps on contentTimeline, and return.
    // Step 3.1: Reject promise with a GPUPipelineError with reason "validation".
    // Note: content selects the promise outcome from the result; Lost resolves
    // with the pipeline object and ValidationError carries the error kind that
    // selects the GPUPipelineError reason.
    let errored = matches!(&result, RenderPipelineResult::ValidationError(_));
    let outcome = match &result {
        RenderPipelineResult::Created => "created",
        RenderPipelineResult::Lost => "lost",
        RenderPipelineResult::ValidationError(error) => {
            if error.kind == GpuErrorKind::Validation {
                "validation-error"
            } else {
                "internal-error"
            }
        }
    };
    let mut create_args = vec![
        trace::trace_id(client.client, pipeline_id),
        trace::trace_id(client.client, device_id),
        String::from(if errored { "errored" } else { "ok" }),
        String::from("renderPipeline"),
    ];
    create_args.extend(
        dependencies
            .iter()
            .map(|id| trace::trace_id(client.client, *id)),
    );
    trace_event(client, "Create", create_args);
    trace_event(
        client,
        "PipelineComplete",
        vec![
            trace::request_id(client.client, request),
            trace::trace_id(client.client, device_id),
            String::from(outcome),
        ],
    );
    if errored {
        client.record_operation_error(device_id);
    }
    client.queue_global_task_for_gpudevice(
        device_id,
        ContentTimelineSteps::RenderPipeline { request, result },
    );
}
