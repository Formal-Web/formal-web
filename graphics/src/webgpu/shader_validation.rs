//! <https://www.w3.org/TR/webgpu/#shader-modules>

use naga::valid::{ModuleInfo, ValidationFlags, Validator};
use naga::{
    AddressSpace, Binding, BuiltIn, Interpolation, Sampling, ScalarKind, ShaderStage, TypeInner,
};
use wgpu::naga;

/// The parsed and validated naga module for a shader module's WGSL source.
pub(crate) struct ParsedShaderModule {
    pub(crate) module: naga::Module,
    pub(crate) info: ModuleInfo,
}

/// A value type used by an inter-stage or fragment output location.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IoValueType {
    pub(crate) scalar_kind: ScalarKind,
    pub(crate) scalar_width: u8,
    pub(crate) components: u8,
}

/// Reflection for a shader stage output at a user-defined location.
#[derive(Clone, Debug)]
pub(crate) struct IoLocationInfo {
    pub(crate) location: u32,
    pub(crate) ty: IoValueType,
    pub(crate) interpolation: Interpolation,
    pub(crate) sampling: Sampling,
    pub(crate) blend_src: Option<u32>,
}

/// Reflection for a statically used global binding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ResourceInfo {
    pub(crate) group: u32,
    pub(crate) binding: u32,
    pub(crate) storage_texture: Option<(wgpu_types::TextureFormat, naga::StorageAccess)>,
}

/// Reflection for one entry point after pipeline-constant resolution.
#[derive(Clone, Debug)]
pub(crate) struct PipelineReflection {
    pub(crate) resources: Vec<ResourceInfo>,
    pub(crate) inputs: Vec<IoLocationInfo>,
    pub(crate) outputs: Vec<IoLocationInfo>,
    pub(crate) output_builtins: Vec<BuiltIn>,
    pub(crate) workgroup_size: [u32; 3],
    pub(crate) workgroup_storage_bytes: u32,
    pub(crate) immediate_slots_used: naga::valid::ImmediateSlots,
    pub(crate) immediate_required_size: u32,
}

impl PipelineReflection {
    pub(crate) fn output_at_location(&self, location: u32) -> Option<&IoLocationInfo> {
        self.outputs
            .iter()
            .find(|output| output.location == location)
    }

    pub(crate) fn has_builtin_output(&self, builtin: BuiltIn) -> bool {
        self.output_builtins.contains(&builtin)
    }
}

/// The reflected layout information needed to validate shader bindings.
pub(crate) struct LayoutReflection<'a> {
    /// For each bind group layout slot, the binding indices it contains, or
    /// `None` for a null layout.
    pub(crate) bind_group_layouts: &'a [Option<Vec<u32>>],
    pub(crate) immediate_size: u32,
}

pub(crate) fn parse_shader_module(
    source: &str,
    features: wgpu::Features,
    downlevel: wgpu::DownlevelFlags,
) -> Result<ParsedShaderModule, String> {
    let capabilities = wgpu_naga_bridge::features_to_naga_capabilities(features, downlevel);
    let mut frontend = naga::front::wgsl::Frontend::new_with_options(naga::front::wgsl::Options {
        parse_doc_comments: false,
        capabilities,
    });
    let mut module = frontend
        .parse(source)
        .map_err(|error| error.emit_to_string(source))?;
    normalize_io_bindings(&mut module);
    let mut validator = Validator::new(ValidationFlags::all(), capabilities);
    let info = validator
        .validate(&module)
        .map_err(|error| error.to_string())?;
    Ok(ParsedShaderModule { module, info })
}

fn normalize_binding(binding: &mut Binding) {
    let Binding::Location {
        interpolation,
        sampling,
        ..
    } = binding
    else {
        return;
    };
    if sampling.is_some() {
        return;
    }
    match interpolation {
        Some(Interpolation::Perspective | Interpolation::Linear) => {
            *sampling = Some(Sampling::Center)
        }
        Some(Interpolation::Flat) => *sampling = Some(Sampling::Either),
        _ => {}
    }
}

fn normalize_type_inner(inner: &mut TypeInner) {
    if let TypeInner::Struct { members, .. } = inner {
        for member in members {
            if let Some(binding) = &mut member.binding {
                normalize_binding(binding);
            }
        }
    }
}

fn normalize_io_bindings(module: &mut naga::Module) {
    let old_types = std::mem::take(&mut module.types);
    let mut new_types = naga::UniqueArena::new();
    for (handle, ty) in old_types.iter() {
        let mut ty = ty.clone();
        normalize_type_inner(&mut ty.inner);
        let span = old_types.get_span(handle);
        let inserted = new_types.insert(ty.clone(), span);
        if inserted != handle {
            // Normalization collapsed two formerly distinct types. Give this
            // type a unique name so the handle order stays stable.
            let base = ty.name.clone().unwrap_or_default();
            let mut suffix = 0u32;
            loop {
                let mut renamed = ty.clone();
                renamed.name = Some(format!(
                    "{base}__formal_web_type_{}_{}",
                    handle.index(),
                    suffix
                ));
                let candidate = new_types.insert(renamed, span);
                if candidate == handle {
                    break;
                }
                suffix += 1;
            }
        }
    }
    module.types = new_types;
    for entry_point in &mut module.entry_points {
        for argument in &mut entry_point.function.arguments {
            if let Some(binding) = &mut argument.binding {
                normalize_binding(binding);
            }
        }
        if let Some(result) = &mut entry_point.function.result
            && let Some(binding) = &mut result.binding
        {
            normalize_binding(binding);
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-get-the-entry-point>
fn get_the_entry_point(
    module: &naga::Module,
    stage: ShaderStage,
    requested: Option<&str>,
) -> Option<String> {
    // Step 1: If descriptor.entryPoint is provided:
    if let Some(name) = requested {
        // Step 1.1: If descriptor.module contains an entry point whose name equals descriptor.entryPoint, and whose shader stage equals stage, return that entry point. Otherwise, return null.
        return module
            .entry_points
            .iter()
            .find(|entry_point| entry_point.stage == stage && entry_point.name == name)
            .map(|entry_point| entry_point.name.clone());
    }
    // Step 1.2: If there is exactly one entry point in descriptor.module whose shader stage equals stage, return it. Otherwise, return null.
    let mut matching = module
        .entry_points
        .iter()
        .filter(|entry_point| entry_point.stage == stage);
    let first = matching.next()?;
    if matching.next().is_some() {
        return None;
    }
    Some(first.name.clone())
}

fn value_type(inner: &TypeInner) -> Option<IoValueType> {
    match *inner {
        TypeInner::Scalar(scalar) => Some(IoValueType {
            scalar_kind: scalar.kind,
            scalar_width: scalar.width,
            components: 1,
        }),
        TypeInner::Vector { size, scalar } => Some(IoValueType {
            scalar_kind: scalar.kind,
            scalar_width: scalar.width,
            components: size as u8,
        }),
        _ => None,
    }
}

fn record_location(binding: &Binding, ty: &TypeInner, locations: &mut Vec<IoLocationInfo>) {
    let Binding::Location {
        location,
        interpolation,
        sampling,
        blend_src,
        ..
    } = *binding
    else {
        return;
    };
    let Some(ty) = value_type(ty) else {
        return;
    };
    let interpolation = interpolation.unwrap_or(if ty.scalar_kind == ScalarKind::Float {
        Interpolation::Perspective
    } else {
        Interpolation::Flat
    });
    let sampling = sampling.unwrap_or(match interpolation {
        Interpolation::Flat => Sampling::Either,
        _ => Sampling::Center,
    });
    locations.push(IoLocationInfo {
        location,
        ty,
        interpolation,
        sampling,
        blend_src,
    });
}

fn collect_binding(
    binding: &Option<Binding>,
    ty_handle: naga::Handle<naga::Type>,
    module: &naga::Module,
    locations: &mut Vec<IoLocationInfo>,
    builtins: &mut Vec<BuiltIn>,
) {
    match binding {
        Some(Binding::Location { .. }) => {
            record_location(
                binding.as_ref().unwrap(),
                &module.types[ty_handle].inner,
                locations,
            );
        }
        Some(Binding::BuiltIn(builtin)) => builtins.push(*builtin),
        None => {
            if let TypeInner::Struct { members, .. } = &module.types[ty_handle].inner {
                for member in members {
                    match &member.binding {
                        Some(Binding::Location { .. }) => {
                            record_location(
                                member.binding.as_ref().unwrap(),
                                &module.types[member.ty].inner,
                                locations,
                            );
                        }
                        Some(Binding::BuiltIn(builtin)) => builtins.push(*builtin),
                        None => {}
                    }
                }
            }
        }
    }
}

pub(crate) fn reflect_entry_point(
    parsed: &ParsedShaderModule,
    stage: ShaderStage,
    requested_entry_point: Option<&str>,
    constants: &[(String, f64)],
) -> Result<PipelineReflection, String> {
    let name = get_the_entry_point(&parsed.module, stage, requested_entry_point)
        .ok_or_else(|| String::from("entry point was not found"))?;
    let pipeline_constants: naga::back::PipelineConstants = constants.iter().cloned().collect();
    let (resolved_module, resolved_info) = naga::back::pipeline_constants::process_overrides(
        &parsed.module,
        &parsed.info,
        Some((stage, &name)),
        &pipeline_constants,
    )
    .map_err(|error| error.to_string())?;
    let module = resolved_module.as_ref();
    let info = resolved_info.as_ref();
    let entry_index = module
        .entry_points
        .iter()
        .position(|entry_point| entry_point.stage == stage && entry_point.name == name)
        .ok_or_else(|| String::from("entry point was removed while resolving overrides"))?;
    let entry_point = &module.entry_points[entry_index];
    let function_info = info.get_entry_point(entry_index);
    let gctx = module.to_ctx();

    let mut resources = Vec::new();
    let mut workgroup_storage_bytes: u64 = 0;
    let mut immediate_required_size: u32 = 0;
    let mut immediate_slots_used = naga::valid::ImmediateSlots::default();
    for (handle, variable) in module.global_variables.iter() {
        if function_info[handle].is_empty() {
            continue;
        }
        let variable_type = &module.types[variable.ty].inner;
        if let Some(binding) = variable.binding {
            let storage_texture = match variable_type {
                TypeInner::BindingArray { base, .. } => match &module.types[*base].inner {
                    TypeInner::Image {
                        class: naga::ImageClass::Storage { format, access },
                        ..
                    } => Some((
                        wgpu_naga_bridge::map_storage_format_from_naga(*format),
                        *access,
                    )),
                    _ => None,
                },
                TypeInner::Image {
                    class: naga::ImageClass::Storage { format, access },
                    ..
                } => Some((
                    wgpu_naga_bridge::map_storage_format_from_naga(*format),
                    *access,
                )),
                _ => None,
            };
            resources.push(ResourceInfo {
                group: binding.group,
                binding: binding.binding,
                storage_texture,
            });
        }
        match variable.space {
            AddressSpace::WorkGroup => {
                let size = variable_type.size(gctx) as u64;
                workgroup_storage_bytes =
                    workgroup_storage_bytes.saturating_add(size.div_ceil(16) * 16);
            }
            AddressSpace::Immediate => {
                let size = variable_type.size(gctx);
                immediate_required_size = immediate_required_size.max(size);
                immediate_slots_used |=
                    naga::valid::ImmediateSlots::from_type(variable_type, 0, &module.types, gctx);
            }
            _ => {}
        }
    }

    let mut inputs = Vec::new();
    let mut ignored_input_builtins = Vec::new();
    for argument in &entry_point.function.arguments {
        collect_binding(
            &argument.binding,
            argument.ty,
            module,
            &mut inputs,
            &mut ignored_input_builtins,
        );
    }
    let mut outputs = Vec::new();
    let mut output_builtins = Vec::new();
    if let Some(result) = &entry_point.function.result {
        collect_binding(
            &result.binding,
            result.ty,
            module,
            &mut outputs,
            &mut output_builtins,
        );
    }

    Ok(PipelineReflection {
        resources,
        inputs,
        outputs,
        output_builtins,
        workgroup_size: entry_point.workgroup_size,
        workgroup_storage_bytes: workgroup_storage_bytes.min(u32::MAX as u64) as u32,
        immediate_slots_used,
        immediate_required_size,
    })
}

pub(crate) fn validate_shader_bindings(
    reflections: &[&PipelineReflection],
    layout: Option<&LayoutReflection<'_>>,
    max_bind_groups: u32,
) -> Result<(), String> {
    for reflection in reflections {
        for resource in &reflection.resources {
            if resource.group >= max_bind_groups {
                return Err(String::from("shader binding group exceeds maxBindGroups"));
            }
            if let Some(layout) = layout {
                let Some(bind_group_layout) =
                    layout.bind_group_layouts.get(resource.group as usize)
                else {
                    return Err(String::from(
                        "shader binding group is not present in the pipeline layout",
                    ));
                };
                let Some(bindings) = bind_group_layout else {
                    return Err(String::from(
                        "shader binding group is null in the pipeline layout",
                    ));
                };
                if !bindings.contains(&resource.binding) {
                    return Err(String::from(
                        "shader binding is not present in the pipeline layout",
                    ));
                }
            }
        }
        if let Some(layout) = layout
            && reflection.immediate_required_size > layout.immediate_size
        {
            return Err(String::from(
                "pipeline layout immediateSize is smaller than the shader requires",
            ));
        }
    }
    Ok(())
}

fn storage_format_supported(
    format: wgpu_types::TextureFormat,
    access: naga::StorageAccess,
    features: wgpu::Features,
) -> bool {
    use wgpu_types::TextureFormat;
    if format == TextureFormat::Bgra8Unorm {
        if access.contains(naga::StorageAccess::LOAD) {
            return false;
        }
        return features.contains(wgpu::Features::BGRA8UNORM_STORAGE);
    }
    matches!(
        format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8Snorm
            | TextureFormat::Rgba8Uint
            | TextureFormat::Rgba8Sint
            | TextureFormat::Rgba16Uint
            | TextureFormat::Rgba16Sint
            | TextureFormat::Rgba16Float
            | TextureFormat::R32Uint
            | TextureFormat::R32Sint
            | TextureFormat::R32Float
            | TextureFormat::Rg32Uint
            | TextureFormat::Rg32Sint
            | TextureFormat::Rg32Float
            | TextureFormat::Rgba32Uint
            | TextureFormat::Rgba32Sint
            | TextureFormat::Rgba32Float
    )
}

pub(crate) fn validate_storage_texture_access(
    reflections: &[&PipelineReflection],
    features: wgpu::Features,
) -> Result<(), String> {
    for reflection in reflections {
        for resource in &reflection.resources {
            let Some((format, access)) = resource.storage_texture else {
                continue;
            };
            if !storage_format_supported(format, access, features) {
                return Err(String::from(
                    "storage texture format is not supported for storage access",
                ));
            }
            let reads = access.contains(naga::StorageAccess::LOAD);
            let writes = access.contains(naga::StorageAccess::STORE);
            if reads
                && writes
                && !matches!(
                    format,
                    wgpu_types::TextureFormat::R32Uint
                        | wgpu_types::TextureFormat::R32Sint
                        | wgpu_types::TextureFormat::R32Float
                )
            {
                return Err(String::from(
                    "storage texture format does not support read_write access",
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_compute_workgroup(
    reflection: &PipelineReflection,
    limits: &wgpu::Limits,
) -> Result<(), String> {
    if reflection.workgroup_storage_bytes > limits.max_compute_workgroup_storage_size {
        return Err(String::from(
            "workgroup storage exceeds maxComputeWorkgroupStorageSize",
        ));
    }
    let [x, y, z] = reflection.workgroup_size;
    if x == 0
        || y == 0
        || z == 0
        || x > limits.max_compute_workgroup_size_x
        || y > limits.max_compute_workgroup_size_y
        || z > limits.max_compute_workgroup_size_z
    {
        return Err(String::from(
            "workgroup size exceeds maxComputeWorkgroupSize limits",
        ));
    }
    let total = x as u64 * y as u64 * z as u64;
    if total > limits.max_compute_invocations_per_workgroup as u64 {
        return Err(String::from(
            "workgroup size exceeds maxComputeInvocationsPerWorkgroup",
        ));
    }
    Ok(())
}

fn uses_source_alpha(blend: &wgpu_types::BlendState) -> bool {
    let uses = |factor: wgpu_types::BlendFactor| {
        matches!(
            factor,
            wgpu_types::BlendFactor::SrcAlpha
                | wgpu_types::BlendFactor::OneMinusSrcAlpha
                | wgpu_types::BlendFactor::SrcAlphaSaturated
                | wgpu_types::BlendFactor::Src1Alpha
                | wgpu_types::BlendFactor::OneMinusSrc1Alpha
        )
    };
    uses(blend.color.src_factor) || uses(blend.color.dst_factor)
}

fn fragment_target_scalar_kind(
    format: wgpu_types::TextureFormat,
    features: wgpu::Features,
) -> Option<ScalarKind> {
    match format.sample_type(None, Some(features))? {
        wgpu_types::TextureSampleType::Float { .. } | wgpu_types::TextureSampleType::Depth => {
            Some(ScalarKind::Float)
        }
        wgpu_types::TextureSampleType::Sint => Some(ScalarKind::Sint),
        wgpu_types::TextureSampleType::Uint => Some(ScalarKind::Uint),
    }
}

pub(crate) fn validate_fragment_outputs(
    reflection: &PipelineReflection,
    targets: &[Option<wgpu_types::ColorTargetState>],
    max_color_attachments: u32,
    features: wgpu::Features,
) -> Result<(), String> {
    for output in &reflection.outputs {
        if output.location >= max_color_attachments {
            return Err(String::from(
                "fragment output location exceeds maxColorAttachments",
            ));
        }
    }
    for (index, target) in targets.iter().enumerate() {
        let Some(target) = target else {
            continue;
        };
        let format_features = target.format.guaranteed_format_features(features);
        if !format_features
            .allowed_usages
            .contains(wgpu_types::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(String::from("fragment target format is not renderable"));
        }
        if target.blend.is_some()
            && !format_features
                .flags
                .contains(wgpu_types::TextureFormatFeatureFlags::BLENDABLE)
        {
            return Err(String::from("fragment target format is not blendable"));
        }
        let output = reflection.output_at_location(index as u32);
        if !target.write_mask.is_empty()
            && output.is_none_or(|output| output.blend_src.unwrap_or(0) != 0)
        {
            return Err(String::from(
                "fragment target with non-zero writeMask has no matching output",
            ));
        }
        if let Some(output) = output {
            let expected = fragment_target_scalar_kind(target.format, features)
                .ok_or_else(|| String::from("fragment target format has no sample type"))?;
            if output.ty.scalar_kind != expected {
                return Err(String::from(
                    "fragment output type does not match color target format",
                ));
            }
            if output.ty.components < target.format.components() {
                return Err(String::from(
                    "fragment output has fewer components than the color target format",
                ));
            }
            if target.blend.as_ref().is_some_and(uses_source_alpha) && output.ty.components < 4 {
                return Err(String::from(
                    "fragment output blending with source alpha requires vec4",
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_inter_stage(
    vertex: &PipelineReflection,
    fragment: &PipelineReflection,
    limits: &wgpu::Limits,
) -> Result<(), String> {
    let max_variables = limits.max_inter_stage_shader_variables;
    let max_location = max_variables.saturating_sub(1);
    for output in &vertex.outputs {
        if output.location > max_location {
            return Err(String::from(
                "vertex output location exceeds maxInterStageShaderVariables",
            ));
        }
    }
    if vertex.outputs.len() as u32 > max_variables {
        return Err(String::from(
            "vertex outputs exceed maxInterStageShaderVariables",
        ));
    }
    for input in &fragment.inputs {
        if input.location >= max_variables {
            return Err(String::from(
                "fragment input location exceeds maxInterStageShaderVariables",
            ));
        }
        let Some(output) = vertex.output_at_location(input.location) else {
            return Err(String::from("fragment input has no matching vertex output"));
        };
        if output.ty != input.ty {
            return Err(String::from(
                "fragment input type does not match vertex output type",
            ));
        }
        if output.interpolation != input.interpolation || output.sampling != input.sampling {
            return Err(String::from(
                "fragment input interpolation does not match vertex output",
            ));
        }
    }
    Ok(())
}
