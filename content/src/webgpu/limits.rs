use wgpu_types::Limits;

pub(crate) fn is_alignment_limit(name: &str) -> bool {
    matches!(
        name,
        "minUniformBufferOffsetAlignment" | "minStorageBufferOffsetAlignment"
    )
}

pub(crate) fn value(limits: &Limits, name: &str) -> Option<u64> {
    let value = match name {
        "maxTextureDimension1D" => limits.max_texture_dimension_1d as u64,
        "maxTextureDimension2D" => limits.max_texture_dimension_2d as u64,
        "maxTextureDimension3D" => limits.max_texture_dimension_3d as u64,
        "maxTextureArrayLayers" => limits.max_texture_array_layers as u64,
        "maxBindGroups" => limits.max_bind_groups as u64,
        "maxBindGroupsPlusVertexBuffers" => limits.max_bind_groups_plus_vertex_buffers as u64,
        "maxImmediateSize" => limits.max_immediate_size as u64,
        "maxBindingsPerBindGroup" => limits.max_bindings_per_bind_group as u64,
        "maxDynamicUniformBuffersPerPipelineLayout" => {
            limits.max_dynamic_uniform_buffers_per_pipeline_layout as u64
        }
        "maxDynamicStorageBuffersPerPipelineLayout" => {
            limits.max_dynamic_storage_buffers_per_pipeline_layout as u64
        }
        "maxSampledTexturesPerShaderStage" => limits.max_sampled_textures_per_shader_stage as u64,
        "maxSamplersPerShaderStage" => limits.max_samplers_per_shader_stage as u64,
        "maxStorageBuffersPerShaderStage" => limits.max_storage_buffers_per_shader_stage as u64,
        "maxStorageBuffersInVertexStage" | "maxStorageBuffersInFragmentStage" => {
            limits.max_storage_buffers_per_shader_stage as u64
        }
        "maxStorageTexturesPerShaderStage" => limits.max_storage_textures_per_shader_stage as u64,
        "maxStorageTexturesInVertexStage" | "maxStorageTexturesInFragmentStage" => {
            limits.max_storage_textures_per_shader_stage as u64
        }
        "maxUniformBuffersPerShaderStage" => limits.max_uniform_buffers_per_shader_stage as u64,
        "maxUniformBufferBindingSize" => limits.max_uniform_buffer_binding_size,
        "maxStorageBufferBindingSize" => limits.max_storage_buffer_binding_size,
        "minUniformBufferOffsetAlignment" => limits.min_uniform_buffer_offset_alignment as u64,
        "minStorageBufferOffsetAlignment" => limits.min_storage_buffer_offset_alignment as u64,
        "maxVertexBuffers" => limits.max_vertex_buffers as u64,
        "maxBufferSize" => limits.max_buffer_size,
        "maxVertexAttributes" => limits.max_vertex_attributes as u64,
        "maxVertexBufferArrayStride" => limits.max_vertex_buffer_array_stride as u64,
        "maxInterStageShaderVariables" => limits.max_inter_stage_shader_variables as u64,
        "maxColorAttachments" => limits.max_color_attachments as u64,
        "maxColorAttachmentBytesPerSample" => limits.max_color_attachment_bytes_per_sample as u64,
        "maxComputeWorkgroupStorageSize" => limits.max_compute_workgroup_storage_size as u64,
        "maxComputeInvocationsPerWorkgroup" => limits.max_compute_invocations_per_workgroup as u64,
        "maxComputeWorkgroupSizeX" => limits.max_compute_workgroup_size_x as u64,
        "maxComputeWorkgroupSizeY" => limits.max_compute_workgroup_size_y as u64,
        "maxComputeWorkgroupSizeZ" => limits.max_compute_workgroup_size_z as u64,
        "maxComputeWorkgroupsPerDimension" => limits.max_compute_workgroups_per_dimension as u64,
        _ => return None,
    };
    Some(value)
}

pub(crate) fn set_value(limits: &mut Limits, name: &str, value: u64) -> bool {
    match name {
        "maxTextureDimension1D" => limits.max_texture_dimension_1d = value as u32,
        "maxTextureDimension2D" => limits.max_texture_dimension_2d = value as u32,
        "maxTextureDimension3D" => limits.max_texture_dimension_3d = value as u32,
        "maxTextureArrayLayers" => limits.max_texture_array_layers = value as u32,
        "maxBindGroups" => limits.max_bind_groups = value as u32,
        "maxBindGroupsPlusVertexBuffers" => {
            limits.max_bind_groups_plus_vertex_buffers = value as u32
        }
        "maxImmediateSize" => limits.max_immediate_size = value as u32,
        "maxBindingsPerBindGroup" => limits.max_bindings_per_bind_group = value as u32,
        "maxDynamicUniformBuffersPerPipelineLayout" => {
            limits.max_dynamic_uniform_buffers_per_pipeline_layout = value as u32
        }
        "maxDynamicStorageBuffersPerPipelineLayout" => {
            limits.max_dynamic_storage_buffers_per_pipeline_layout = value as u32
        }
        "maxSampledTexturesPerShaderStage" => {
            limits.max_sampled_textures_per_shader_stage = value as u32
        }
        "maxSamplersPerShaderStage" => limits.max_samplers_per_shader_stage = value as u32,
        "maxStorageBuffersPerShaderStage" => {
            limits.max_storage_buffers_per_shader_stage = value as u32
        }
        "maxStorageBuffersInVertexStage" | "maxStorageBuffersInFragmentStage" => {
            limits.max_storage_buffers_per_shader_stage = value as u32
        }
        "maxStorageTexturesPerShaderStage" => {
            limits.max_storage_textures_per_shader_stage = value as u32
        }
        "maxStorageTexturesInVertexStage" | "maxStorageTexturesInFragmentStage" => {
            limits.max_storage_textures_per_shader_stage = value as u32
        }
        "maxUniformBuffersPerShaderStage" => {
            limits.max_uniform_buffers_per_shader_stage = value as u32
        }
        "maxUniformBufferBindingSize" => limits.max_uniform_buffer_binding_size = value,
        "maxStorageBufferBindingSize" => limits.max_storage_buffer_binding_size = value,
        "minUniformBufferOffsetAlignment" => {
            limits.min_uniform_buffer_offset_alignment = value as u32
        }
        "minStorageBufferOffsetAlignment" => {
            limits.min_storage_buffer_offset_alignment = value as u32
        }
        "maxVertexBuffers" => limits.max_vertex_buffers = value as u32,
        "maxBufferSize" => limits.max_buffer_size = value,
        "maxVertexAttributes" => limits.max_vertex_attributes = value as u32,
        "maxVertexBufferArrayStride" => limits.max_vertex_buffer_array_stride = value as u32,
        "maxInterStageShaderVariables" => limits.max_inter_stage_shader_variables = value as u32,
        "maxColorAttachments" => limits.max_color_attachments = value as u32,
        "maxColorAttachmentBytesPerSample" => {
            limits.max_color_attachment_bytes_per_sample = value as u32
        }
        "maxComputeWorkgroupStorageSize" => {
            limits.max_compute_workgroup_storage_size = value as u32
        }
        "maxComputeInvocationsPerWorkgroup" => {
            limits.max_compute_invocations_per_workgroup = value as u32
        }
        "maxComputeWorkgroupSizeX" => limits.max_compute_workgroup_size_x = value as u32,
        "maxComputeWorkgroupSizeY" => limits.max_compute_workgroup_size_y = value as u32,
        "maxComputeWorkgroupSizeZ" => limits.max_compute_workgroup_size_z = value as u32,
        "maxComputeWorkgroupsPerDimension" => {
            limits.max_compute_workgroups_per_dimension = value as u32
        }
        _ => return false,
    }
    true
}

pub(crate) fn apply_requested_limit(limits: &mut Limits, name: &str, value: u64) -> bool {
    let Some(current) = self::value(limits, name) else {
        return false;
    };
    let better = if is_alignment_limit(name) {
        value < current
    } else {
        value > current
    };
    if better && !set_value(limits, name, value) {
        return false;
    }
    true
}
