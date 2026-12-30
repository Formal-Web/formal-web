//! JS bindings glue for WebGPU.
//!
//! <https://www.w3.org/TR/webgpu/>

use std::any::TypeId;
use std::num::NonZeroU64;

use ipc_messages::webgpu::{
    AdapterOptions, BindGroupDescriptor, BindGroupEntryDescriptor, BindGroupLayoutDescriptor,
    BindGroupLayoutEntryData, BindGroupResourceDescriptor, CanvasAlphaMode, ColorAttachmentData,
    ComputePipelineDescriptor, DepthStencilAttachmentData, ErrorFilter, FragmentStateData,
    ObjectId, PipelineLayoutDescriptor, RenderPassDescriptorData, RenderPassTimestampWritesData,
    RenderPipelineDescriptor, ShaderModuleDescriptor, VertexBufferLayoutData, VertexStateData,
    address_mode_by_name, blend_factor_by_name, blend_operation_by_name, compare_function_by_name,
    feature_by_name, filter_mode_by_name, mipmap_filter_mode_by_name, texture_format_by_name,
    vertex_format_by_name,
};
use js_engine::gc::{Finalize, Trace, store_host_any_traced};
use js_engine::{Completion, ExecutionContext, JsTypes, TypedArrayElementType, gc_struct};
use wgpu_types::{
    BindGroupLayoutEntry, BindingType, BlendComponent, BlendState, BufferBindingType,
    BufferDescriptor, BufferUsages, Color, ColorTargetState, ColorWrites, CompareFunction,
    DepthBiasState, DepthStencilState, Extent3d, Face, FeatureLevel, Features, FrontFace,
    IndexFormat, LoadOp, MultisampleState, Origin3d, PolygonMode, PowerPreference, PrimitiveState,
    PrimitiveTopology, QuerySetDescriptor, QueryType, SamplerBindingType, SamplerDescriptor,
    ShaderStages, StencilFaceState, StencilOperation, StencilState, StorageTextureAccess, StoreOp,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDescriptor, TextureDimension, TextureSampleType, TextureUsages, TextureViewDescriptor,
    TextureViewDimension, VertexAttribute, VertexFormat, VertexStepMode,
};

use crate::html::event_handler::{
    event_handler_idl_attribute_getter, event_handler_idl_attribute_setter,
};
use crate::js::Types;
use crate::js::downcast::event_target_from_js_object;
use crate::js::platform_objects::{resolve_element_object, with_global_scope};
use crate::webgpu::adapter::{
    DeviceDescriptor, GpuAdapter, GpuAdapterInfo, GpuSupportedFeatures, GpuSupportedLimits,
    WgslLanguageFeatures,
};
use crate::webgpu::bind_group::GpuBindGroup;
use crate::webgpu::buffer::GpuBuffer;
use crate::webgpu::canvas::{
    CanvasConfiguration, CanvasOwner, GpuCanvasContext, is_supported_canvas_format,
};
use crate::webgpu::command_encoder::{
    ComputePassDescriptor, ComputePassTimestampWrites, GpuCommandBuffer, GpuCommandEncoder,
    GpuComputePassEncoder, GpuRenderPassEncoder,
};
use crate::webgpu::common::{GpuObjectBase, label_value, set_label_value};
use crate::webgpu::device::{GpuBufferDescriptor, GpuDevice};
use crate::webgpu::error::{
    GpuDeviceLostInfo, GpuError, GpuInternalError, GpuOutOfMemoryError, GpuPipelineError,
    GpuUncapturedErrorEvent, GpuValidationError,
};
use crate::webgpu::gpu::Gpu;
use crate::webgpu::pipeline::{
    GpuBindGroupLayout, GpuComputePipeline, GpuPipelineLayout, GpuRenderPipeline,
};
use crate::webgpu::query_set::GpuQuerySet;
use crate::webgpu::queue::GpuQueue;
use crate::webgpu::render_bundle::{
    GpuRenderBundle, GpuRenderBundleEncoder, RenderBundleEncoderDescriptor,
};
use crate::webgpu::sampler::GpuSampler;
use crate::webgpu::shader_module::{GpuCompilationInfo, GpuCompilationMessage, GpuShaderModule};
use crate::webgpu::texture::{GpuTexture, GpuTextureDescriptor, GpuTextureView};
use crate::webgpu::validate_texture_format_required_features;
use crate::webidl::bindings::{
    AttributeDef, ConstantDef, InterfaceDefinition, OperationDef, WebIdlInterface, WebIdlNamespace,
    create_interface_instance, create_interface_value, register_namespace_spec,
};
use crate::webidl::dictionary::{DictionaryAccess, convert_js_to_dictionary};
use crate::webidl::{
    AllowSharedBufferSource, ExceptionBehavior, callback_function_value,
    convert_js_to_allow_shared_buffer_source, convert_js_to_clamped_unsigned_short,
    convert_js_to_enumeration, convert_js_to_record, convert_js_to_sequence,
    convert_js_to_unsigned_long_long, convert_js_to_usv_string, enforce_range_unsigned_long,
    invoke_callback_function, nullable_value,
};

type JsValue = <Types as JsTypes>::JsValue;
type JsObject = <Types as JsTypes>::JsObject;

#[gc_struct]
struct WebGpuObjectCache {
    entries: Vec<(String, JsValue)>,
}

fn take_object_cache(ec: &mut dyn ExecutionContext<Types>) -> WebGpuObjectCache {
    let type_id = TypeId::of::<WebGpuObjectCache>();
    ec.remove_host_any(&type_id)
        .map(|any| {
            *any.downcast::<WebGpuObjectCache>()
                .expect("WebGpuObjectCache type mismatch")
        })
        .unwrap_or(WebGpuObjectCache {
            entries: Vec::new(),
        })
}

fn store_object_cache(ec: &mut dyn ExecutionContext<Types>, cache: WebGpuObjectCache) {
    store_host_any_traced(ec, TypeId::of::<WebGpuObjectCache>(), cache);
}

fn cached_value(ec: &mut dyn ExecutionContext<Types>, key: &str) -> Option<JsValue> {
    let cache = take_object_cache(ec);
    let value = cache
        .entries
        .iter()
        .find(|(entry_key, _)| entry_key == key)
        .map(|(_, value)| value.clone());
    store_object_cache(ec, cache);
    value
}

fn cache_value(ec: &mut dyn ExecutionContext<Types>, key: String, value: JsValue) {
    let mut cache = take_object_cache(ec);
    cache.entries.retain(|(entry_key, _)| entry_key != &key);
    cache.entries.push((key, value));
    store_object_cache(ec, cache);
}

fn cached_interface<T>(
    ec: &mut dyn ExecutionContext<Types>,
    key: String,
    create: impl FnOnce(&mut dyn ExecutionContext<Types>) -> Completion<T, Types>,
) -> Completion<JsValue, Types>
where
    T: WebIdlInterface<Types> + Trace + Finalize + 'static,
{
    if let Some(value) = cached_value(ec, &key) {
        return Ok(value);
    }
    let data = create(ec)?;
    let value = create_interface_value::<Types, T>(data, ec)?;
    cache_value(ec, key, value.clone());
    Ok(value)
}

fn wrap_interface<T>(ec: &mut dyn ExecutionContext<Types>, data: T) -> Completion<JsValue, Types>
where
    T: WebIdlInterface<Types> + Trace + Finalize + 'static,
{
    create_interface_value::<Types, T>(data, ec)
}

pub(crate) fn canvas_context_value(
    context: GpuCanvasContext,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let canvas_id = context.state.borrow().canvas_id;
    let key = format!("gpu-canvas-context:{canvas_id}");
    cached_interface(ec, key, |_ec| Ok(context.clone()))
}

macro_rules! attribute {
    ($def:ident, $id:literal, $getter:expr) => {
        $def.add_attribute(AttributeDef {
            id: $id,
            getter: $getter,
            setter: None,
            static_: false,
            unforgeable: false,
            promise_type: false,
            legacy_lenient_this: false,
            replaceable: false,
            put_forwards: None,
            legacy_lenient_setter: false,
            exposed: None,
        });
    };
}

macro_rules! writable_attribute {
    ($def:ident, $id:literal, $getter:expr, $setter:expr) => {
        $def.add_attribute(AttributeDef {
            id: $id,
            getter: $getter,
            setter: Some($setter),
            static_: false,
            unforgeable: false,
            promise_type: false,
            legacy_lenient_this: false,
            replaceable: false,
            put_forwards: None,
            legacy_lenient_setter: false,
            exposed: None,
        });
    };
}

macro_rules! operation {
    ($def:ident, $id:literal, $length:expr, $method:expr) => {
        $def.add_operation(OperationDef {
            id: $id,
            length: $length,
            method: $method,
            static_: false,
            unforgeable: false,
            promise_type: false,
            exposed: None,
        });
    };
    ($def:ident, $id:literal, $length:expr, $method:expr, promise) => {
        $def.add_operation(OperationDef {
            id: $id,
            length: $length,
            method: $method,
            static_: false,
            unforgeable: false,
            promise_type: true,
            exposed: None,
        });
    };
}

fn downcast<T: Clone + 'static>(
    this: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
    name: &str,
) -> Completion<T, Types> {
    let object = Types::value_as_object(this)
        .ok_or_else(|| ec.new_type_error(&format!("receiver is not a {name}")))?;
    ec.with_object_any(&object)
        .and_then(|data| data.downcast_ref::<T>().cloned())
        .ok_or_else(|| ec.new_type_error(&format!("receiver is not a {name}")))
}

fn string_value(ec: &mut dyn ExecutionContext<Types>, value: &str) -> JsValue {
    let string = ec.js_string_from_str(value);
    ec.value_from_string(string)
}

fn get_label<T: GpuObjectBase + Clone + 'static>(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let object = downcast::<T>(this, ec, "GPUObjectBase")?;
    Ok(string_value(ec, &label_value(&object)))
}

fn set_label<T: GpuObjectBase + Clone + 'static>(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let undefined = ec.value_undefined();
    let value =
        convert_js_to_usv_string(args.first().cloned().unwrap_or(undefined), ec)?.to_rust_string();
    let object = downcast::<T>(this, ec, "GPUObjectBase")?;
    set_label_value(&object, value);
    Ok(ec.value_undefined())
}

fn define_label_attribute<T: GpuObjectBase + Clone + 'static>(
    def: &mut InterfaceDefinition<Types>,
) {
    writable_attribute!(def, "label", get_label::<T>, set_label::<T>);
}

fn dictionary(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<DictionaryAccess<Types>, Types> {
    match value {
        Some(value) => convert_js_to_dictionary(value, ec),
        None => Ok(DictionaryAccess::Empty),
    }
}

fn member_string(
    dict: &DictionaryAccess<Types>,
    name: &str,
    default: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<String, Types> {
    match dict.get_member(name, ec)? {
        Some(value) => ec.to_rust_string(value),
        None => Ok(default.to_owned()),
    }
}

fn member_bool(
    dict: &DictionaryAccess<Types>,
    name: &str,
    default: bool,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<bool, Types> {
    Ok(match dict.get_member(name, ec)? {
        Some(value) => ec.to_boolean(&value),
        None => default,
    })
}

fn member_optional_u64(
    dict: &DictionaryAccess<Types>,
    name: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Option<u64>, Types> {
    match dict.get_member(name, ec)? {
        Some(value) => Ok(Some(convert_js_to_unsigned_long_long(&value, ec)?)),
        None => Ok(None),
    }
}

fn required_member(
    dict: &DictionaryAccess<Types>,
    name: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    dict.get_member(name, ec)?
        .ok_or_else(|| ec.new_type_error(&format!("missing required dictionary member `{name}`")))
}

fn required_u64(
    dict: &DictionaryAccess<Types>,
    name: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<u64, Types> {
    let value = required_member(dict, name, ec)?;
    convert_js_to_unsigned_long_long(&value, ec)
}

fn optional_u64_arg(
    args: &[JsValue],
    index: usize,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Option<u64>, Types> {
    match args.get(index) {
        Some(value) if !Types::value_is_undefined(value) => {
            Ok(Some(convert_js_to_unsigned_long_long(value, ec)?))
        }
        _ => Ok(None),
    }
}

fn required_u64_arg(
    args: &[JsValue],
    index: usize,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<u64, Types> {
    let value = args
        .get(index)
        .cloned()
        .ok_or_else(|| ec.new_type_error("missing required argument"))?;
    convert_js_to_unsigned_long_long(&value, ec)
}

fn object_id_of<T: Clone + 'static>(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
    name: &str,
    extract: impl FnOnce(&T) -> ObjectId,
) -> Completion<ObjectId, Types> {
    let object = Types::value_as_object(value)
        .ok_or_else(|| ec.new_type_error(&format!("expected {name}")))?;
    let platform = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<T>().cloned())
        .ok_or_else(|| ec.new_type_error(&format!("expected {name}")))?;
    Ok(extract(&platform))
}

fn buffer_id_from_value(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<ObjectId, Types> {
    object_id_of::<GpuBuffer>(value, ec, "GPUBuffer", |buffer| {
        buffer.state.borrow().buffer
    })
}

fn convert_adapter_options(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<AdapterOptions, Types> {
    let dict = dictionary(value, ec)?;
    let feature_level = match member_string(&dict, "featureLevel", "core", ec)?.as_str() {
        "core" => Some(FeatureLevel::Core),
        "compatibility" => Some(FeatureLevel::Compatibility),
        _ => None,
    };
    let power_preference = match dict.get_member("powerPreference", ec)? {
        Some(value) => {
            let index = convert_js_to_enumeration(value, &["low-power", "high-performance"], ec)?;
            Some(match index {
                0 => PowerPreference::LowPower,
                _ => PowerPreference::HighPerformance,
            })
        }
        None => None,
    };
    let force_fallback_adapter = member_bool(&dict, "forceFallbackAdapter", false, ec)?;
    let xr_compatible = member_bool(&dict, "xrCompatible", false, ec)?;
    Ok(AdapterOptions {
        feature_level,
        power_preference,
        force_fallback_adapter,
        xr_compatible,
    })
}

fn convert_device_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<DeviceDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let mut required_features = Features::empty();
    if let Some(features_value) = dict.get_member("requiredFeatures", ec)? {
        let names = convert_js_to_sequence(features_value, ec, |item, ec| ec.to_rust_string(item))?;
        for name in names {
            if name == "core-features-and-limits" {
                continue;
            }
            let feature = feature_by_name(&name).ok_or_else(|| {
                ec.new_type_error(&format!("{name} is not a valid GPUFeatureName"))
            })?;
            required_features |= feature;
        }
    }
    let mut required_limits = Vec::new();
    if let Some(limits_value) = dict.get_member("requiredLimits", ec)? {
        let entries = convert_js_to_record(
            limits_value,
            ec,
            |key, ec| ec.to_rust_string(key),
            |value, ec| {
                if Types::value_is_undefined(&value) {
                    Ok(None)
                } else {
                    convert_js_to_unsigned_long_long(&value, ec).map(Some)
                }
            },
        )?;
        for (name, value) in entries {
            if let Some(value) = value {
                required_limits.push((name, value));
            }
        }
    }
    Ok(DeviceDescriptor {
        label,
        required_features,
        required_limits,
    })
}

fn convert_buffer_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<GpuBufferDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let size = required_u64(&dict, "size", ec)?;
    let usage_value = required_member(&dict, "usage", ec)?;
    let usage_bits = enforce_range_unsigned_long(&usage_value, ec)?;
    let mapped_at_creation = member_bool(&dict, "mappedAtCreation", false, ec)?;
    Ok(GpuBufferDescriptor {
        descriptor: BufferDescriptor {
            label,
            size,
            usage: BufferUsages::from_bits_retain(usage_bits),
            mapped_at_creation,
        },
    })
}

fn convert_shader_module_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<ShaderModuleDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let code_value = required_member(&dict, "code", ec)?;
    let code = convert_js_to_usv_string(code_value, ec)?.to_rust_string();
    Ok(ShaderModuleDescriptor { label, code })
}

fn convert_pipeline_constants(
    dict: &DictionaryAccess<Types>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Vec<(String, f64)>, Types> {
    let Some(constants_value) = dict.get_member("constants", ec)? else {
        return Ok(Vec::new());
    };
    convert_js_to_record(
        constants_value,
        ec,
        |key, ec| ec.to_rust_string(key),
        |value, ec| {
            let number = ec.to_number(value)?;
            if !number.is_finite() {
                return Err(ec.new_type_error("pipeline constant value must be finite"));
            }
            Ok(number)
        },
    )
}

fn convert_compute_pipeline_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<ComputePipelineDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let layout_value = required_member(&dict, "layout", ec)?;
    let layout = if let Some(layout_string) = Types::value_as_string(&layout_value) {
        let layout_string = ec.js_string_to_rust_string(&layout_string);
        if layout_string != "auto" {
            return Err(ec.new_type_error("layout must be \"auto\" or a GPUPipelineLayout"));
        }
        None
    } else {
        Some(object_id_of::<GpuPipelineLayout>(
            &layout_value,
            ec,
            "GPUPipelineLayout",
            |layout| layout.handle.id(),
        )?)
    };
    let compute_value = required_member(&dict, "compute", ec)?;
    let compute = dictionary(Some(&compute_value), ec)?;
    let module_value = required_member(&compute, "module", ec)?;
    let module = object_id_of::<GpuShaderModule>(&module_value, ec, "GPUShaderModule", |module| {
        module.handle.id()
    })?;
    let entry_point = match compute.get_member("entryPoint", ec)? {
        Some(value) => Some(convert_js_to_usv_string(value, ec)?.to_rust_string()),
        None => None,
    };
    let constants = convert_pipeline_constants(&compute, ec)?;
    Ok(ComputePipelineDescriptor {
        label,
        layout,
        module,
        entry_point,
        constants,
    })
}

fn convert_bind_group_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<BindGroupDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let layout_value = required_member(&dict, "layout", ec)?;
    let layout =
        object_id_of::<GpuBindGroupLayout>(&layout_value, ec, "GPUBindGroupLayout", |layout| {
            layout.handle.id()
        })?;
    let entries_value = required_member(&dict, "entries", ec)?;
    let entries = convert_js_to_sequence(entries_value, ec, |entry, ec| {
        let entry_dict = dictionary(Some(&entry), ec)?;
        let binding_value = required_member(&entry_dict, "binding", ec)?;
        let binding = enforce_range_unsigned_long(&binding_value, ec)?;
        let resource_value = required_member(&entry_dict, "resource", ec)?;
        convert_bind_group_entry_resource(binding, &resource_value, ec)
    })?;
    Ok(BindGroupDescriptor {
        label,
        layout,
        entries,
    })
}

fn convert_bind_group_entry_resource(
    binding: u32,
    resource: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<BindGroupEntryDescriptor, Types> {
    let object = Types::value_as_object(resource)
        .ok_or_else(|| ec.new_type_error("binding resource is not an object"))?;
    if let Some(buffer) = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
    {
        let buffer_id = buffer.state.borrow().buffer;
        return Ok(BindGroupEntryDescriptor {
            binding,
            resource: BindGroupResourceDescriptor::Buffer {
                buffer: buffer_id,
                offset: 0,
                size: None,
            },
        });
    }
    if let Some(sampler) = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuSampler>().cloned())
    {
        return Ok(BindGroupEntryDescriptor {
            binding,
            resource: BindGroupResourceDescriptor::Sampler(sampler.handle.id()),
        });
    }
    if let Some(view) = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuTextureView>().cloned())
    {
        return Ok(BindGroupEntryDescriptor {
            binding,
            resource: BindGroupResourceDescriptor::TextureView(view.handle.id()),
        });
    }
    if let Some(texture) = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuTexture>().cloned())
    {
        return Ok(BindGroupEntryDescriptor {
            binding,
            resource: BindGroupResourceDescriptor::Texture(texture.handle.id()),
        });
    }
    let dict = convert_js_to_dictionary(resource, ec)?;
    if let Some(buffer_value) = dict.get_member("buffer", ec)? {
        let buffer = buffer_id_from_value(&buffer_value, ec)?;
        let offset = member_optional_u64(&dict, "offset", ec)?.unwrap_or(0);
        let size = member_optional_u64(&dict, "size", ec)?;
        return Ok(BindGroupEntryDescriptor {
            binding,
            resource: BindGroupResourceDescriptor::Buffer {
                buffer,
                offset,
                size,
            },
        });
    }
    Err(ec.new_type_error("unsupported GPUBindingResource"))
}

fn convert_extent3d(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Extent3d, Types> {
    if let Some(object) = Types::value_as_object(value) {
        // Check whether this is an array-like sequence or a dictionary.
        let length_key = ec.property_key_from_str("length");
        let length_value = ExecutionContext::get(ec, object.clone(), length_key)?;
        if !Types::value_is_undefined(&length_value) {
            let numbers = convert_js_to_sequence(value.clone(), ec, |item, ec| {
                convert_js_to_unsigned_long(&item, ec)
            })?;
            let width = numbers.first().copied().unwrap_or(0);
            let height = numbers.get(1).copied().unwrap_or(1);
            let depth = numbers.get(2).copied().unwrap_or(1);
            return Ok(Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            });
        }
    }
    let dict = convert_js_to_dictionary(value, ec)?;
    let width_value = required_member(&dict, "width", ec)?;
    let width = enforce_range_unsigned_long(&width_value, ec)?;
    let height = match dict.get_member("height", ec)? {
        Some(value) => enforce_range_unsigned_long(&value, ec)?,
        None => 1,
    };
    let depth_or_array_layers = match dict.get_member("depthOrArrayLayers", ec)? {
        Some(value) => enforce_range_unsigned_long(&value, ec)?,
        None => 1,
    };
    Ok(Extent3d {
        width,
        height,
        depth_or_array_layers,
    })
}

fn convert_origin3d(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Origin3d, Types> {
    let Some(value) = value else {
        return Ok(Origin3d::ZERO);
    };
    if let Some(object) = Types::value_as_object(value) {
        let length_key = ec.property_key_from_str("length");
        let length_value = ExecutionContext::get(ec, object, length_key)?;
        if !Types::value_is_undefined(&length_value) {
            let numbers = convert_js_to_sequence(value.clone(), ec, |item, ec| {
                convert_js_to_unsigned_long(&item, ec)
            })?;
            return Ok(Origin3d {
                x: numbers.first().copied().unwrap_or(0),
                y: numbers.get(1).copied().unwrap_or(0),
                z: numbers.get(2).copied().unwrap_or(0),
            });
        }
    }
    let dict = convert_js_to_dictionary(value, ec)?;
    let x = match dict.get_member("x", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    let y = match dict.get_member("y", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    let z = match dict.get_member("z", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    Ok(Origin3d { x, y, z })
}

use crate::webidl::enforce_range_unsigned_long as convert_js_to_unsigned_long;

fn convert_texture_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<GpuTextureDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let size_value = required_member(&dict, "size", ec)?;
    let size = convert_extent3d(&size_value, ec)?;
    let mip_level_count = match dict.get_member("mipLevelCount", ec)? {
        Some(v) => Some(enforce_range_unsigned_long(&v, ec)?),
        None => None,
    }
    .unwrap_or(1);
    let sample_count = match dict.get_member("sampleCount", ec)? {
        Some(v) => Some(enforce_range_unsigned_long(&v, ec)?),
        None => None,
    }
    .unwrap_or(1);
    let dimension = match dict.get_member("dimension", ec)? {
        Some(value) => match convert_js_to_enumeration(value, &["1d", "2d", "3d"], ec)? {
            0 => TextureDimension::D1,
            1 => TextureDimension::D2,
            _ => TextureDimension::D3,
        },
        None => TextureDimension::D2,
    };
    let format_value = required_member(&dict, "format", ec)?;
    let format_name = ec.to_rust_string(format_value)?;
    let format = texture_format_by_name(&format_name).ok_or_else(|| {
        ec.new_type_error(&format!("{format_name} is not a valid GPUTextureFormat"))
    })?;
    let usage_value = required_member(&dict, "usage", ec)?;
    let usage_bits = enforce_range_unsigned_long(&usage_value, ec)?;
    let mut view_formats = Vec::new();
    if let Some(view_formats_value) = dict.get_member("viewFormats", ec)? {
        let names =
            convert_js_to_sequence(view_formats_value, ec, |item, ec| ec.to_rust_string(item))?;
        for name in names {
            let format = texture_format_by_name(&name).ok_or_else(|| {
                ec.new_type_error(&format!("{name} is not a valid GPUTextureFormat"))
            })?;
            view_formats.push(format);
        }
    }
    Ok(GpuTextureDescriptor {
        descriptor: TextureDescriptor {
            label,
            size,
            mip_level_count,
            sample_count,
            dimension,
            format,
            usage: TextureUsages::from_bits_retain(usage_bits),
            view_formats,
        },
    })
}

fn convert_texture_view_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(TextureViewDescriptor<String>, String), Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let swizzle = match dict.get_member("swizzle", ec)? {
        Some(value) => {
            let swizzle = ec.to_rust_string(value)?;
            let characters: Vec<char> = swizzle.chars().collect();
            if characters.len() != 4
                || characters
                    .iter()
                    .any(|character| !matches!(character, 'r' | 'g' | 'b' | 'a' | '0' | '1'))
            {
                return Err(ec.new_type_error("invalid swizzle"));
            }
            swizzle
        }
        None => String::from("rgba"),
    };
    let format = match dict.get_member("format", ec)? {
        Some(v) => {
            let name = ec.to_rust_string(v)?;
            Some(texture_format_by_name(&name).ok_or_else(|| {
                ec.new_type_error(&format!("{name} is not a valid GPUTextureFormat"))
            })?)
        }
        None => None,
    };
    let dimension = match dict.get_member("dimension", ec)? {
        Some(v) => {
            let index = convert_js_to_enumeration(
                v,
                &["1d", "2d", "2d-array", "cube", "cube-array", "3d"],
                ec,
            )?;
            Some(match index {
                0 => TextureViewDimension::D1,
                1 => TextureViewDimension::D2,
                2 => TextureViewDimension::D2Array,
                3 => TextureViewDimension::Cube,
                4 => TextureViewDimension::CubeArray,
                _ => TextureViewDimension::D3,
            })
        }
        None => None,
    };
    let usage = match dict.get_member("usage", ec)? {
        Some(v) => Some(TextureUsages::from_bits_truncate(
            enforce_range_unsigned_long(&v, ec)?,
        )),
        None => None,
    };
    let aspect = match dict.get_member("aspect", ec)? {
        Some(v) => {
            match convert_js_to_enumeration(v, &["all", "stencil-only", "depth-only"], ec)? {
                0 => TextureAspect::All,
                1 => TextureAspect::StencilOnly,
                _ => TextureAspect::DepthOnly,
            }
        }
        None => TextureAspect::All,
    };
    let base_mip_level = match dict.get_member("baseMipLevel", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    let mip_level_count = match dict.get_member("mipLevelCount", ec)? {
        Some(v) => Some(enforce_range_unsigned_long(&v, ec)?),
        None => None,
    };
    let base_array_layer = match dict.get_member("baseArrayLayer", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    let array_layer_count = match dict.get_member("arrayLayerCount", ec)? {
        Some(v) => Some(enforce_range_unsigned_long(&v, ec)?),
        None => None,
    };
    Ok((
        TextureViewDescriptor {
            label,
            format,
            dimension,
            usage,
            aspect,
            base_mip_level,
            mip_level_count,
            base_array_layer,
            array_layer_count,
        },
        swizzle,
    ))
}

fn member_enum_string(
    dict: &DictionaryAccess<Types>,
    name: &str,
    default: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<String, Types> {
    match dict.get_member(name, ec)? {
        Some(v) => ec.to_rust_string(v),
        None => Ok(default.to_owned()),
    }
}

fn convert_sampler_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<SamplerDescriptor<String>, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let parse_address = |name: &str, default: &str, ec: &mut dyn ExecutionContext<Types>| {
        let value = member_enum_string(&dict, name, default, ec)?;
        address_mode_by_name(&value).ok_or_else(|| ec.new_type_error(&format!("invalid {name}")))
    };
    let address_mode_u = parse_address("addressModeU", "clamp-to-edge", ec)?;
    let address_mode_v = parse_address("addressModeV", "clamp-to-edge", ec)?;
    let address_mode_w = parse_address("addressModeW", "clamp-to-edge", ec)?;
    let parse_filter = |name: &str, ec: &mut dyn ExecutionContext<Types>| {
        let value = member_enum_string(&dict, name, "nearest", ec)?;
        filter_mode_by_name(&value).ok_or_else(|| ec.new_type_error(&format!("invalid {name}")))
    };
    let mag_filter = parse_filter("magFilter", ec)?;
    let min_filter = parse_filter("minFilter", ec)?;
    let mipmap_value = member_enum_string(&dict, "mipmapFilter", "nearest", ec)?;
    let mipmap_filter = mipmap_filter_mode_by_name(&mipmap_value)
        .ok_or_else(|| ec.new_type_error("invalid mipmapFilter"))?;
    let lod_min_clamp = match dict.get_member("lodMinClamp", ec)? {
        Some(v) => ec.to_number(v.clone())? as f32,
        None => 0.0,
    };
    let lod_max_clamp = match dict.get_member("lodMaxClamp", ec)? {
        Some(v) => ec.to_number(v.clone())? as f32,
        None => 32.0,
    };
    let compare = match dict.get_member("compare", ec)? {
        Some(v) => {
            let name = ec.to_rust_string(v)?;
            Some(compare_function_by_name(&name).ok_or_else(|| {
                ec.new_type_error(&format!("{name} is not a valid GPUCompareFunction"))
            })?)
        }
        None => None,
    };
    let max_anisotropy = match dict.get_member("maxAnisotropy", ec)? {
        Some(v) => convert_js_to_clamped_unsigned_short(&v, ec)?,
        None => 1,
    };
    Ok(SamplerDescriptor {
        label,
        address_mode_u,
        address_mode_v,
        address_mode_w,
        mag_filter,
        min_filter,
        mipmap_filter,
        lod_min_clamp,
        lod_max_clamp,
        compare,
        anisotropy_clamp: max_anisotropy,
        border_color: None,
    })
}

fn parse_texture_view_dimension(
    name: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<TextureViewDimension, Types> {
    Ok(match name {
        "1d" => TextureViewDimension::D1,
        "2d" => TextureViewDimension::D2,
        "2d-array" => TextureViewDimension::D2Array,
        "cube" => TextureViewDimension::Cube,
        "cube-array" => TextureViewDimension::CubeArray,
        "3d" => TextureViewDimension::D3,
        _ => return Err(ec.new_type_error("invalid GPUVertexFormat")),
    })
}

fn parse_compare_function(
    name: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<CompareFunction, Types> {
    compare_function_by_name(name)
        .ok_or_else(|| ec.new_type_error(&format!("{name} is not a valid GPUCompareFunction")))
}

fn parse_stencil_face(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<StencilFaceState, Types> {
    let Some(value) = value else {
        return Ok(StencilFaceState::IGNORE);
    };
    let dict = convert_js_to_dictionary(value, ec)?;
    let parse_op = |name: &str,
                    default: &str,
                    ec: &mut dyn ExecutionContext<Types>|
     -> Completion<StencilOperation, Types> {
        let name_value = member_enum_string(&dict, name, default, ec)?;
        Ok(match name_value.as_str() {
            "keep" => StencilOperation::Keep,
            "zero" => StencilOperation::Zero,
            "replace" => StencilOperation::Replace,
            "invert" => StencilOperation::Invert,
            "increment-clamp" => StencilOperation::IncrementClamp,
            "decrement-clamp" => StencilOperation::DecrementClamp,
            "increment-wrap" => StencilOperation::IncrementWrap,
            "decrement-wrap" => StencilOperation::DecrementWrap,
            _ => return Err(ec.new_type_error("invalid GPUStencilOperation")),
        })
    };
    let compare = match dict.get_member("compare", ec)? {
        Some(v) => parse_compare_function(&ec.to_rust_string(v)?, ec)?,
        None => CompareFunction::Always,
    };
    Ok(StencilFaceState {
        compare,
        fail_op: parse_op("failOp", "keep", ec)?,
        depth_fail_op: parse_op("depthFailOp", "keep", ec)?,
        pass_op: parse_op("passOp", "keep", ec)?,
    })
}

fn convert_bind_group_layout_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<BindGroupLayoutDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let entries_value = required_member(&dict, "entries", ec)?;
    let entries = convert_js_to_sequence(entries_value, ec, |entry, ec| {
        let entry_dict = convert_js_to_dictionary(&entry, ec)?;
        let binding_value = required_member(&entry_dict, "binding", ec)?;
        let binding = enforce_range_unsigned_long(&binding_value, ec)?;
        let visibility_value = required_member(&entry_dict, "visibility", ec)?;
        let visibility =
            ShaderStages::from_bits_truncate(enforce_range_unsigned_long(&visibility_value, ec)?);
        let buffer_value = entry_dict.get_member("buffer", ec)?;
        let sampler_value = entry_dict.get_member("sampler", ec)?;
        let texture_value = entry_dict.get_member("texture", ec)?;
        let storage_value = entry_dict.get_member("storageTexture", ec)?;
        let external_texture_value = entry_dict.get_member("externalTexture", ec)?;
        let binding_type_count = u8::try_from(
            usize::from(buffer_value.is_some())
                + usize::from(sampler_value.is_some())
                + usize::from(texture_value.is_some())
                + usize::from(storage_value.is_some())
                + usize::from(external_texture_value.is_some()),
        )
        .unwrap_or(u8::MAX);
        let ty = if let Some(buffer_value) = buffer_value {
            let buffer_dict = convert_js_to_dictionary(&buffer_value, ec)?;
            let kind = member_enum_string(&buffer_dict, "type", "uniform", ec)?;
            let ty = match kind.as_str() {
                "uniform" => BufferBindingType::Uniform,
                "storage" => BufferBindingType::Storage { read_only: false },
                "read-only-storage" => BufferBindingType::Storage { read_only: true },
                _ => return Err(ec.new_type_error("invalid GPUBufferBindingType")),
            };
            let has_dynamic_offset = member_bool(&buffer_dict, "hasDynamicOffset", false, ec)?;
            let min_binding_size = match member_optional_u64(&buffer_dict, "minBindingSize", ec)? {
                Some(size) => NonZeroU64::new(size),
                None => None,
            };
            BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            }
        } else if let Some(sampler_value) = sampler_value {
            let sampler_dict = convert_js_to_dictionary(&sampler_value, ec)?;
            let kind = member_enum_string(&sampler_dict, "type", "filtering", ec)?;
            let ty = match kind.as_str() {
                "filtering" => SamplerBindingType::Filtering,
                "non-filtering" => SamplerBindingType::NonFiltering,
                "comparison" => SamplerBindingType::Comparison,
                _ => return Err(ec.new_type_error("invalid GPUSamplerBindingType")),
            };
            BindingType::Sampler(ty)
        } else if let Some(texture_value) = texture_value {
            let texture_dict = convert_js_to_dictionary(&texture_value, ec)?;
            let sample = member_enum_string(&texture_dict, "sampleType", "float", ec)?;
            let sample_type = match sample.as_str() {
                "float" => TextureSampleType::Float { filterable: true },
                "unfilterable-float" => TextureSampleType::Float { filterable: false },
                "depth" => TextureSampleType::Depth,
                "sint" => TextureSampleType::Sint,
                "uint" => TextureSampleType::Uint,
                _ => return Err(ec.new_type_error("invalid GPUTextureSampleType")),
            };
            let dimension_name = member_enum_string(&texture_dict, "viewDimension", "2d", ec)?;
            let view_dimension = parse_texture_view_dimension(&dimension_name, ec)?;
            let multisampled = member_bool(&texture_dict, "multisampled", false, ec)?;
            BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled,
            }
        } else if let Some(storage_value) = storage_value {
            let storage_dict = convert_js_to_dictionary(&storage_value, ec)?;
            let access_name = member_enum_string(&storage_dict, "access", "write-only", ec)?;
            let access = match access_name.as_str() {
                "write-only" => StorageTextureAccess::WriteOnly,
                "read-only" => StorageTextureAccess::ReadOnly,
                "read-write" => StorageTextureAccess::ReadWrite,
                _ => return Err(ec.new_type_error("invalid GPUStorageTextureAccess")),
            };
            let format_name = member_enum_string(&storage_dict, "format", "rgba8unorm", ec)?;
            let format = texture_format_by_name(&format_name).ok_or_else(|| {
                ec.new_type_error(&format!("{format_name} is not a valid GPUTextureFormat"))
            })?;
            let dimension_name = member_enum_string(&storage_dict, "viewDimension", "2d", ec)?;
            let view_dimension = parse_texture_view_dimension(&dimension_name, ec)?;
            BindingType::StorageTexture {
                access,
                format,
                view_dimension,
            }
        } else if external_texture_value.is_some() {
            BindingType::ExternalTexture
        } else {
            BindingType::Buffer {
                ty: BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            }
        };
        Ok(BindGroupLayoutEntryData {
            entry: BindGroupLayoutEntry {
                binding,
                visibility,
                ty,
                count: None,
            },
            binding_type_count,
        })
    })?;
    Ok(BindGroupLayoutDescriptor { label, entries })
}

fn convert_pipeline_layout_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<PipelineLayoutDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let layouts_value = required_member(&dict, "bindGroupLayouts", ec)?;
    let bind_group_layouts = convert_js_to_sequence(layouts_value, ec, |item, ec| {
        if Types::value_is_null(&item) || Types::value_is_undefined(&item) {
            return Ok(None);
        }
        object_id_of::<GpuBindGroupLayout>(&item, ec, "GPUBindGroupLayout", |layout| {
            layout.handle.id()
        })
        .map(Some)
    })?;
    let immediate_size = match dict.get_member("immediateSize", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    Ok(PipelineLayoutDescriptor {
        label,
        bind_group_layouts,
        immediate_size,
    })
}

fn convert_vertex_format(
    name: &str,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<VertexFormat, Types> {
    vertex_format_by_name(name)
        .ok_or_else(|| ec.new_type_error(&format!("{name} is not a valid GPUVertexFormat")))
}

fn convert_render_pipeline_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<RenderPipelineDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let layout_value = required_member(&dict, "layout", ec)?;
    let layout = if let Some(layout_string) = Types::value_as_string(&layout_value) {
        let layout_string = ec.js_string_to_rust_string(&layout_string);
        if layout_string != "auto" {
            return Err(ec.new_type_error("layout must be \"auto\" or a GPUPipelineLayout"));
        }
        None
    } else {
        Some(object_id_of::<GpuPipelineLayout>(
            &layout_value,
            ec,
            "GPUPipelineLayout",
            |layout| layout.handle.id(),
        )?)
    };
    let vertex_value = required_member(&dict, "vertex", ec)?;
    let vertex_dict = convert_js_to_dictionary(&vertex_value, ec)?;
    let module_value = required_member(&vertex_dict, "module", ec)?;
    let module = object_id_of::<GpuShaderModule>(&module_value, ec, "GPUShaderModule", |module| {
        module.handle.id()
    })?;
    let entry_point = match vertex_dict.get_member("entryPoint", ec)? {
        Some(v) => Some(convert_js_to_usv_string(v, ec)?.to_rust_string()),
        None => None,
    };
    let vertex_constants = convert_pipeline_constants(&vertex_dict, ec)?;
    let mut buffers = Vec::new();
    if let Some(buffers_value) = vertex_dict.get_member("buffers", ec)? {
        buffers = convert_js_to_sequence(buffers_value, ec, |item, ec| {
            if Types::value_is_undefined(&item) || Types::value_is_null(&item) {
                return Ok(None);
            }
            let buffer_dict = convert_js_to_dictionary(&item, ec)?;
            let array_stride = required_u64(&buffer_dict, "arrayStride", ec)?;
            let step_mode_name = member_enum_string(&buffer_dict, "stepMode", "vertex", ec)?;
            let step_mode = match step_mode_name.as_str() {
                "vertex" => VertexStepMode::Vertex,
                "instance" => VertexStepMode::Instance,
                _ => return Err(ec.new_type_error("invalid GPUVertexStepMode")),
            };
            let mut attributes = Vec::new();
            let mut snorm_10_10_10_2_locations = Vec::new();
            if let Some(attributes_value) = buffer_dict.get_member("attributes", ec)? {
                attributes = convert_js_to_sequence(attributes_value, ec, |item, ec| {
                    let attribute_dict = convert_js_to_dictionary(&item, ec)?;
                    let format_name = member_enum_string(&attribute_dict, "format", "", ec)?;
                    let (format, is_snorm_10_10_10_2) = if format_name == "snorm10-10-10-2" {
                        (VertexFormat::Unorm10_10_10_2, true)
                    } else {
                        (convert_vertex_format(&format_name, ec)?, false)
                    };
                    let offset = match attribute_dict.get_member("offset", ec)? {
                        Some(v) => enforce_range_unsigned_long(&v, ec)? as u64,
                        None => 0,
                    };
                    let location_value = required_member(&attribute_dict, "shaderLocation", ec)?;
                    let shader_location = enforce_range_unsigned_long(&location_value, ec)?;
                    if is_snorm_10_10_10_2 {
                        snorm_10_10_10_2_locations.push(shader_location);
                    }
                    Ok(VertexAttribute {
                        format,
                        offset,
                        shader_location,
                    })
                })?;
            }
            Ok(Some(VertexBufferLayoutData {
                array_stride,
                step_mode,
                attributes,
                snorm_10_10_10_2_locations,
            }))
        })?;
    }
    let fragment = match dict.get_member("fragment", ec)? {
        Some(fragment_value) if !Types::value_is_undefined(&fragment_value) => {
            let fragment_dict = convert_js_to_dictionary(&fragment_value, ec)?;
            let module_value = required_member(&fragment_dict, "module", ec)?;
            let module =
                object_id_of::<GpuShaderModule>(&module_value, ec, "GPUShaderModule", |module| {
                    module.handle.id()
                })?;
            let entry_point = match fragment_dict.get_member("entryPoint", ec)? {
                Some(v) => Some(convert_js_to_usv_string(v, ec)?.to_rust_string()),
                None => None,
            };
            let constants = convert_pipeline_constants(&fragment_dict, ec)?;
            let targets_value = required_member(&fragment_dict, "targets", ec)?;
            let targets = convert_js_to_sequence(targets_value, ec, |item, ec| {
                if Types::value_is_null(&item) || Types::value_is_undefined(&item) {
                    return Ok(None);
                }
                let target_dict = convert_js_to_dictionary(&item, ec)?;
                let format_name = member_enum_string(&target_dict, "format", "", ec)?;
                let format = texture_format_by_name(&format_name).ok_or_else(|| {
                    ec.new_type_error(&format!("{format_name} is not a valid GPUTextureFormat"))
                })?;
                let blend = match target_dict.get_member("blend", ec)? {
                    Some(blend_value) if !Types::value_is_undefined(&blend_value) => {
                        let blend_dict = convert_js_to_dictionary(&blend_value, ec)?;
                        let parse_component =
                            |name: &str,
                             ec: &mut dyn ExecutionContext<Types>|
                             -> Completion<BlendComponent, Types> {
                                let Some(component_value) = blend_dict.get_member(name, ec)? else {
                                    return Ok(BlendComponent::REPLACE);
                                };
                                let component_dict =
                                    convert_js_to_dictionary(&component_value, ec)?;
                                let src_name =
                                    member_enum_string(&component_dict, "srcFactor", "one", ec)?;
                                let dst_name =
                                    member_enum_string(&component_dict, "dstFactor", "zero", ec)?;
                                let op_name =
                                    member_enum_string(&component_dict, "operation", "add", ec)?;
                                let kebab = |value: &str| -> String {
                                    let mut out = String::new();
                                    for (i, ch) in value.chars().enumerate() {
                                        if ch.is_ascii_uppercase() {
                                            if i > 0 {
                                                out.push('-');
                                            }
                                            out.extend(ch.to_lowercase());
                                        } else {
                                            out.push(ch);
                                        }
                                    }
                                    out
                                };
                                Ok(BlendComponent {
                                    src_factor: blend_factor_by_name(&kebab(&src_name))
                                        .ok_or_else(|| ec.new_type_error("invalid srcFactor"))?,
                                    dst_factor: blend_factor_by_name(&dst_name)
                                        .or_else(|| blend_factor_by_name(&kebab(&dst_name)))
                                        .ok_or_else(|| ec.new_type_error("invalid dstFactor"))?,
                                    operation: blend_operation_by_name(&op_name).ok_or_else(
                                        || ec.new_type_error("invalid blend operation"),
                                    )?,
                                })
                            };
                        Some(BlendState {
                            color: parse_component("color", ec)?,
                            alpha: parse_component("alpha", ec)?,
                        })
                    }
                    _ => None,
                };
                let write_mask_bits = match target_dict.get_member("writeMask", ec)? {
                    Some(v) => enforce_range_unsigned_long(&v, ec)?,
                    None => 0xF,
                };
                Ok(Some(ColorTargetState {
                    format,
                    blend,
                    write_mask: ColorWrites::from_bits_retain(write_mask_bits),
                }))
            })?;
            Some(FragmentStateData {
                module,
                entry_point,
                constants,
                targets,
            })
        }
        _ => None,
    };
    let primitive = match dict.get_member("primitive", ec)? {
        Some(primitive_value) => {
            let primitive_dict = convert_js_to_dictionary(&primitive_value, ec)?;
            let topology_name =
                member_enum_string(&primitive_dict, "topology", "triangle-list", ec)?;
            let topology = match topology_name.as_str() {
                "point-list" => PrimitiveTopology::PointList,
                "line-list" => PrimitiveTopology::LineList,
                "line-strip" => PrimitiveTopology::LineStrip,
                "triangle-list" => PrimitiveTopology::TriangleList,
                "triangle-strip" => PrimitiveTopology::TriangleStrip,
                _ => return Err(ec.new_type_error("invalid GPUPrimitiveTopology")),
            };
            let strip_index_format = match primitive_dict.get_member("stripIndexFormat", ec)? {
                Some(v) => {
                    let name = ec.to_rust_string(v)?;
                    Some(match name.as_str() {
                        "uint16" => IndexFormat::Uint16,
                        "uint32" => IndexFormat::Uint32,
                        _ => return Err(ec.new_type_error("invalid GPUIndexFormat")),
                    })
                }
                None => None,
            };
            let front_face = match primitive_dict.get_member("frontFace", ec)? {
                Some(v) => {
                    let name = ec.to_rust_string(v)?;
                    match name.as_str() {
                        "ccw" => FrontFace::Ccw,
                        "cw" => FrontFace::Cw,
                        _ => return Err(ec.new_type_error("invalid GPUFrontFace")),
                    }
                }
                None => FrontFace::Ccw,
            };
            let cull_mode = match primitive_dict.get_member("cullMode", ec)? {
                Some(v) => {
                    let name = ec.to_rust_string(v)?;
                    match name.as_str() {
                        "none" => None,
                        "front" => Some(Face::Front),
                        "back" => Some(Face::Back),
                        _ => return Err(ec.new_type_error("invalid GPUCullMode")),
                    }
                }
                None => None,
            };
            let unclipped_depth = member_bool(&primitive_dict, "unclippedDepth", false, ec)?;
            PrimitiveState {
                topology,
                strip_index_format,
                front_face,
                cull_mode,
                unclipped_depth,
                polygon_mode: PolygonMode::Fill,
                conservative: false,
            }
        }
        None => PrimitiveState::default(),
    };
    let depth_stencil = match dict.get_member("depthStencil", ec)? {
        Some(depth_value) if !Types::value_is_undefined(&depth_value) => {
            let depth_dict = convert_js_to_dictionary(&depth_value, ec)?;
            let format_name = member_enum_string(&depth_dict, "format", "", ec)?;
            let format = texture_format_by_name(&format_name).ok_or_else(|| {
                ec.new_type_error(&format!("{format_name} is not a valid GPUTextureFormat"))
            })?;
            let depth_write_enabled = match depth_dict.get_member("depthWriteEnabled", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => Some(ec.to_boolean(&v)),
                _ => None,
            };
            let depth_compare = match depth_dict.get_member("depthCompare", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => {
                    Some(parse_compare_function(&ec.to_rust_string(v)?, ec)?)
                }
                _ => None,
            };
            let front =
                parse_stencil_face(depth_dict.get_member("stencilFront", ec)?.as_ref(), ec)?;
            let back = parse_stencil_face(depth_dict.get_member("stencilBack", ec)?.as_ref(), ec)?;
            let read_mask = match depth_dict.get_member("stencilReadMask", ec)? {
                Some(v) => enforce_range_unsigned_long(&v, ec)?,
                None => u32::MAX,
            };
            let write_mask = match depth_dict.get_member("stencilWriteMask", ec)? {
                Some(v) => enforce_range_unsigned_long(&v, ec)?,
                None => u32::MAX,
            };
            let constant = match depth_dict.get_member("depthBias", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => ec.to_number(v.clone())? as i32,
                _ => 0,
            };
            let slope_scale = match depth_dict.get_member("depthBiasSlopeScale", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => ec.to_number(v.clone())? as f32,
                _ => 0.0,
            };
            let clamp = match depth_dict.get_member("depthBiasClamp", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => ec.to_number(v.clone())? as f32,
                _ => 0.0,
            };
            let bias = DepthBiasState {
                constant,
                slope_scale,
                clamp,
            };
            Some(DepthStencilState {
                format,
                depth_write_enabled,
                depth_compare,
                stencil: StencilState {
                    front,
                    back,
                    read_mask,
                    write_mask,
                },
                bias,
            })
        }
        _ => None,
    };
    let multisample = match dict.get_member("multisample", ec)? {
        Some(ms_value) if !Types::value_is_undefined(&ms_value) => {
            let ms_dict = convert_js_to_dictionary(&ms_value, ec)?;
            let count = match ms_dict.get_member("count", ec)? {
                Some(v) => enforce_range_unsigned_long(&v, ec)?,
                None => 1,
            };
            let mask = match ms_dict.get_member("mask", ec)? {
                Some(v) => enforce_range_unsigned_long(&v, ec)? as u64,
                None => u32::MAX as u64,
            };
            let alpha_to_coverage_enabled =
                member_bool(&ms_dict, "alphaToCoverageEnabled", false, ec)?;
            MultisampleState {
                count,
                mask,
                alpha_to_coverage_enabled,
            }
        }
        _ => MultisampleState::default(),
    };
    Ok(RenderPipelineDescriptor {
        label,
        layout,
        vertex: VertexStateData {
            module,
            entry_point,
            constants: vertex_constants,
            buffers,
        },
        fragment,
        primitive,
        depth_stencil,
        multisample,
    })
}

fn texture_view_id_from_value(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<ObjectId, Types> {
    let object = Types::value_as_object(value)
        .ok_or_else(|| ec.new_type_error("expected GPUTextureView or GPUTexture"))?;
    if let Some(view) = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuTextureView>().cloned())
    {
        return Ok(view.handle.id());
    }
    if let Some(texture) = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuTexture>().cloned())
    {
        return texture.default_view_id(ec);
    }
    Err(ec.new_type_error("expected GPUTextureView or GPUTexture"))
}

fn convert_gpu_color(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Color, Types> {
    if Types::value_as_object(value).is_some() {
        let iterator_key = ec.property_key_from_well_known_symbol("iterator");
        let iterator_method = ec.get_method(value.clone(), iterator_key)?;
        if iterator_method.is_some() {
            let components = convert_js_to_sequence(value.clone(), ec, |item, ec| {
                let number = ec.to_number(item)?;
                if !number.is_finite() {
                    return Err(ec.new_type_error("color component must be finite"));
                }
                Ok(number)
            })?;
            return Ok(Color {
                r: components.first().copied().unwrap_or(0.0),
                g: components.get(1).copied().unwrap_or(0.0),
                b: components.get(2).copied().unwrap_or(0.0),
                a: components.get(3).copied().unwrap_or(1.0),
            });
        }
        let dict = convert_js_to_dictionary(value, ec)?;
        let channel =
            |name: &str, ec: &mut dyn ExecutionContext<Types>| -> Completion<f64, Types> {
                let channel_value = dict
                    .get_member(name, ec)?
                    .ok_or_else(|| ec.new_type_error(&format!("GPUColorDict is missing {name}")))?;
                let number = ec.to_number(channel_value)?;
                if !number.is_finite() {
                    return Err(ec.new_type_error("color component must be finite"));
                }
                Ok(number)
            };
        return Ok(Color {
            r: channel("r", ec)?,
            g: channel("g", ec)?,
            b: channel("b", ec)?,
            a: channel("a", ec)?,
        });
    }
    Err(ec.new_type_error("expected GPUColor"))
}

fn convert_render_pass_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<RenderPassDescriptorData, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let attachments_value = required_member(&dict, "colorAttachments", ec)?;
    let color_attachments = convert_js_to_sequence(attachments_value, ec, |item, ec| {
        if Types::value_is_null(&item) || Types::value_is_undefined(&item) {
            return Ok(None);
        }
        let attachment_dict = convert_js_to_dictionary(&item, ec)?;
        let view_value = required_member(&attachment_dict, "view", ec)?;
        let view = texture_view_id_from_value(&view_value, ec)?;
        let resolve_target = match attachment_dict.get_member("resolveTarget", ec)? {
            Some(v) if !Types::value_is_null(&v) && !Types::value_is_undefined(&v) => {
                Some(texture_view_id_from_value(&v, ec)?)
            }
            _ => None,
        };
        let depth_slice = match attachment_dict.get_member("depthSlice", ec)? {
            Some(v) if !Types::value_is_undefined(&v) => Some(enforce_range_unsigned_long(&v, ec)?),
            _ => None,
        };
        let clear_value = match attachment_dict.get_member("clearValue", ec)? {
            Some(v) if !Types::value_is_undefined(&v) => convert_gpu_color(&v, ec)?,
            _ => Color::TRANSPARENT,
        };
        let load_op = match member_enum_string(&attachment_dict, "loadOp", "load", ec)?.as_str() {
            "load" => LoadOp::Load,
            "clear" => LoadOp::Clear(()),
            _ => return Err(ec.new_type_error("invalid GPULoadOp")),
        };
        let store_op = match member_enum_string(&attachment_dict, "storeOp", "store", ec)?.as_str()
        {
            "store" => StoreOp::Store,
            "discard" => StoreOp::Discard,
            _ => return Err(ec.new_type_error("invalid GPUStoreOp")),
        };
        Ok(Some(ColorAttachmentData {
            view,
            resolve_target,
            depth_slice,
            clear_value,
            load_op,
            store_op,
        }))
    })?;
    let depth_stencil_attachment = match dict.get_member("depthStencilAttachment", ec)? {
        Some(v) if !Types::value_is_null(&v) && !Types::value_is_undefined(&v) => {
            let ds_dict = convert_js_to_dictionary(&v, ec)?;
            let view_value = required_member(&ds_dict, "view", ec)?;
            let view = texture_view_id_from_value(&view_value, ec)?;
            let depth_clear_value = match ds_dict.get_member("depthClearValue", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => ec.to_number(v.clone())? as f32,
                _ => f32::NAN,
            };
            let stencil_clear_value = match ds_dict.get_member("stencilClearValue", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => enforce_range_unsigned_long(&v, ec)?,
                _ => 0,
            };
            let depth_read_only = member_bool(&ds_dict, "depthReadOnly", false, ec)?;
            let stencil_read_only = member_bool(&ds_dict, "stencilReadOnly", false, ec)?;
            let parse_op = |name: &str,
                            ec: &mut dyn ExecutionContext<Types>|
             -> Completion<Option<LoadOp<()>>, Types> {
                match ds_dict.get_member(name, ec)? {
                    Some(v) if !Types::value_is_undefined(&v) => {
                        Ok(Some(match ec.to_rust_string(v)?.as_str() {
                            "load" => LoadOp::Load,
                            "clear" => LoadOp::Clear(()),
                            _ => return Err(ec.new_type_error("invalid GPULoadOp")),
                        }))
                    }
                    _ => Ok(None),
                }
            };
            let parse_store = |name: &str,
                               ec: &mut dyn ExecutionContext<Types>|
             -> Completion<Option<StoreOp>, Types> {
                match ds_dict.get_member(name, ec)? {
                    Some(v) if !Types::value_is_undefined(&v) => {
                        Ok(Some(match ec.to_rust_string(v)?.as_str() {
                            "store" => StoreOp::Store,
                            "discard" => StoreOp::Discard,
                            _ => return Err(ec.new_type_error("invalid GPUStoreOp")),
                        }))
                    }
                    _ => Ok(None),
                }
            };
            let depth_load_op = parse_op("depthLoadOp", ec)?;
            let depth_store_op = parse_store("depthStoreOp", ec)?;
            let stencil_load_op = parse_op("stencilLoadOp", ec)?;
            let stencil_store_op = parse_store("stencilStoreOp", ec)?;
            Some(DepthStencilAttachmentData {
                view,
                depth_clear_value,
                depth_load_op,
                depth_store_op,
                stencil_clear_value,
                stencil_load_op,
                stencil_store_op,
                depth_read_only,
                stencil_read_only,
            })
        }
        _ => None,
    };
    let occlusion_query_set = match dict.get_member("occlusionQuerySet", ec)? {
        Some(v) if !Types::value_is_null(&v) && !Types::value_is_undefined(&v) => {
            Some(object_id_of::<GpuQuerySet>(&v, ec, "GPUQuerySet", |set| {
                set.handle.id()
            })?)
        }
        _ => None,
    };
    let timestamp_writes = match dict.get_member("timestampWrites", ec)? {
        Some(v) if !Types::value_is_null(&v) && !Types::value_is_undefined(&v) => {
            let tw_dict = convert_js_to_dictionary(&v, ec)?;
            let qs_value = required_member(&tw_dict, "querySet", ec)?;
            let query_set =
                object_id_of::<GpuQuerySet>(&qs_value, ec, "GPUQuerySet", |set| set.handle.id())?;
            let beginning = match tw_dict.get_member("beginningOfPassWriteIndex", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => {
                    Some(enforce_range_unsigned_long(&v, ec)?)
                }
                _ => None,
            };
            let end = match tw_dict.get_member("endOfPassWriteIndex", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => {
                    Some(enforce_range_unsigned_long(&v, ec)?)
                }
                _ => None,
            };
            Some(RenderPassTimestampWritesData {
                query_set,
                beginning_of_pass_write_index: beginning,
                end_of_pass_write_index: end,
            })
        }
        _ => None,
    };
    let max_draw_count = match dict.get_member("maxDrawCount", ec)? {
        Some(v) if !Types::value_is_undefined(&v) => convert_js_to_unsigned_long_long(&v, ec)?,
        _ => 50_000_000,
    };
    Ok(RenderPassDescriptorData {
        label,
        color_attachments,
        depth_stencil_attachment,
        occlusion_query_set,
        timestamp_writes,
        max_draw_count,
    })
}

fn convert_texel_copy_texture_info(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<TexelCopyTextureInfo<ObjectId>, Types> {
    let dict = convert_js_to_dictionary(value, ec)?;
    let texture_value = required_member(&dict, "texture", ec)?;
    let texture = object_id_of::<GpuTexture>(&texture_value, ec, "GPUTexture", |texture| {
        texture.handle.id()
    })?;
    let mip_level = match dict.get_member("mipLevel", ec)? {
        Some(v) => enforce_range_unsigned_long(&v, ec)?,
        None => 0,
    };
    let origin = convert_origin3d(dict.get_member("origin", ec)?.as_ref(), ec)?;
    let aspect = match dict.get_member("aspect", ec)? {
        Some(v) => {
            match convert_js_to_enumeration(v, &["all", "stencil-only", "depth-only"], ec)? {
                0 => TextureAspect::All,
                1 => TextureAspect::StencilOnly,
                _ => TextureAspect::DepthOnly,
            }
        }
        None => TextureAspect::All,
    };
    Ok(TexelCopyTextureInfo {
        texture,
        mip_level,
        origin,
        aspect,
    })
}

fn convert_texel_copy_buffer_info(
    value: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<TexelCopyBufferInfo<ObjectId>, Types> {
    let dict = convert_js_to_dictionary(value, ec)?;
    let buffer_value = required_member(&dict, "buffer", ec)?;
    let buffer = buffer_id_from_value(&buffer_value, ec)?;
    let offset = match dict.get_member("offset", ec)? {
        Some(v) => convert_js_to_unsigned_long_long(&v, ec)?,
        None => 0,
    };
    let bytes_per_row = match dict.get_member("bytesPerRow", ec)? {
        Some(v) if !Types::value_is_undefined(&v) => Some(enforce_range_unsigned_long(&v, ec)?),
        _ => None,
    };
    let rows_per_image = match dict.get_member("rowsPerImage", ec)? {
        Some(v) if !Types::value_is_undefined(&v) => Some(enforce_range_unsigned_long(&v, ec)?),
        _ => None,
    };
    Ok(TexelCopyBufferInfo {
        buffer,
        layout: TexelCopyBufferLayout {
            offset,
            bytes_per_row,
            rows_per_image,
        },
    })
}

fn convert_error_filter(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<ErrorFilter, Types> {
    let value = value
        .cloned()
        .ok_or_else(|| ec.new_type_error("missing error filter"))?;
    let label = ec.to_rust_string(value)?;
    match label.as_str() {
        "validation" => Ok(ErrorFilter::Validation),
        "out-of-memory" => Ok(ErrorFilter::OutOfMemory),
        "internal" => Ok(ErrorFilter::Internal),
        _ => Err(ec.new_type_error("invalid GPUErrorFilter")),
    }
}

// ── Graphite-style setlike helpers ──────────────────────────────────────────

trait SetLikeSource {
    fn setlike_values(&self) -> Vec<String>;
    fn setlike_size(&self) -> usize;
    fn setlike_has(&self, value: &str) -> bool;
}

impl SetLikeSource for GpuSupportedFeatures {
    fn setlike_values(&self) -> Vec<String> {
        self.values()
    }
    fn setlike_size(&self) -> usize {
        self.size()
    }
    fn setlike_has(&self, value: &str) -> bool {
        self.has(value.to_owned())
    }
}

impl SetLikeSource for WgslLanguageFeatures {
    fn setlike_values(&self) -> Vec<String> {
        self.values()
    }
    fn setlike_size(&self) -> usize {
        self.size()
    }
    fn setlike_has(&self, value: &str) -> bool {
        self.has(value.to_owned())
    }
}

fn array_iterator(
    values: JsObject,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let value = Types::value_from_object(values);
    let key = ec.property_key_from_well_known_symbol("iterator");
    let method_value = ExecutionContext::get(
        ec,
        Types::value_as_object(&value).unwrap_or_else(|| ec.realm_global_object()),
        key,
    )?;
    let method_object = Types::value_as_object(&method_value)
        .ok_or_else(|| ec.new_type_error("array iterator is not callable"))?;
    ec.call(&method_object, &value, &[])
}

fn strings_to_array(
    values: Vec<String>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsObject, Types> {
    let array = ec.create_empty_array();
    for value in values {
        let js_value = string_value(ec, &value);
        ec.array_push(&array, js_value)?;
    }
    Ok(array)
}

fn setlike_size<T: SetLikeSource + Clone + 'static>(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let value = downcast::<T>(this, ec, "setlike")?;
    Ok(ec.value_from_number(value.setlike_size() as f64))
}

fn setlike_has<T: SetLikeSource + Clone + 'static>(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let value = downcast::<T>(this, ec, "setlike")?;
    let undefined = ec.value_undefined();
    let name = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    Ok(ec.value_from_bool(value.setlike_has(&name)))
}

fn setlike_values<T: SetLikeSource + Clone + 'static>(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let value = downcast::<T>(this, ec, "setlike")?;
    let array = strings_to_array(value.setlike_values(), ec)?;
    array_iterator(array, ec)
}

fn setlike_keys<T: SetLikeSource + Clone + 'static>(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    setlike_values::<T>(this, args, ec)
}

fn setlike_entries<T: SetLikeSource + Clone + 'static>(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let value = downcast::<T>(this, ec, "setlike")?;
    let array = ec.create_empty_array();
    for name in value.setlike_values() {
        let pair = ec.create_empty_array();
        let js = string_value(ec, &name);
        ec.array_push(&pair, js.clone())?;
        ec.array_push(&pair, js)?;
        ec.array_push(&array, Types::value_from_object(pair))?;
    }
    array_iterator(array, ec)
}

fn setlike_for_each<T: SetLikeSource + Clone + 'static>(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let value = downcast::<T>(this, ec, "setlike")?;
    let undefined = ec.value_undefined();
    let callback_value = args.first().cloned().unwrap_or_else(|| undefined.clone());
    let callback = callback_function_value(&callback_value, ec)?;
    let this_arg = args.get(1).cloned().unwrap_or(undefined);
    let this_value = this.clone();
    for name in value.setlike_values() {
        let js = string_value(ec, &name);
        invoke_callback_function(
            ec,
            &callback,
            &[js.clone(), js, this_value.clone()],
            ExceptionBehavior::Rethrow,
            Some(&this_arg),
        )?;
    }
    Ok(ec.value_undefined())
}

fn define_setlike_iterator(
    proto: &JsObject,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    let proto_value = Types::value_from_object(proto.clone());
    let values_key = ec.property_key_from_str("values");
    let values_value = ExecutionContext::get(ec, proto.clone(), values_key)?;
    let iterator_key = ec.property_key_from_well_known_symbol("iterator");
    let descriptor = js_engine::records::PropertyDescriptor::<Types> {
        value: Some(values_value),
        writable: Some(true),
        enumerable: Some(false),
        configurable: Some(true),
        get: None,
        set: None,
    };
    ec.define_property_or_throw(proto.clone(), iterator_key, descriptor)?;
    let _ = proto_value;
    Ok(())
}

fn define_setlike_members<T: SetLikeSource + Clone + 'static>(
    def: &mut InterfaceDefinition<Types>,
) {
    attribute!(def, "size", setlike_size::<T>);
    operation!(def, "has", 1, setlike_has::<T>);
    operation!(def, "values", 0, setlike_values::<T>);
    operation!(def, "keys", 0, setlike_keys::<T>);
    operation!(def, "entries", 0, setlike_entries::<T>);
    operation!(def, "forEach", 1, setlike_for_each::<T>);
}

// ── Interfaces ─────────────────────────────────────────────────────────────

impl WebIdlInterface<Types> for Gpu {
    const NAME: &'static str = "GPU";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        operation!(def, "requestAdapter", 0, request_adapter, promise);
        operation!(
            def,
            "getPreferredCanvasFormat",
            0,
            get_preferred_canvas_format
        );
        attribute!(def, "wgslLanguageFeatures", get_wgsl_language_features);
    }
}

fn request_adapter(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let gpu = downcast::<Gpu>(this, ec, "GPU")?;
    let options = convert_adapter_options(args.first(), ec)?;
    gpu.request_adapter(options, ec)
}

fn get_preferred_canvas_format(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let gpu = downcast::<Gpu>(this, ec, "GPU")?;
    Ok(string_value(ec, &gpu.get_preferred_canvas_format()))
}

fn get_wgsl_language_features(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let gpu = downcast::<Gpu>(this, ec, "GPU")?;
    cached_interface(ec, String::from("wgsl-language-features"), |_ec| {
        Ok(gpu.wgsl_language_features())
    })
}

impl WebIdlInterface<Types> for GpuAdapter {
    const NAME: &'static str = "GPUAdapter";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "features", get_adapter_features);
        attribute!(def, "limits", get_adapter_limits);
        attribute!(def, "info", get_adapter_info);
        operation!(def, "requestDevice", 0, adapter_request_device, promise);
    }
}

fn get_adapter_features(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let adapter = downcast::<GpuAdapter>(this, ec, "GPUAdapter")?;
    let key = format!("adapter-features:{}", adapter.adapter.0);
    cached_interface(ec, key, |_ec| Ok(adapter.features()))
}

fn get_adapter_limits(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let adapter = downcast::<GpuAdapter>(this, ec, "GPUAdapter")?;
    let key = format!("adapter-limits:{}", adapter.adapter.0);
    cached_interface(ec, key, |_ec| Ok(adapter.limits()))
}

fn get_adapter_info(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let adapter = downcast::<GpuAdapter>(this, ec, "GPUAdapter")?;
    let key = format!("adapter-info:{}", adapter.adapter.0);
    cached_interface(ec, key, |_ec| Ok(adapter.adapter_info()))
}

fn adapter_request_device(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let adapter = downcast::<GpuAdapter>(this, ec, "GPUAdapter")?;
    let descriptor = convert_device_descriptor(args.first(), ec)?;
    adapter.request_device(descriptor, ec)
}

impl WebIdlInterface<Types> for GpuSupportedFeatures {
    const NAME: &'static str = "GPUSupportedFeatures";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_setlike_members::<Self>(def);
    }

    fn define_prototype_extras(
        proto: &JsObject,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        define_setlike_iterator(proto, ec)
    }
}

impl WebIdlInterface<Types> for WgslLanguageFeatures {
    const NAME: &'static str = "WGSLLanguageFeatures";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_setlike_members::<Self>(def);
    }

    fn define_prototype_extras(
        proto: &JsObject,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        define_setlike_iterator(proto, ec)
    }
}

impl WebIdlInterface<Types> for GpuSupportedLimits {
    const NAME: &'static str = "GPUSupportedLimits";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_limit_attributes(def);
    }
}

macro_rules! limit_attribute {
    ($def:ident, $fn_name:ident, $member:literal, $method:ident) => {
        fn $fn_name(
            this: &JsValue,
            _args: &[JsValue],
            ec: &mut dyn ExecutionContext<Types>,
        ) -> Completion<JsValue, Types> {
            let limits = downcast::<GpuSupportedLimits>(this, ec, "GPUSupportedLimits")?;
            let value = limits.$method();
            Ok(ec.value_from_number(value as f64))
        }
        attribute!($def, $member, $fn_name);
    };
}

fn define_limit_attributes(def: &mut InterfaceDefinition<Types>) {
    limit_attribute!(
        def,
        get_max_texture_dimension_1d,
        "maxTextureDimension1D",
        max_texture_dimension_1d
    );
    limit_attribute!(
        def,
        get_max_texture_dimension_2d,
        "maxTextureDimension2D",
        max_texture_dimension_2d
    );
    limit_attribute!(
        def,
        get_max_texture_dimension_3d,
        "maxTextureDimension3D",
        max_texture_dimension_3d
    );
    limit_attribute!(
        def,
        get_max_texture_array_layers,
        "maxTextureArrayLayers",
        max_texture_array_layers
    );
    limit_attribute!(def, get_max_bind_groups, "maxBindGroups", max_bind_groups);
    limit_attribute!(
        def,
        get_max_bind_groups_plus_vertex_buffers,
        "maxBindGroupsPlusVertexBuffers",
        max_bind_groups_plus_vertex_buffers
    );
    limit_attribute!(
        def,
        get_max_immediate_size,
        "maxImmediateSize",
        max_immediate_size
    );
    limit_attribute!(
        def,
        get_max_bindings_per_bind_group,
        "maxBindingsPerBindGroup",
        max_bindings_per_bind_group
    );
    limit_attribute!(
        def,
        get_max_dynamic_uniform_buffers_per_pipeline_layout,
        "maxDynamicUniformBuffersPerPipelineLayout",
        max_dynamic_uniform_buffers_per_pipeline_layout
    );
    limit_attribute!(
        def,
        get_max_dynamic_storage_buffers_per_pipeline_layout,
        "maxDynamicStorageBuffersPerPipelineLayout",
        max_dynamic_storage_buffers_per_pipeline_layout
    );
    limit_attribute!(
        def,
        get_max_sampled_textures_per_shader_stage,
        "maxSampledTexturesPerShaderStage",
        max_sampled_textures_per_shader_stage
    );
    limit_attribute!(
        def,
        get_max_samplers_per_shader_stage,
        "maxSamplersPerShaderStage",
        max_samplers_per_shader_stage
    );
    limit_attribute!(
        def,
        get_max_storage_buffers_per_shader_stage,
        "maxStorageBuffersPerShaderStage",
        max_storage_buffers_per_shader_stage
    );
    limit_attribute!(
        def,
        get_max_storage_buffers_in_vertex_stage,
        "maxStorageBuffersInVertexStage",
        max_storage_buffers_in_vertex_stage
    );
    limit_attribute!(
        def,
        get_max_storage_buffers_in_fragment_stage,
        "maxStorageBuffersInFragmentStage",
        max_storage_buffers_in_fragment_stage
    );
    limit_attribute!(
        def,
        get_max_storage_textures_per_shader_stage,
        "maxStorageTexturesPerShaderStage",
        max_storage_textures_per_shader_stage
    );
    limit_attribute!(
        def,
        get_max_storage_textures_in_vertex_stage,
        "maxStorageTexturesInVertexStage",
        max_storage_textures_in_vertex_stage
    );
    limit_attribute!(
        def,
        get_max_storage_textures_in_fragment_stage,
        "maxStorageTexturesInFragmentStage",
        max_storage_textures_in_fragment_stage
    );
    limit_attribute!(
        def,
        get_max_uniform_buffers_per_shader_stage,
        "maxUniformBuffersPerShaderStage",
        max_uniform_buffers_per_shader_stage
    );
    limit_attribute!(
        def,
        get_max_uniform_buffer_binding_size,
        "maxUniformBufferBindingSize",
        max_uniform_buffer_binding_size
    );
    limit_attribute!(
        def,
        get_max_storage_buffer_binding_size,
        "maxStorageBufferBindingSize",
        max_storage_buffer_binding_size
    );
    limit_attribute!(
        def,
        get_min_uniform_buffer_offset_alignment,
        "minUniformBufferOffsetAlignment",
        min_uniform_buffer_offset_alignment
    );
    limit_attribute!(
        def,
        get_min_storage_buffer_offset_alignment,
        "minStorageBufferOffsetAlignment",
        min_storage_buffer_offset_alignment
    );
    limit_attribute!(
        def,
        get_max_vertex_buffers,
        "maxVertexBuffers",
        max_vertex_buffers
    );
    limit_attribute!(def, get_max_buffer_size, "maxBufferSize", max_buffer_size);
    limit_attribute!(
        def,
        get_max_vertex_attributes,
        "maxVertexAttributes",
        max_vertex_attributes
    );
    limit_attribute!(
        def,
        get_max_vertex_buffer_array_stride,
        "maxVertexBufferArrayStride",
        max_vertex_buffer_array_stride
    );
    limit_attribute!(
        def,
        get_max_inter_stage_shader_variables,
        "maxInterStageShaderVariables",
        max_inter_stage_shader_variables
    );
    limit_attribute!(
        def,
        get_max_color_attachments,
        "maxColorAttachments",
        max_color_attachments
    );
    limit_attribute!(
        def,
        get_max_color_attachment_bytes_per_sample,
        "maxColorAttachmentBytesPerSample",
        max_color_attachment_bytes_per_sample
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_storage_size,
        "maxComputeWorkgroupStorageSize",
        max_compute_workgroup_storage_size
    );
    limit_attribute!(
        def,
        get_max_compute_invocations_per_workgroup,
        "maxComputeInvocationsPerWorkgroup",
        max_compute_invocations_per_workgroup
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_size_x,
        "maxComputeWorkgroupSizeX",
        max_compute_workgroup_size_x
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_size_y,
        "maxComputeWorkgroupSizeY",
        max_compute_workgroup_size_y
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_size_z,
        "maxComputeWorkgroupSizeZ",
        max_compute_workgroup_size_z
    );
    limit_attribute!(
        def,
        get_max_compute_workgroups_per_dimension,
        "maxComputeWorkgroupsPerDimension",
        max_compute_workgroups_per_dimension
    );
}

macro_rules! adapter_info_string_getter {
    ($fn_name:ident, $method:ident) => {
        fn $fn_name(
            this: &JsValue,
            _args: &[JsValue],
            ec: &mut dyn ExecutionContext<Types>,
        ) -> Completion<JsValue, Types> {
            let info = downcast::<GpuAdapterInfo>(this, ec, "GPUAdapterInfo")?;
            Ok(string_value(ec, &info.$method()))
        }
    };
}

adapter_info_string_getter!(get_adapter_info_vendor, vendor);
adapter_info_string_getter!(get_adapter_info_architecture, architecture);
adapter_info_string_getter!(get_adapter_info_device, device);
adapter_info_string_getter!(get_adapter_info_description, description);

fn get_adapter_info_subgroup_min_size(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let info = downcast::<GpuAdapterInfo>(this, ec, "GPUAdapterInfo")?;
    Ok(ec.value_from_number(info.subgroup_min_size() as f64))
}
fn get_adapter_info_subgroup_max_size(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let info = downcast::<GpuAdapterInfo>(this, ec, "GPUAdapterInfo")?;
    Ok(ec.value_from_number(info.subgroup_max_size() as f64))
}
fn get_adapter_info_is_fallback(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let info = downcast::<GpuAdapterInfo>(this, ec, "GPUAdapterInfo")?;
    Ok(ec.value_from_bool(info.is_fallback_adapter()))
}

impl WebIdlInterface<Types> for GpuAdapterInfo {
    const NAME: &'static str = "GPUAdapterInfo";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "vendor", get_adapter_info_vendor);
        attribute!(def, "architecture", get_adapter_info_architecture);
        attribute!(def, "device", get_adapter_info_device);
        attribute!(def, "description", get_adapter_info_description);
        attribute!(def, "subgroupMinSize", get_adapter_info_subgroup_min_size);
        attribute!(def, "subgroupMaxSize", get_adapter_info_subgroup_max_size);
        attribute!(def, "isFallbackAdapter", get_adapter_info_is_fallback);
    }
}

impl WebIdlInterface<Types> for GpuDevice {
    const NAME: &'static str = "GPUDevice";

    fn parent_name() -> Option<&'static str> {
        Some("EventTarget")
    }

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuDevice>(def);
        attribute!(def, "features", get_device_features);
        attribute!(def, "limits", get_device_limits);
        attribute!(def, "adapterInfo", get_device_adapter_info);
        attribute!(def, "queue", get_device_queue);
        attribute!(def, "lost", get_device_lost);
        operation!(def, "destroy", 0, device_destroy);
        operation!(def, "createBuffer", 1, device_create_buffer);
        operation!(def, "createTexture", 1, device_create_texture);
        operation!(def, "createSampler", 0, device_create_sampler);
        operation!(def, "createShaderModule", 1, device_create_shader_module);
        operation!(def, "createBindGroup", 1, device_create_bind_group);
        operation!(
            def,
            "createBindGroupLayout",
            1,
            device_create_bind_group_layout
        );
        operation!(
            def,
            "createPipelineLayout",
            1,
            device_create_pipeline_layout
        );
        operation!(
            def,
            "createComputePipeline",
            1,
            device_create_compute_pipeline
        );
        operation!(
            def,
            "createComputePipelineAsync",
            1,
            device_create_compute_pipeline_async,
            promise
        );
        operation!(
            def,
            "createRenderPipeline",
            1,
            device_create_render_pipeline
        );
        operation!(def, "createQuerySet", 1, device_create_query_set);
        operation!(
            def,
            "createRenderBundleEncoder",
            1,
            device_create_render_bundle_encoder
        );
        operation!(
            def,
            "createRenderPipelineAsync",
            1,
            device_create_render_pipeline_async,
            promise
        );
        operation!(
            def,
            "createCommandEncoder",
            0,
            device_create_command_encoder
        );
        operation!(def, "pushErrorScope", 1, device_push_error_scope);
        operation!(def, "popErrorScope", 0, device_pop_error_scope, promise);
        define_on_uncaptured_error_attribute(def);
    }
}

fn define_on_uncaptured_error_attribute(def: &mut InterfaceDefinition<Types>) {
    fn get(
        this: &JsValue,
        _args: &[JsValue],
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        let object = Types::value_as_object(this)
            .ok_or_else(|| ec.new_type_error("event handler receiver is not an object"))?;
        let Some(target) = event_target_from_js_object(ec, &object) else {
            return Ok(ec.value_null());
        };
        let callback = event_handler_idl_attribute_getter(&target, "uncapturederror", ec);
        Ok(callback
            .map(|callback| callback.to_js_value())
            .unwrap_or_else(|| ec.value_null()))
    }
    fn set(
        this: &JsValue,
        args: &[JsValue],
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        let object = Types::value_as_object(this)
            .ok_or_else(|| ec.new_type_error("event handler receiver is not an object"))?;
        let undefined = ec.value_undefined();
        let callback = nullable_value(
            args.first().unwrap_or(&undefined),
            ec,
            callback_function_value,
        )?;
        let Some(target) = event_target_from_js_object(ec, &object) else {
            return Err(ec.new_type_error("receiver is not an EventTarget"));
        };
        event_handler_idl_attribute_setter(&target, "uncapturederror", callback, ec);
        Ok(ec.value_undefined())
    }
    def.add_attribute(AttributeDef {
        id: "onuncapturederror",
        getter: get,
        setter: Some(set),
        static_: false,
        unforgeable: false,
        promise_type: false,
        legacy_lenient_this: false,
        replaceable: false,
        put_forwards: None,
        legacy_lenient_setter: false,
        exposed: None,
    });
}

fn get_device_features(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let key = format!("device-features:{}", device.device.0);
    cached_interface(ec, key, |_ec| Ok(device.features()))
}
fn get_device_limits(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let key = format!("device-limits:{}", device.device.0);
    cached_interface(ec, key, |_ec| Ok(device.limits()))
}
fn get_device_adapter_info(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let key = format!("device-info:{}", device.device.0);
    cached_interface(ec, key, |_ec| Ok(device.adapter_info()))
}
fn get_device_queue(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let key = format!("device-queue:{}", device.device.0);
    cached_interface(ec, key, |ec| device.queue(ec))
}
fn get_device_lost(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    device.lost_promise(ec)
}
fn device_destroy(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    device.destroy(ec)?;
    Ok(ec.value_undefined())
}
fn device_create_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_buffer_descriptor(args.first(), ec)?;
    let buffer = device.create_buffer(descriptor, ec)?;
    wrap_interface(ec, buffer)
}
fn device_create_texture(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_texture_descriptor(args.first(), ec)?;
    let texture = device.create_texture(descriptor, ec)?;
    wrap_interface(ec, texture)
}
fn device_create_sampler(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_sampler_descriptor(args.first(), ec)?;
    let sampler = device.create_sampler(descriptor, ec)?;
    wrap_interface(ec, sampler)
}
fn device_create_bind_group_layout(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_bind_group_layout_descriptor(args.first(), ec)?;
    let layout = device.create_bind_group_layout(descriptor, ec)?;
    wrap_interface(ec, layout)
}
fn device_create_pipeline_layout(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_pipeline_layout_descriptor(args.first(), ec)?;
    let layout = device.create_pipeline_layout(descriptor, ec)?;
    wrap_interface(ec, layout)
}
fn device_create_query_set(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("createQuerySet requires a descriptor"))?;
    let dict = convert_js_to_dictionary(&descriptor_value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let ty_value = required_member(&dict, "type", ec)?;
    let ty_name = ec.to_rust_string(ty_value)?;
    let ty = match ty_name.as_str() {
        "occlusion" => QueryType::Occlusion,
        "timestamp" => QueryType::Timestamp,
        _ => return Err(ec.new_type_error("invalid GPUQueryType")),
    };
    let count_value = required_member(&dict, "count", ec)?;
    let count = enforce_range_unsigned_long(&count_value, ec)?;
    let query_set = device.create_query_set(QuerySetDescriptor { label, ty, count }, ec)?;
    wrap_interface(ec, query_set)
}
fn device_create_render_bundle_encoder(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let dict = dictionary(args.first(), ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let color_formats_value = required_member(&dict, "colorFormats", ec)?;
    let color_formats = convert_js_to_sequence(color_formats_value, ec, |item, ec| {
        if Types::value_is_null(&item) || Types::value_is_undefined(&item) {
            return Ok(None);
        }
        let name = ec.to_rust_string(item)?;
        texture_format_by_name(&name)
            .map(Some)
            .ok_or_else(|| ec.new_type_error(&format!("{name} is not a valid GPUTextureFormat")))
    })?;
    let depth_stencil_format = match dict.get_member("depthStencilFormat", ec)? {
        Some(value) if !Types::value_is_null(&value) && !Types::value_is_undefined(&value) => {
            let name = ec.to_rust_string(value)?;
            Some(texture_format_by_name(&name).ok_or_else(|| {
                ec.new_type_error(&format!("{name} is not a valid GPUTextureFormat"))
            })?)
        }
        _ => None,
    };
    let sample_count = match dict.get_member("sampleCount", ec)? {
        Some(value) if !Types::value_is_undefined(&value) => {
            enforce_range_unsigned_long(&value, ec)?
        }
        _ => 1,
    };
    let depth_read_only = member_bool(&dict, "depthReadOnly", false, ec)?;
    let stencil_read_only = member_bool(&dict, "stencilReadOnly", false, ec)?;
    let encoder = device.create_render_bundle_encoder(
        RenderBundleEncoderDescriptor {
            label,
            color_formats,
            depth_stencil_format,
            sample_count,
            depth_read_only,
            stencil_read_only,
        },
        ec,
    )?;
    wrap_interface(ec, encoder)
}
fn device_create_render_pipeline(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_render_pipeline_descriptor(args.first(), ec)?;
    let pipeline = device.create_render_pipeline(descriptor, ec)?;
    wrap_interface(ec, pipeline)
}
fn device_create_render_pipeline_async(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_render_pipeline_descriptor(args.first(), ec)?;
    device.create_render_pipeline_async(descriptor, ec)
}
fn device_create_shader_module(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_shader_module_descriptor(args.first(), ec)?;
    let module = device.create_shader_module(descriptor, ec)?;
    wrap_interface(ec, module)
}
fn device_create_bind_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_bind_group_descriptor(args.first(), ec)?;
    let group = device.create_bind_group(descriptor, ec)?;
    wrap_interface(ec, group)
}
fn device_create_compute_pipeline(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_compute_pipeline_descriptor(args.first(), ec)?;
    let pipeline = device.create_compute_pipeline(descriptor, ec)?;
    wrap_interface(ec, pipeline)
}
fn device_create_compute_pipeline_async(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_compute_pipeline_descriptor(args.first(), ec)?;
    device.create_compute_pipeline_async(descriptor, ec)
}
fn device_create_command_encoder(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let dict = dictionary(args.first(), ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let encoder = device.create_command_encoder(label, ec)?;
    wrap_interface(ec, encoder)
}
fn device_push_error_scope(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let filter = convert_error_filter(args.first(), ec)?;
    device.push_error_scope(filter, ec)?;
    Ok(ec.value_undefined())
}
fn device_pop_error_scope(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    device.pop_error_scope(ec)
}

impl WebIdlInterface<Types> for GpuQuerySet {
    const NAME: &'static str = "GPUQuerySet";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuQuerySet>(def);
        attribute!(def, "type", get_query_set_type);
        attribute!(def, "count", get_query_set_count);
        operation!(def, "destroy", 0, query_set_destroy);
    }
}
fn get_query_set_type(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let query_set = downcast::<GpuQuerySet>(this, ec, "GPUQuerySet")?;
    let name = match query_set.ty() {
        QueryType::Occlusion => "occlusion",
        _ => "timestamp",
    };
    Ok(string_value(ec, name))
}
fn get_query_set_count(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let query_set = downcast::<GpuQuerySet>(this, ec, "GPUQuerySet")?;
    Ok(ec.value_from_number(f64::from(query_set.count())))
}
fn query_set_destroy(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let query_set = downcast::<GpuQuerySet>(this, ec, "GPUQuerySet")?;
    query_set.destroy(ec)?;
    Ok(ec.value_undefined())
}

impl WebIdlInterface<Types> for GpuTexture {
    const NAME: &'static str = "GPUTexture";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuTexture>(def);
        attribute!(def, "width", get_texture_width);
        attribute!(def, "height", get_texture_height);
        attribute!(def, "depthOrArrayLayers", get_texture_depth_or_array_layers);
        attribute!(def, "mipLevelCount", get_texture_mip_level_count);
        attribute!(def, "sampleCount", get_texture_sample_count);
        attribute!(def, "dimension", get_texture_dimension);
        attribute!(def, "format", get_texture_format);
        attribute!(def, "usage", get_texture_usage);
        operation!(def, "createView", 0, texture_create_view);
        operation!(def, "destroy", 0, texture_destroy);
    }
}
fn get_texture_width(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    Ok(ec.value_from_number(f64::from(texture.width())))
}
fn get_texture_height(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    Ok(ec.value_from_number(f64::from(texture.height())))
}
fn get_texture_depth_or_array_layers(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    Ok(ec.value_from_number(f64::from(texture.depth_or_array_layers())))
}
fn get_texture_mip_level_count(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    Ok(ec.value_from_number(f64::from(texture.mip_level_count())))
}
fn get_texture_sample_count(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    Ok(ec.value_from_number(f64::from(texture.sample_count())))
}
fn get_texture_dimension(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    let dimension = match texture.dimension() {
        TextureDimension::D1 => "1d",
        TextureDimension::D2 => "2d",
        TextureDimension::D3 => "3d",
    };
    Ok(string_value(ec, dimension))
}
fn get_texture_format(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    let value = serde_json::to_value(texture.format()).unwrap_or(serde_json::Value::Null);
    let name = value.as_str().unwrap_or("rgba8unorm").to_owned();
    Ok(string_value(ec, &name))
}
fn get_texture_usage(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    Ok(ec.value_from_number(f64::from(texture.usage())))
}
fn texture_create_view(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    let (descriptor, swizzle) = convert_texture_view_descriptor(args.first(), ec)?;
    let view = texture.create_view(descriptor, swizzle, ec)?;
    wrap_interface(ec, view)
}
fn texture_destroy(
    this: &JsValue,
    _a: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let texture = downcast::<GpuTexture>(this, ec, "GPUTexture")?;
    texture.destroy(ec)?;
    Ok(ec.value_undefined())
}

impl WebIdlInterface<Types> for GpuTextureView {
    const NAME: &'static str = "GPUTextureView";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuTextureView>(def);
    }
}

impl WebIdlInterface<Types> for GpuSampler {
    const NAME: &'static str = "GPUSampler";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuSampler>(def);
    }
}

impl WebIdlInterface<Types> for GpuPipelineLayout {
    const NAME: &'static str = "GPUPipelineLayout";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuPipelineLayout>(def);
    }
}

impl WebIdlInterface<Types> for GpuRenderPipeline {
    const NAME: &'static str = "GPURenderPipeline";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuRenderPipeline>(def);
        operation!(
            def,
            "getBindGroupLayout",
            1,
            render_pipeline_get_bind_group_layout
        );
    }
}
fn render_pipeline_get_bind_group_layout(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pipeline = downcast::<GpuRenderPipeline>(this, ec, "GPURenderPipeline")?;
    let index_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("getBindGroupLayout requires an index"))?;
    let index = enforce_range_unsigned_long(&index_value, ec)?;
    let layout = pipeline.get_bind_group_layout(index, ec)?;
    wrap_interface(ec, layout)
}

impl WebIdlInterface<Types> for GpuBuffer {
    const NAME: &'static str = "GPUBuffer";

    fn secure_context() -> bool {
        true
    }

    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuBuffer>(def);
        attribute!(def, "size", get_buffer_size);
        attribute!(def, "usage", get_buffer_usage);
        attribute!(def, "mapState", get_buffer_map_state);
        operation!(def, "mapAsync", 1, buffer_map_async, promise);
        operation!(def, "getMappedRange", 0, buffer_get_mapped_range);
        operation!(def, "unmap", 0, buffer_unmap);
        operation!(def, "destroy", 0, buffer_destroy);
    }
}

fn get_buffer_size(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    Ok(ec.value_from_number(buffer.size() as f64))
}
fn get_buffer_usage(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    Ok(ec.value_from_number(buffer.usage() as f64))
}
fn get_buffer_map_state(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    Ok(string_value(ec, buffer.map_state()))
}
fn buffer_map_async(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    let mode_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("mapAsync requires a mode"))?;
    let mode_flags = enforce_range_unsigned_long(&mode_value, ec)?;
    let offset = optional_u64_arg(args, 1, ec)?;
    let size = optional_u64_arg(args, 2, ec)?;
    buffer.map_async(mode_flags, offset.unwrap_or(0), size, ec)
}
fn buffer_get_mapped_range(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    let offset = optional_u64_arg(args, 0, ec)?;
    let size = optional_u64_arg(args, 1, ec)?;
    buffer.get_mapped_range(offset, size, ec)
}
fn buffer_unmap(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    buffer.unmap(ec)?;
    Ok(ec.value_undefined())
}
fn buffer_destroy(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let buffer = downcast::<GpuBuffer>(this, ec, "GPUBuffer")?;
    buffer.destroy(ec)?;
    Ok(ec.value_undefined())
}

pub(crate) struct GpuBufferUsageNamespace;
impl WebIdlNamespace<Types> for GpuBufferUsageNamespace {
    const NAME: &'static str = "GPUBufferUsage";
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        def.add_constant(ConstantDef::number("MAP_READ", 0x0001 as f64));
        def.add_constant(ConstantDef::number("MAP_WRITE", 0x0002 as f64));
        def.add_constant(ConstantDef::number("COPY_SRC", 0x0004 as f64));
        def.add_constant(ConstantDef::number("COPY_DST", 0x0008 as f64));
        def.add_constant(ConstantDef::number("INDEX", 0x0010 as f64));
        def.add_constant(ConstantDef::number("VERTEX", 0x0020 as f64));
        def.add_constant(ConstantDef::number("UNIFORM", 0x0040 as f64));
        def.add_constant(ConstantDef::number("STORAGE", 0x0080 as f64));
        def.add_constant(ConstantDef::number("INDIRECT", 0x0100 as f64));
        def.add_constant(ConstantDef::number("QUERY_RESOLVE", 0x0200 as f64));
    }
}
pub(crate) struct GpuMapModeNamespace;
impl WebIdlNamespace<Types> for GpuMapModeNamespace {
    const NAME: &'static str = "GPUMapMode";
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        def.add_constant(ConstantDef::number("READ", 0x0001 as f64));
        def.add_constant(ConstantDef::number("WRITE", 0x0002 as f64));
    }
}

impl WebIdlInterface<Types> for GpuQueue {
    const NAME: &'static str = "GPUQueue";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuQueue>(def);
        operation!(def, "submit", 1, queue_submit);
        operation!(
            def,
            "onSubmittedWorkDone",
            0,
            queue_on_submitted_work_done,
            promise
        );
        operation!(def, "writeBuffer", 3, queue_write_buffer);
        operation!(def, "writeTexture", 4, queue_write_texture);
    }
}

fn queue_submit(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let queue = downcast::<GpuQueue>(this, ec, "GPUQueue")?;
    let buffers_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("submit requires commandBuffers"))?;
    let command_buffers = convert_js_to_sequence(buffers_value, ec, |item, ec| {
        let object = Types::value_as_object(&item)
            .ok_or_else(|| ec.new_type_error("expected GPUCommandBuffer"))?;
        ec.with_object_any(&object)
            .and_then(|data| data.downcast_ref::<GpuCommandBuffer>().cloned())
            .ok_or_else(|| ec.new_type_error("expected GPUCommandBuffer"))
    })?;
    queue.submit(command_buffers, ec)?;
    Ok(ec.value_undefined())
}
fn queue_on_submitted_work_done(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let queue = downcast::<GpuQueue>(this, ec, "GPUQueue")?;
    queue.on_submitted_work_done(ec)
}
fn queue_write_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let queue = downcast::<GpuQueue>(this, ec, "GPUQueue")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("writeBuffer requires a buffer"))?;
    let buffer = {
        let object = Types::value_as_object(&buffer_value)
            .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
        ec.with_object_any(&object)
            .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
            .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?
    };
    let buffer_offset = required_u64_arg(args, 1, ec)?;
    let data_value = args
        .get(2)
        .cloned()
        .ok_or_else(|| ec.new_type_error("writeBuffer requires data"))?;
    let data: AllowSharedBufferSource = convert_js_to_allow_shared_buffer_source(&data_value, ec)?;
    let data_offset = optional_u64_arg(args, 3, ec)?;
    let size = optional_u64_arg(args, 4, ec)?;
    queue.write_buffer(buffer, buffer_offset, data, data_offset, size, ec)?;
    Ok(ec.value_undefined())
}

fn queue_write_texture(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let queue = downcast::<GpuQueue>(this, ec, "GPUQueue")?;
    let destination_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("writeTexture requires a destination"))?;
    let destination = convert_texel_copy_texture_info(&destination_value, ec)?;
    let data_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("writeTexture requires data"))?;
    let data: AllowSharedBufferSource = convert_js_to_allow_shared_buffer_source(&data_value, ec)?;
    let layout_value = args
        .get(2)
        .cloned()
        .ok_or_else(|| ec.new_type_error("writeTexture requires dataLayout"))?;
    let layout_dict = convert_js_to_dictionary(&layout_value, ec)?;
    let layout = TexelCopyBufferLayout {
        offset: match layout_dict.get_member("offset", ec)? {
            Some(v) => convert_js_to_unsigned_long_long(&v, ec)?,
            None => 0,
        },
        bytes_per_row: match layout_dict.get_member("bytesPerRow", ec)? {
            Some(v) if !Types::value_is_undefined(&v) => Some(enforce_range_unsigned_long(&v, ec)?),
            _ => None,
        },
        rows_per_image: match layout_dict.get_member("rowsPerImage", ec)? {
            Some(v) if !Types::value_is_undefined(&v) => Some(enforce_range_unsigned_long(&v, ec)?),
            _ => None,
        },
    };
    let size_value = args
        .get(3)
        .cloned()
        .ok_or_else(|| ec.new_type_error("writeTexture requires size"))?;
    let size = convert_extent3d(&size_value, ec)?;
    queue.write_texture(destination, data, layout, size, ec)?;
    Ok(ec.value_undefined())
}

impl WebIdlInterface<Types> for GpuShaderModule {
    const NAME: &'static str = "GPUShaderModule";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuShaderModule>(def);
        operation!(
            def,
            "getCompilationInfo",
            0,
            shader_get_compilation_info,
            promise
        );
    }
}
fn shader_get_compilation_info(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let module = downcast::<GpuShaderModule>(this, ec, "GPUShaderModule")?;
    module.get_compilation_info(ec)
}

impl WebIdlInterface<Types> for GpuCompilationInfo {
    const NAME: &'static str = "GPUCompilationInfo";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "messages", get_compilation_info_messages);
    }
}
fn get_compilation_info_messages(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let info = downcast::<GpuCompilationInfo>(this, ec, "GPUCompilationInfo")?;
    let array = ec.create_empty_array();
    for message in info.messages() {
        let object = create_interface_instance::<Types, GpuCompilationMessage>(message, ec)?;
        ec.array_push(&array, Types::value_from_object(object))?;
    }
    Ok(Types::value_from_object(array))
}

impl WebIdlInterface<Types> for GpuCompilationMessage {
    const NAME: &'static str = "GPUCompilationMessage";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "message", get_compilation_message_message);
        attribute!(def, "type", get_compilation_message_type);
        attribute!(def, "lineNum", get_compilation_message_line_num);
        attribute!(def, "linePos", get_compilation_message_line_pos);
        attribute!(def, "offset", get_compilation_message_offset);
        attribute!(def, "length", get_compilation_message_length);
    }
}
fn get_compilation_message_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let message = downcast::<GpuCompilationMessage>(this, ec, "GPUCompilationMessage")?;
    Ok(string_value(ec, &message.message()))
}
fn get_compilation_message_type(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let message = downcast::<GpuCompilationMessage>(this, ec, "GPUCompilationMessage")?;
    Ok(string_value(ec, &message.message_type()))
}
fn get_compilation_message_line_num(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let message = downcast::<GpuCompilationMessage>(this, ec, "GPUCompilationMessage")?;
    Ok(ec.value_from_number(message.line_num() as f64))
}
fn get_compilation_message_line_pos(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let message = downcast::<GpuCompilationMessage>(this, ec, "GPUCompilationMessage")?;
    Ok(ec.value_from_number(message.line_pos() as f64))
}
fn get_compilation_message_offset(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let message = downcast::<GpuCompilationMessage>(this, ec, "GPUCompilationMessage")?;
    Ok(ec.value_from_number(message.offset() as f64))
}
fn get_compilation_message_length(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let message = downcast::<GpuCompilationMessage>(this, ec, "GPUCompilationMessage")?;
    Ok(ec.value_from_number(message.length() as f64))
}

impl WebIdlInterface<Types> for GpuComputePipeline {
    const NAME: &'static str = "GPUComputePipeline";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuComputePipeline>(def);
        operation!(def, "getBindGroupLayout", 1, pipeline_get_bind_group_layout);
    }
}
fn pipeline_get_bind_group_layout(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pipeline = downcast::<GpuComputePipeline>(this, ec, "GPUComputePipeline")?;
    let index_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("getBindGroupLayout requires an index"))?;
    let index = enforce_range_unsigned_long(&index_value, ec)?;
    let layout = pipeline.get_bind_group_layout(index, ec)?;
    wrap_interface(ec, layout)
}

impl WebIdlInterface<Types> for GpuBindGroupLayout {
    const NAME: &'static str = "GPUBindGroupLayout";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuBindGroupLayout>(def);
    }
}

impl WebIdlInterface<Types> for GpuBindGroup {
    const NAME: &'static str = "GPUBindGroup";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuBindGroup>(def);
    }
}

impl WebIdlInterface<Types> for GpuCommandEncoder {
    const NAME: &'static str = "GPUCommandEncoder";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuCommandEncoder>(def);
        operation!(def, "beginComputePass", 0, encoder_begin_compute_pass);
        operation!(def, "beginRenderPass", 1, encoder_begin_render_pass);
        operation!(def, "copyBufferToBuffer", 5, encoder_copy_buffer_to_buffer);
        operation!(
            def,
            "copyBufferToTexture",
            3,
            encoder_copy_buffer_to_texture
        );
        operation!(
            def,
            "copyTextureToBuffer",
            3,
            encoder_copy_texture_to_buffer
        );
        operation!(
            def,
            "copyTextureToTexture",
            3,
            encoder_copy_texture_to_texture
        );
        operation!(def, "clearBuffer", 1, encoder_clear_buffer);
        operation!(def, "resolveQuerySet", 5, encoder_resolve_query_set);
        operation!(def, "pushDebugGroup", 1, encoder_push_debug_group);
        operation!(def, "popDebugGroup", 0, encoder_pop_debug_group);
        operation!(def, "insertDebugMarker", 1, encoder_insert_debug_marker);
        operation!(def, "finish", 0, encoder_finish);
    }
}
fn convert_compute_pass_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<ComputePassDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let timestamp_writes = match dict.get_member("timestampWrites", ec)? {
        Some(v) if !Types::value_is_null(&v) && !Types::value_is_undefined(&v) => {
            let tw_dict = convert_js_to_dictionary(&v, ec)?;
            let query_set_value = required_member(&tw_dict, "querySet", ec)?;
            let query_set = downcast::<GpuQuerySet>(&query_set_value, ec, "GPUQuerySet")?;
            let beginning_of_pass_write_index =
                match tw_dict.get_member("beginningOfPassWriteIndex", ec)? {
                    Some(v) if !Types::value_is_undefined(&v) => {
                        Some(enforce_range_unsigned_long(&v, ec)?)
                    }
                    _ => None,
                };
            let end_of_pass_write_index = match tw_dict.get_member("endOfPassWriteIndex", ec)? {
                Some(v) if !Types::value_is_undefined(&v) => {
                    Some(enforce_range_unsigned_long(&v, ec)?)
                }
                _ => None,
            };
            Some(ComputePassTimestampWrites {
                query_set,
                beginning_of_pass_write_index,
                end_of_pass_write_index,
            })
        }
        _ => None,
    };
    Ok(ComputePassDescriptor {
        label,
        timestamp_writes,
    })
}

fn encoder_begin_compute_pass(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let descriptor = convert_compute_pass_descriptor(args.first(), ec)?;
    let pass = encoder.begin_compute_pass(descriptor, ec)?;
    wrap_interface(ec, pass)
}
fn encoder_copy_buffer_to_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let source_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyBufferToBuffer requires source"))?;
    let source_object = Types::value_as_object(&source_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let source = ec
        .with_object_any(&source_object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let source_offset = required_u64_arg(args, 1, ec)?;
    let destination_value = args
        .get(2)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyBufferToBuffer requires destination"))?;
    let destination_object = Types::value_as_object(&destination_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let destination = ec
        .with_object_any(&destination_object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let destination_offset = required_u64_arg(args, 3, ec)?;
    let size = required_u64_arg(args, 4, ec)?;
    encoder.copy_buffer_to_buffer(
        source,
        source_offset,
        destination,
        destination_offset,
        size,
        ec,
    )?;
    Ok(ec.value_undefined())
}
fn encoder_begin_render_pass(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let descriptor = convert_render_pass_descriptor(args.first(), ec)?;
    let pass = encoder.begin_render_pass(descriptor, ec)?;
    wrap_interface(ec, pass)
}
fn encoder_copy_buffer_to_texture(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let source_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyBufferToTexture requires source"))?;
    let source = convert_texel_copy_buffer_info(&source_value, ec)?;
    let destination_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyBufferToTexture requires destination"))?;
    let destination = convert_texel_copy_texture_info(&destination_value, ec)?;
    let size_value = args
        .get(2)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyBufferToTexture requires copySize"))?;
    let size = convert_extent3d(&size_value, ec)?;
    encoder.copy_buffer_to_texture(source, destination, size, ec)?;
    Ok(ec.value_undefined())
}
fn encoder_copy_texture_to_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let source_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyTextureToBuffer requires source"))?;
    let source = convert_texel_copy_texture_info(&source_value, ec)?;
    let destination_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyTextureToBuffer requires destination"))?;
    let destination = convert_texel_copy_buffer_info(&destination_value, ec)?;
    let size_value = args
        .get(2)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyTextureToBuffer requires copySize"))?;
    let size = convert_extent3d(&size_value, ec)?;
    encoder.copy_texture_to_buffer(source, destination, size, ec)?;
    Ok(ec.value_undefined())
}
fn encoder_copy_texture_to_texture(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let source_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyTextureToTexture requires source"))?;
    let source = convert_texel_copy_texture_info(&source_value, ec)?;
    let destination_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyTextureToTexture requires destination"))?;
    let destination = convert_texel_copy_texture_info(&destination_value, ec)?;
    let size_value = args
        .get(2)
        .cloned()
        .ok_or_else(|| ec.new_type_error("copyTextureToTexture requires copySize"))?;
    let size = convert_extent3d(&size_value, ec)?;
    encoder.copy_texture_to_texture(source, destination, size, ec)?;
    Ok(ec.value_undefined())
}
fn encoder_clear_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("clearBuffer requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = optional_u64_arg(args, 1, ec)?.unwrap_or(0);
    let size = optional_u64_arg(args, 2, ec)?;
    encoder.clear_buffer(buffer, offset, size, ec)?;
    Ok(ec.value_undefined())
}

fn encoder_resolve_query_set(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let set_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("resolveQuerySet requires a query set"))?;
    let object = Types::value_as_object(&set_value)
        .ok_or_else(|| ec.new_type_error("expected GPUQuerySet"))?;
    let query_set = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuQuerySet>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUQuerySet"))?;
    let first_query = required_u32_arg(args, 1, 0, ec)?;
    let query_count = required_u32_arg(args, 2, 0, ec)?;
    let dest_value = args
        .get(3)
        .cloned()
        .ok_or_else(|| ec.new_type_error("resolveQuerySet requires a destination"))?;
    let dest_obj = Types::value_as_object(&dest_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let destination = ec
        .with_object_any(&dest_obj)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = required_u64_arg(args, 4, ec)?;
    encoder.resolve_query_set(query_set, first_query, query_count, destination, offset, ec)?;
    Ok(ec.value_undefined())
}
fn encoder_push_debug_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    encoder.push_debug_group(label, ec)?;
    Ok(ec.value_undefined())
}
fn encoder_pop_debug_group(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    encoder.pop_debug_group(ec)?;
    Ok(ec.value_undefined())
}
fn encoder_insert_debug_marker(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    encoder.insert_debug_marker(label, ec)?;
    Ok(ec.value_undefined())
}
fn encoder_finish(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    let command_buffer = encoder.finish(ec)?;
    wrap_interface(ec, command_buffer)
}

impl WebIdlInterface<Types> for GpuCommandBuffer {
    const NAME: &'static str = "GPUCommandBuffer";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuCommandBuffer>(def);
    }
}

impl WebIdlInterface<Types> for GpuComputePassEncoder {
    const NAME: &'static str = "GPUComputePassEncoder";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuComputePassEncoder>(def);
        operation!(def, "setPipeline", 1, pass_set_pipeline);
        operation!(def, "setBindGroup", 2, pass_set_bind_group);
        operation!(def, "setImmediates", 2, pass_set_immediates);
        operation!(def, "dispatchWorkgroups", 1, pass_dispatch_workgroups);
        operation!(
            def,
            "dispatchWorkgroupsIndirect",
            2,
            pass_dispatch_workgroups_indirect
        );
        operation!(def, "pushDebugGroup", 1, pass_push_debug_group);
        operation!(def, "popDebugGroup", 0, pass_pop_debug_group);
        operation!(def, "insertDebugMarker", 1, pass_insert_debug_marker);
        operation!(def, "end", 0, pass_end);
    }
}
fn pass_set_pipeline(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setPipeline requires a pipeline"))?;
    let object = Types::value_as_object(&value)
        .ok_or_else(|| ec.new_type_error("expected GPUComputePipeline"))?;
    let pipeline = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuComputePipeline>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUComputePipeline"))?;
    pass.set_pipeline(pipeline, ec)?;
    Ok(ec.value_undefined())
}
fn set_bind_group_offsets(
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Vec<u32>, Types> {
    let has_range = args
        .get(3)
        .is_some_and(|value| !Types::value_is_undefined(value))
        || args
            .get(4)
            .is_some_and(|value| !Types::value_is_undefined(value));
    if has_range {
        let data_value = args
            .get(2)
            .cloned()
            .ok_or_else(|| ec.new_type_error("setBindGroup requires dynamicOffsetsData"))?;
        let object = Types::value_as_object(&data_value)
            .ok_or_else(|| ec.new_type_error("dynamicOffsetsData must be a Uint32Array"))?;
        let typed_array = Types::object_as_typed_array(&object)
            .ok_or_else(|| ec.new_type_error("dynamicOffsetsData must be a Uint32Array"))?;
        if ec.typed_array_element_type(&typed_array) != Some(TypedArrayElementType::Uint32) {
            return Err(ec.new_type_error("dynamicOffsetsData must be a Uint32Array"));
        }
        let bytes = ec.typed_array_copy_bytes(&typed_array)?;
        let element_count = (bytes.len() / 4) as u64;
        let start = match args.get(3) {
            Some(value) if !Types::value_is_undefined(value) => {
                convert_js_to_unsigned_long_long(value, ec)?
            }
            _ => 0,
        };
        let length = match args.get(4) {
            Some(value) if !Types::value_is_undefined(value) => {
                enforce_range_unsigned_long(value, ec)? as u64
            }
            _ => element_count.saturating_sub(start),
        };
        let end = start
            .checked_add(length)
            .ok_or_else(|| ec.new_range_error("dynamicOffsetsData range is out of bounds"))?;
        if end > element_count {
            return Err(ec.new_range_error("dynamicOffsetsData range is out of bounds"));
        }
        let mut offsets = Vec::with_capacity(length as usize);
        for chunk in bytes
            .chunks_exact(4)
            .skip(start as usize)
            .take(length as usize)
        {
            offsets.push(u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        return Ok(offsets);
    }
    match args.get(2) {
        Some(value) if !Types::value_is_undefined(value) => {
            convert_js_to_sequence(value.clone(), ec, |item, ec| {
                let offset = convert_js_to_unsigned_long_long(&item, ec)?;
                Ok(offset as u32)
            })
        }
        _ => Ok(Vec::new()),
    }
}
fn pass_set_bind_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let index_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setBindGroup requires an index"))?;
    let index = enforce_range_unsigned_long(&index_value, ec)?;
    let undefined = ec.value_undefined();
    let group_value = args.get(1).cloned().unwrap_or_else(|| undefined.clone());
    let group = if Types::value_is_null(&group_value) || Types::value_is_undefined(&group_value) {
        None
    } else {
        let object = Types::value_as_object(&group_value)
            .ok_or_else(|| ec.new_type_error("expected GPUBindGroup"))?;
        Some(
            ec.with_object_any(&object)
                .and_then(|data| data.downcast_ref::<GpuBindGroup>().cloned())
                .ok_or_else(|| ec.new_type_error("expected GPUBindGroup"))?,
        )
    };
    let offsets = set_bind_group_offsets(args, ec)?;
    pass.set_bind_group(index, group, offsets, ec)?;
    Ok(ec.value_undefined())
}
fn set_immediates_binding_args(
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(u32, AllowSharedBufferSource, Option<u64>, Option<u64>), Types> {
    let range_offset_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setImmediates requires a rangeOffset"))?;
    let range_offset = enforce_range_unsigned_long(&range_offset_value, ec)?;
    let data_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("setImmediates requires data"))?;
    let data: AllowSharedBufferSource = convert_js_to_allow_shared_buffer_source(&data_value, ec)?;
    let data_offset = optional_u64_arg(args, 2, ec)?;
    let data_size = optional_u64_arg(args, 3, ec)?;
    Ok((range_offset, data, data_offset, data_size))
}
fn pass_set_immediates(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let (range_offset, data, data_offset, data_size) = set_immediates_binding_args(args, ec)?;
    pass.set_immediates(range_offset, data, data_offset, data_size, ec)?;
    Ok(ec.value_undefined())
}
fn pass_dispatch_workgroups(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let coordinate =
        |index: usize, ec: &mut dyn ExecutionContext<Types>| -> Completion<u32, Types> {
            match args.get(index) {
                Some(value) => enforce_range_unsigned_long(value, ec),
                None => Ok(1),
            }
        };
    let x = coordinate(0, ec)?;
    let y = coordinate(1, ec)?;
    let z = coordinate(2, ec)?;
    pass.dispatch_workgroups(x, y, z, ec)?;
    Ok(ec.value_undefined())
}
fn pass_dispatch_workgroups_indirect(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("dispatchWorkgroupsIndirect requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = required_u64_arg(args, 1, ec)?;
    pass.dispatch_workgroups_indirect(buffer, offset, ec)?;
    Ok(ec.value_undefined())
}
fn pass_push_debug_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    pass.push_debug_group(label, ec)?;
    Ok(ec.value_undefined())
}
fn pass_pop_debug_group(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    pass.pop_debug_group(ec)?;
    Ok(ec.value_undefined())
}
fn pass_insert_debug_marker(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    pass.insert_debug_marker(label, ec)?;
    Ok(ec.value_undefined())
}
fn pass_end(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    pass.end(ec)?;
    Ok(ec.value_undefined())
}

impl WebIdlInterface<Types> for GpuRenderPassEncoder {
    const NAME: &'static str = "GPURenderPassEncoder";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuRenderPassEncoder>(def);
        operation!(def, "setPipeline", 1, render_pass_set_pipeline);
        operation!(def, "setBindGroup", 2, render_pass_set_bind_group);
        operation!(def, "setImmediates", 2, render_pass_set_immediates);
        operation!(def, "setVertexBuffer", 2, render_pass_set_vertex_buffer);
        operation!(def, "setIndexBuffer", 2, render_pass_set_index_buffer);
        operation!(def, "draw", 1, render_pass_draw);
        operation!(def, "drawIndexed", 1, render_pass_draw_indexed);
        operation!(def, "drawIndirect", 2, render_pass_draw_indirect);
        operation!(
            def,
            "drawIndexedIndirect",
            2,
            render_pass_draw_indexed_indirect
        );
        operation!(def, "setViewport", 6, render_pass_set_viewport);
        operation!(def, "setScissorRect", 4, render_pass_set_scissor_rect);
        operation!(def, "setBlendConstant", 1, render_pass_set_blend_constant);
        operation!(
            def,
            "setStencilReference",
            1,
            render_pass_set_stencil_reference
        );
        operation!(
            def,
            "beginOcclusionQuery",
            1,
            render_pass_begin_occlusion_query
        );
        operation!(def, "endOcclusionQuery", 0, render_pass_end_occlusion_query);
        operation!(def, "executeBundles", 1, render_pass_execute_bundles);
        operation!(def, "pushDebugGroup", 1, render_pass_push_debug_group);
        operation!(def, "popDebugGroup", 0, render_pass_pop_debug_group);
        operation!(def, "insertDebugMarker", 1, render_pass_insert_debug_marker);
        operation!(def, "end", 0, render_pass_end);
    }
}

fn render_pass_set_pipeline(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setPipeline requires a pipeline"))?;
    let object = Types::value_as_object(&value)
        .ok_or_else(|| ec.new_type_error("expected GPURenderPipeline"))?;
    let pipeline = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuRenderPipeline>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPURenderPipeline"))?;
    pass.set_pipeline(pipeline, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_bind_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let index_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setBindGroup requires an index"))?;
    let index = enforce_range_unsigned_long(&index_value, ec)?;
    let undefined = ec.value_undefined();
    let group_value = args.get(1).cloned().unwrap_or_else(|| undefined.clone());
    let group = if Types::value_is_null(&group_value) || Types::value_is_undefined(&group_value) {
        None
    } else {
        let object = Types::value_as_object(&group_value)
            .ok_or_else(|| ec.new_type_error("expected GPUBindGroup"))?;
        Some(
            ec.with_object_any(&object)
                .and_then(|data| data.downcast_ref::<GpuBindGroup>().cloned())
                .ok_or_else(|| ec.new_type_error("expected GPUBindGroup"))?,
        )
    };
    let offsets = set_bind_group_offsets(args, ec)?;
    pass.set_bind_group(index, group, offsets, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_immediates(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let (range_offset, data, data_offset, data_size) = set_immediates_binding_args(args, ec)?;
    pass.set_immediates(range_offset, data, data_offset, data_size, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_vertex_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let slot_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setVertexBuffer requires a slot"))?;
    let slot = enforce_range_unsigned_long(&slot_value, ec)?;
    let undefined = ec.value_undefined();
    let buffer_value = args.get(1).cloned().unwrap_or_else(|| undefined.clone());
    let buffer = if Types::value_is_null(&buffer_value) || Types::value_is_undefined(&buffer_value)
    {
        None
    } else {
        let object = Types::value_as_object(&buffer_value)
            .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
        Some(
            ec.with_object_any(&object)
                .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
                .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?,
        )
    };
    let offset = optional_u64_arg(args, 2, ec)?.unwrap_or(0);
    let size = optional_u64_arg(args, 3, ec)?;
    pass.set_vertex_buffer(slot, buffer, offset, size, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_index_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setIndexBuffer requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let format_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("setIndexBuffer requires a format"))?;
    let format = match ec.to_rust_string(format_value)?.as_str() {
        "uint16" => IndexFormat::Uint16,
        "uint32" => IndexFormat::Uint32,
        _ => return Err(ec.new_type_error("invalid GPUIndexFormat")),
    };
    let offset = optional_u64_arg(args, 2, ec)?.unwrap_or(0);
    let size = optional_u64_arg(args, 3, ec)?;
    pass.set_index_buffer(buffer, format, offset, size, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_draw(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let vertex_count = required_u32_arg(args, 0, 0, ec)?;
    let instance_count = required_u32_arg(args, 1, 1, ec)?;
    let first_vertex = required_u32_arg(args, 2, 0, ec)?;
    let first_instance = required_u32_arg(args, 3, 0, ec)?;
    pass.draw(
        vertex_count,
        instance_count,
        first_vertex,
        first_instance,
        ec,
    )?;
    Ok(ec.value_undefined())
}
fn render_pass_draw_indexed(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let index_count = required_u32_arg(args, 0, 0, ec)?;
    let instance_count = required_u32_arg(args, 1, 1, ec)?;
    let first_index = required_u32_arg(args, 2, 0, ec)?;
    let base_vertex = match args.get(3) {
        Some(v) if !Types::value_is_undefined(v) => ec.to_int32(v.clone())?,
        _ => 0,
    };
    let first_instance = required_u32_arg(args, 4, 0, ec)?;
    pass.draw_indexed(
        index_count,
        instance_count,
        first_index,
        base_vertex,
        first_instance,
        ec,
    )?;
    Ok(ec.value_undefined())
}
fn render_pass_draw_indirect(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("drawIndirect requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = required_u64_arg(args, 1, ec)?;
    pass.draw_indirect(buffer, offset, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_draw_indexed_indirect(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("drawIndexedIndirect requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = required_u64_arg(args, 1, ec)?;
    pass.draw_indexed_indirect(buffer, offset, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_viewport(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let number = |index: usize,
                  default: f32,
                  ec: &mut dyn ExecutionContext<Types>|
     -> Completion<f32, Types> {
        match args.get(index) {
            Some(v) if !Types::value_is_undefined(v) => Ok(ec.to_number(v.clone())? as f32),
            _ => Ok(default),
        }
    };
    let x = number(0, 0.0, ec)?;
    let y = number(1, 0.0, ec)?;
    let width = number(2, 0.0, ec)?;
    let height = number(3, 0.0, ec)?;
    let min_depth = number(4, 0.0, ec)?;
    let max_depth = number(5, 1.0, ec)?;
    pass.set_viewport(x, y, width, height, min_depth, max_depth, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_scissor_rect(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let x = required_u32_arg(args, 0, 0, ec)?;
    let y = required_u32_arg(args, 1, 0, ec)?;
    let width = required_u32_arg(args, 2, 0, ec)?;
    let height = required_u32_arg(args, 3, 0, ec)?;
    pass.set_scissor_rect(x, y, width, height, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_blend_constant(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setBlendConstant requires a color"))?;
    let object =
        Types::value_as_object(&value).ok_or_else(|| ec.new_type_error("expected GPUColor"))?;
    let length_key = ec.property_key_from_str("length");
    let length_value = ExecutionContext::get(ec, object, length_key)?;
    let color = if Types::value_is_undefined(&length_value) {
        let dict = convert_js_to_dictionary(&value, ec)?;
        let mut values = [0.0; 4];
        for (i, name) in ["r", "g", "b", "a"].iter().enumerate() {
            if let Some(v) = dict.get_member(name, ec)? {
                values[i] = ec.to_number(v)?;
            }
        }
        values
    } else {
        let components = convert_js_to_sequence(value, ec, |item, ec| ec.to_number(item))?;
        [
            components.first().copied().unwrap_or(0.0),
            components.get(1).copied().unwrap_or(0.0),
            components.get(2).copied().unwrap_or(0.0),
            components.get(3).copied().unwrap_or(1.0),
        ]
    };
    pass.set_blend_constant(color, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_set_stencil_reference(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setStencilReference requires a value"))?;
    let reference = enforce_range_unsigned_long(&value, ec)?;
    pass.set_stencil_reference(reference, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_begin_occlusion_query(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let index = required_u32_arg(args, 0, 0, ec)?;
    pass.begin_occlusion_query(index, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_end_occlusion_query(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    pass.end_occlusion_query(ec)?;
    Ok(ec.value_undefined())
}

fn render_pass_execute_bundles(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let bundles_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("executeBundles requires bundles"))?;
    let bundles = convert_js_to_sequence(bundles_value, ec, |item, ec| {
        object_id_of::<GpuRenderBundle>(&item, ec, "GPURenderBundle", |bundle| bundle.handle.id())
    })?;
    pass.execute_bundles(bundles, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_push_debug_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    pass.push_debug_group(label, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_pop_debug_group(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    pass.pop_debug_group(ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_insert_debug_marker(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    pass.insert_debug_marker(label, ec)?;
    Ok(ec.value_undefined())
}
fn render_pass_end(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuRenderPassEncoder>(this, ec, "GPURenderPassEncoder")?;
    pass.end(ec)?;
    Ok(ec.value_undefined())
}

fn required_u32_arg(
    args: &[JsValue],
    index: usize,
    default: u32,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<u32, Types> {
    match args.get(index) {
        Some(v) if !Types::value_is_undefined(v) => enforce_range_unsigned_long(v, ec),
        _ => Ok(default),
    }
}

impl WebIdlInterface<Types> for GpuCanvasContext {
    const NAME: &'static str = "GPUCanvasContext";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "canvas", canvas_context_canvas);
        operation!(def, "configure", 1, canvas_context_configure);
        operation!(def, "unconfigure", 0, canvas_context_unconfigure);
        operation!(def, "getConfiguration", 0, canvas_context_get_configuration);
        operation!(
            def,
            "getCurrentTexture",
            0,
            canvas_context_get_current_texture
        );
    }
}

fn canvas_context_canvas(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let context = downcast::<GpuCanvasContext>(this, ec, "GPUCanvasContext")?;
    match context.owner() {
        CanvasOwner::Html(element) => {
            let object = resolve_element_object(element.element.node.node_id, ec)?;
            Ok(Types::value_from_object(object))
        }
        CanvasOwner::Offscreen(canvas) => match canvas.reflector.clone() {
            Some(object) => Ok(Types::value_from_object(object)),
            None => Ok(ec.value_null()),
        },
    }
}
fn canvas_context_configure(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let context = downcast::<GpuCanvasContext>(this, ec, "GPUCanvasContext")?;
    let descriptor_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("configure requires a configuration"))?;
    let dict = convert_js_to_dictionary(&descriptor_value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let device_value = required_member(&dict, "device", ec)?;
    let device = {
        let object = Types::value_as_object(&device_value)
            .ok_or_else(|| ec.new_type_error("expected GPUDevice"))?;
        ec.with_object_any(&object)
            .and_then(|data| data.downcast_ref::<GpuDevice>().cloned())
            .ok_or_else(|| ec.new_type_error("expected GPUDevice"))?
    };
    let format_name = member_enum_string(&dict, "format", "", ec)?;
    let format = texture_format_by_name(&format_name).ok_or_else(|| {
        ec.new_type_error(&format!("{format_name} is not a valid GPUTextureFormat"))
    })?;
    if !is_supported_canvas_format(format) {
        return Err(ec.new_type_error(&format!("{format_name} is not a supported canvas format")));
    }
    validate_texture_format_required_features(format, device.raw_features(), ec)?;
    let alpha_mode = match member_enum_string(&dict, "alphaMode", "opaque", ec)?.as_str() {
        "opaque" => CanvasAlphaMode::Opaque,
        "premultiplied" => CanvasAlphaMode::Premultiplied,
        "unpremultiplied" => CanvasAlphaMode::Unpremultiplied,
        _ => return Err(ec.new_type_error("invalid GPUCanvasAlphaMode")),
    };
    let usage = match dict.get_member("usage", ec)? {
        Some(v) => TextureUsages::from_bits_truncate(enforce_range_unsigned_long(&v, ec)?),
        None => TextureUsages::RENDER_ATTACHMENT,
    };
    if usage.contains(TextureUsages::TRANSIENT_ATTACHMENT) {
        return Err(ec.new_type_error("canvas configuration usage includes TRANSIENT_ATTACHMENT"));
    }
    let mut view_formats = Vec::new();
    if let Some(vf_value) = dict.get_member("viewFormats", ec)? {
        let names = convert_js_to_sequence(vf_value, ec, |item, ec| ec.to_rust_string(item))?;
        for name in names {
            let format = texture_format_by_name(&name)
                .ok_or_else(|| ec.new_type_error("invalid viewFormat"))?;
            validate_texture_format_required_features(format, device.raw_features(), ec)?;
            view_formats.push(format);
        }
    }
    let configuration = CanvasConfiguration {
        label,
        client: device.client,
        device: device.device,
        next_object: std::rc::Rc::clone(&device.next_object),
        format,
        alpha_mode,
        usage,
        view_formats,
    };
    context.configure(configuration, ec)?;
    Ok(ec.value_undefined())
}
fn canvas_context_unconfigure(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let context = downcast::<GpuCanvasContext>(this, ec, "GPUCanvasContext")?;
    context.unconfigure();
    Ok(ec.value_undefined())
}
fn canvas_context_get_configuration(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let context = downcast::<GpuCanvasContext>(this, ec, "GPUCanvasContext")?;
    let Some(configuration) = context.configuration() else {
        return Ok(ec.value_null());
    };
    let device = with_global_scope(ec, |global_scope, ec| {
        Ok(global_scope.webgpu_device(configuration.device, ec))
    })?;
    let dict = ec.create_plain_object(None);
    let label_key = ec.property_key_from_str("label");
    let label_value = string_value(ec, &configuration.label);
    ec.create_data_property(dict.clone(), label_key, label_value)?;
    let device_key = ec.property_key_from_str("device");
    let device_value = device
        .and_then(|device| device.event_target.reflector.clone())
        .map(Types::value_from_object)
        .unwrap_or_else(|| ec.value_null());
    ec.create_data_property(dict.clone(), device_key, device_value)?;
    let format_value =
        serde_json::to_value(configuration.format).unwrap_or(serde_json::Value::Null);
    let format_key = ec.property_key_from_str("format");
    let format_value = string_value(ec, format_value.as_str().unwrap_or("rgba8unorm"));
    ec.create_data_property(dict.clone(), format_key, format_value)?;
    let alpha_key = ec.property_key_from_str("alphaMode");
    let alpha = match configuration.alpha_mode {
        CanvasAlphaMode::Opaque => "opaque",
        CanvasAlphaMode::Premultiplied => "premultiplied",
        CanvasAlphaMode::Unpremultiplied => "unpremultiplied",
    };
    let alpha_value = string_value(ec, alpha);
    ec.create_data_property(dict.clone(), alpha_key, alpha_value)?;
    let usage_key = ec.property_key_from_str("usage");
    let usage_value = ec.value_from_number(f64::from(configuration.usage.bits()));
    ec.create_data_property(dict.clone(), usage_key, usage_value)?;
    let view_formats_key = ec.property_key_from_str("viewFormats");
    let view_formats_array = ec.create_empty_array();
    for format in &configuration.view_formats {
        let value = serde_json::to_value(format).unwrap_or(serde_json::Value::Null);
        let name = value.as_str().unwrap_or("rgba8unorm").to_owned();
        let item = string_value(ec, &name);
        ec.array_push(&view_formats_array, item)?;
    }
    ec.create_data_property(
        dict.clone(),
        view_formats_key,
        Types::value_from_object(view_formats_array),
    )?;
    Ok(Types::value_from_object(dict))
}
fn canvas_context_get_current_texture(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let context = downcast::<GpuCanvasContext>(this, ec, "GPUCanvasContext")?;
    let texture = context.get_current_texture(ec)?;
    let canvas_id = context.state.borrow().canvas_id;
    let key = format!("canvas-texture:{canvas_id}");
    if let Some(cached) = cached_value(ec, &key) {
        let same_texture = if let Some(object) = Types::value_as_object(&cached) {
            ec.with_object_any(&object)
                .and_then(|data| data.downcast_ref::<GpuTexture>().cloned())
                .is_some_and(|cached| cached.handle.id() == texture.handle.id())
        } else {
            false
        };
        if same_texture {
            return Ok(cached);
        }
    }
    let value = wrap_interface(ec, texture)?;
    cache_value(ec, key, value.clone());
    Ok(value)
}

impl WebIdlInterface<Types> for GpuRenderBundle {
    const NAME: &'static str = "GPURenderBundle";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuRenderBundle>(def);
    }
}

impl WebIdlInterface<Types> for GpuRenderBundleEncoder {
    const NAME: &'static str = "GPURenderBundleEncoder";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        define_label_attribute::<GpuRenderBundleEncoder>(def);
        operation!(def, "setPipeline", 1, bundle_set_pipeline);
        operation!(def, "setBindGroup", 2, bundle_set_bind_group);
        operation!(def, "setImmediates", 2, bundle_set_immediates);
        operation!(def, "setVertexBuffer", 2, bundle_set_vertex_buffer);
        operation!(def, "setIndexBuffer", 2, bundle_set_index_buffer);
        operation!(def, "draw", 1, bundle_draw);
        operation!(def, "drawIndexed", 1, bundle_draw_indexed);
        operation!(def, "drawIndirect", 2, bundle_draw_indirect);
        operation!(def, "drawIndexedIndirect", 2, bundle_draw_indexed_indirect);
        operation!(def, "pushDebugGroup", 1, bundle_push_debug_group);
        operation!(def, "popDebugGroup", 0, bundle_pop_debug_group);
        operation!(def, "insertDebugMarker", 1, bundle_insert_debug_marker);
        operation!(def, "finish", 0, bundle_finish);
    }
}

fn bundle_set_pipeline(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setPipeline requires a pipeline"))?;
    let object = Types::value_as_object(&value)
        .ok_or_else(|| ec.new_type_error("expected GPURenderPipeline"))?;
    let pipeline = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuRenderPipeline>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPURenderPipeline"))?;
    encoder.set_pipeline(pipeline, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_set_bind_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let index_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setBindGroup requires an index"))?;
    let index = enforce_range_unsigned_long(&index_value, ec)?;
    let undefined = ec.value_undefined();
    let group_value = args.get(1).cloned().unwrap_or_else(|| undefined.clone());
    let group = if Types::value_is_null(&group_value) || Types::value_is_undefined(&group_value) {
        None
    } else {
        let object = Types::value_as_object(&group_value)
            .ok_or_else(|| ec.new_type_error("expected GPUBindGroup"))?;
        Some(
            ec.with_object_any(&object)
                .and_then(|data| data.downcast_ref::<GpuBindGroup>().cloned())
                .ok_or_else(|| ec.new_type_error("expected GPUBindGroup"))?,
        )
    };
    let offsets = set_bind_group_offsets(args, ec)?;
    encoder.set_bind_group(index, group, offsets, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_set_immediates(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let (range_offset, data, data_offset, data_size) = set_immediates_binding_args(args, ec)?;
    encoder.set_immediates(range_offset, data, data_offset, data_size, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_set_vertex_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let slot_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setVertexBuffer requires a slot"))?;
    let slot = enforce_range_unsigned_long(&slot_value, ec)?;
    let undefined = ec.value_undefined();
    let buffer_value = args.get(1).cloned().unwrap_or_else(|| undefined.clone());
    let buffer = if Types::value_is_null(&buffer_value) || Types::value_is_undefined(&buffer_value)
    {
        None
    } else {
        let object = Types::value_as_object(&buffer_value)
            .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
        Some(
            ec.with_object_any(&object)
                .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
                .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?,
        )
    };
    let offset = optional_u64_arg(args, 2, ec)?.unwrap_or(0);
    let size = optional_u64_arg(args, 3, ec)?;
    encoder.set_vertex_buffer(slot, buffer, offset, size, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_set_index_buffer(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("setIndexBuffer requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let format_value = args
        .get(1)
        .cloned()
        .ok_or_else(|| ec.new_type_error("setIndexBuffer requires a format"))?;
    let format = match ec.to_rust_string(format_value)?.as_str() {
        "uint16" => IndexFormat::Uint16,
        "uint32" => IndexFormat::Uint32,
        _ => return Err(ec.new_type_error("invalid GPUIndexFormat")),
    };
    let offset = optional_u64_arg(args, 2, ec)?.unwrap_or(0);
    let size = optional_u64_arg(args, 3, ec)?;
    encoder.set_index_buffer(buffer, format, offset, size, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_draw(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let vertex_count = required_u32_arg(args, 0, 0, ec)?;
    let instance_count = required_u32_arg(args, 1, 1, ec)?;
    let first_vertex = required_u32_arg(args, 2, 0, ec)?;
    let first_instance = required_u32_arg(args, 3, 0, ec)?;
    encoder.draw(
        vertex_count,
        instance_count,
        first_vertex,
        first_instance,
        ec,
    )?;
    Ok(ec.value_undefined())
}
fn bundle_draw_indexed(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let index_count = required_u32_arg(args, 0, 0, ec)?;
    let instance_count = required_u32_arg(args, 1, 1, ec)?;
    let first_index = required_u32_arg(args, 2, 0, ec)?;
    let base_vertex = match args.get(3) {
        Some(v) if !Types::value_is_undefined(v) => ec.to_int32(v.clone())?,
        _ => 0,
    };
    let first_instance = required_u32_arg(args, 4, 0, ec)?;
    encoder.draw_indexed(
        index_count,
        instance_count,
        first_index,
        base_vertex,
        first_instance,
        ec,
    )?;
    Ok(ec.value_undefined())
}
fn bundle_draw_indirect(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("drawIndirect requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = required_u64_arg(args, 1, ec)?;
    encoder.draw_indirect(buffer, offset, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_draw_indexed_indirect(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let buffer_value = args
        .first()
        .cloned()
        .ok_or_else(|| ec.new_type_error("drawIndexedIndirect requires a buffer"))?;
    let object = Types::value_as_object(&buffer_value)
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let buffer = ec
        .with_object_any(&object)
        .and_then(|data| data.downcast_ref::<GpuBuffer>().cloned())
        .ok_or_else(|| ec.new_type_error("expected GPUBuffer"))?;
    let offset = required_u64_arg(args, 1, ec)?;
    encoder.draw_indexed_indirect(buffer, offset, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_push_debug_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    encoder.push_debug_group(label, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_pop_debug_group(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    encoder.pop_debug_group(ec)?;
    Ok(ec.value_undefined())
}
fn bundle_insert_debug_marker(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let undefined = ec.value_undefined();
    let label = ec.to_rust_string(args.first().cloned().unwrap_or(undefined))?;
    encoder.insert_debug_marker(label, ec)?;
    Ok(ec.value_undefined())
}
fn bundle_finish(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuRenderBundleEncoder>(this, ec, "GPURenderBundleEncoder")?;
    let dict = dictionary(args.first(), ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let bundle = encoder.finish(label, ec)?;
    wrap_interface(ec, bundle)
}

// ── Errors ────────────────────────────────────────────────────────────────

impl WebIdlInterface<Types> for GpuDeviceLostInfo {
    const NAME: &'static str = "GPUDeviceLostInfo";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "reason", get_device_lost_info_reason);
        attribute!(def, "message", get_device_lost_info_message);
    }
}
fn get_device_lost_info_reason(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let info = downcast::<GpuDeviceLostInfo>(this, ec, "GPUDeviceLostInfo")?;
    Ok(string_value(ec, &info.reason()))
}
fn get_device_lost_info_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let info = downcast::<GpuDeviceLostInfo>(this, ec, "GPUDeviceLostInfo")?;
    Ok(string_value(ec, &info.message()))
}

impl WebIdlInterface<Types> for GpuError {
    const NAME: &'static str = "GPUError";
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "message", get_gpu_error_message);
    }
}
fn get_gpu_error_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let object = Types::value_as_object(this)
        .ok_or_else(|| ec.new_type_error("GPUError receiver is not an object"))?;
    let message = ec
        .with_object_any(&object)
        .and_then(|data| {
            if let Some(error) = data.downcast_ref::<GpuError>() {
                Some(error.message())
            } else if let Some(error) = data.downcast_ref::<GpuValidationError>() {
                Some(error.message())
            } else if let Some(error) = data.downcast_ref::<GpuOutOfMemoryError>() {
                Some(error.message())
            } else {
                data.downcast_ref::<GpuInternalError>()
                    .map(|error| error.message())
            }
        })
        .ok_or_else(|| ec.new_type_error("receiver is not a GPUError"))?;
    Ok(string_value(ec, &message))
}

macro_rules! error_interface {
    ($ty:ty, $name:literal) => {
        impl WebIdlInterface<Types> for $ty {
            const NAME: &'static str = $name;
            fn parent_name() -> Option<&'static str> {
                Some("GPUError")
            }
            fn secure_context() -> bool {
                true
            }
            fn constructor_length() -> usize {
                1
            }
            fn create_platform_object(
                _new_target: &JsValue,
                args: &[JsValue],
                ec: &mut dyn ExecutionContext<Types>,
            ) -> Completion<Self, Types> {
                let message = match args.first() {
                    Some(value) => ec.to_rust_string(value.clone())?,
                    None => return Err(ec.new_type_error("missing error message")),
                };
                Ok(Self::new(message))
            }
            fn define_members(_def: &mut InterfaceDefinition<Types>) {}
        }
    };
}

error_interface!(GpuValidationError, "GPUValidationError");
error_interface!(GpuOutOfMemoryError, "GPUOutOfMemoryError");
error_interface!(GpuInternalError, "GPUInternalError");

impl WebIdlInterface<Types> for GpuUncapturedErrorEvent {
    const NAME: &'static str = "GPUUncapturedErrorEvent";
    fn parent_name() -> Option<&'static str> {
        Some("Event")
    }
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "error", get_uncaptured_error_event_error);
    }
}
fn get_uncaptured_error_event_error(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let event = downcast::<GpuUncapturedErrorEvent>(this, ec, "GPUUncapturedErrorEvent")?;
    Ok(event.error())
}

pub(crate) struct GpuTextureUsageNamespace;
impl WebIdlNamespace<Types> for GpuTextureUsageNamespace {
    const NAME: &'static str = "GPUTextureUsage";
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        def.add_constant(ConstantDef::number("COPY_SRC", 0x0001 as f64));
        def.add_constant(ConstantDef::number("COPY_DST", 0x0002 as f64));
        def.add_constant(ConstantDef::number("TEXTURE_BINDING", 0x0004 as f64));
        def.add_constant(ConstantDef::number("STORAGE_BINDING", 0x0008 as f64));
        def.add_constant(ConstantDef::number("RENDER_ATTACHMENT", 0x0010 as f64));
        def.add_constant(ConstantDef::number("TRANSIENT_ATTACHMENT", 0x0020 as f64));
    }
}
pub(crate) struct GpuShaderStageNamespace;
impl WebIdlNamespace<Types> for GpuShaderStageNamespace {
    const NAME: &'static str = "GPUShaderStage";
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        def.add_constant(ConstantDef::number("VERTEX", 0x1 as f64));
        def.add_constant(ConstantDef::number("FRAGMENT", 0x2 as f64));
        def.add_constant(ConstantDef::number("COMPUTE", 0x4 as f64));
    }
}
pub(crate) struct GpuColorWriteNamespace;
impl WebIdlNamespace<Types> for GpuColorWriteNamespace {
    const NAME: &'static str = "GPUColorWrite";
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        def.add_constant(ConstantDef::number("RED", 0x1 as f64));
        def.add_constant(ConstantDef::number("GREEN", 0x2 as f64));
        def.add_constant(ConstantDef::number("BLUE", 0x4 as f64));
        def.add_constant(ConstantDef::number("ALPHA", 0x8 as f64));
        def.add_constant(ConstantDef::number("ALL", 0xF as f64));
    }
}

pub(crate) fn install_namespaces<E>(engine: &mut E) -> Completion<(), Types>
where
    E: js_engine::JsEngine<Types> + ExecutionContext<Types>,
{
    register_namespace_spec::<Types, GpuBufferUsageNamespace, E>(engine)?;
    register_namespace_spec::<Types, GpuMapModeNamespace, E>(engine)?;
    register_namespace_spec::<Types, GpuTextureUsageNamespace, E>(engine)?;
    register_namespace_spec::<Types, GpuShaderStageNamespace, E>(engine)?;
    register_namespace_spec::<Types, GpuColorWriteNamespace, E>(engine)
}

impl WebIdlInterface<Types> for GpuPipelineError {
    const NAME: &'static str = "GPUPipelineError";
    fn parent_name() -> Option<&'static str> {
        Some("DOMException")
    }
    fn error_stack() -> bool {
        true
    }
    fn secure_context() -> bool {
        true
    }
    fn define_members(def: &mut InterfaceDefinition<Types>) {
        attribute!(def, "reason", get_pipeline_error_reason);
        attribute!(def, "name", get_pipeline_error_name);
        attribute!(def, "message", get_pipeline_error_message);
    }
}
fn get_pipeline_error_reason(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let error = downcast::<GpuPipelineError>(this, ec, "GPUPipelineError")?;
    Ok(string_value(ec, &error.reason()))
}
fn get_pipeline_error_name(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let error = downcast::<GpuPipelineError>(this, ec, "GPUPipelineError")?;
    Ok(string_value(ec, &error.name()))
}
fn get_pipeline_error_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let error = downcast::<GpuPipelineError>(this, ec, "GPUPipelineError")?;
    Ok(string_value(ec, &error.message()))
}
