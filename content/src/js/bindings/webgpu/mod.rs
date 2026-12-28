//! JS bindings glue for WebGPU.
//!
//! <https://www.w3.org/TR/webgpu/>

use ipc_messages::webgpu::{
    AdapterOptions, BindGroupDescriptor, BindGroupEntryDescriptor, BufferDescriptor,
    ComputePipelineDescriptor, DeviceDescriptor, ErrorFilter, ObjectId, PowerPreference,
    ShaderModuleDescriptor,
};
use js_engine::{Completion, ExecutionContext, JsTypes};
use wgpu_types::{BufferUsages, Features, Limits};

use crate::html::event_handler::{
    event_handler_idl_attribute_getter, event_handler_idl_attribute_setter,
};
use crate::js::Types;
use crate::js::downcast::event_target_from_js_object;
use crate::webgpu::adapter::{
    GpuAdapter, GpuAdapterInfo, GpuSupportedFeatures, GpuSupportedLimits, WgslLanguageFeatures,
};
use crate::webgpu::bind_group::GpuBindGroup;
use crate::webgpu::buffer::GpuBuffer;
use crate::webgpu::command_encoder::{GpuCommandBuffer, GpuCommandEncoder, GpuComputePassEncoder};
use crate::webgpu::common::{GpuObjectBase, label_value, set_label_value};
use crate::webgpu::device::GpuDevice;
use crate::webgpu::error::{
    GpuError, GpuInternalError, GpuOutOfMemoryError, GpuPipelineError, GpuUncapturedErrorEvent,
    GpuValidationError,
};
use crate::webgpu::gpu::Gpu;
use crate::webgpu::pipeline::{GpuBindGroupLayout, GpuComputePipeline};
use crate::webgpu::queue::GpuQueue;
use crate::webgpu::shader_module::{GpuCompilationInfo, GpuCompilationMessage, GpuShaderModule};
use crate::webidl::bindings::{
    AttributeDef, ConstantDef, InterfaceDefinition, OperationDef, WebIdlInterface, WebIdlNamespace,
    create_interface_instance, register_namespace_spec,
};
use crate::webidl::dictionary::{DictionaryAccess, convert_js_to_dictionary};
use crate::webidl::{
    AllowSharedBufferSource, ExceptionBehavior, callback_function_value,
    convert_js_to_allow_shared_buffer_source, convert_js_to_enumeration, convert_js_to_sequence,
    convert_js_to_unsigned_long_long, convert_js_to_usv_string, enforce_range_unsigned_long,
    invoke_callback_function, nullable_value,
};

type JsValue = <Types as JsTypes>::JsValue;
type JsObject = <Types as JsTypes>::JsObject;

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
    let feature_level = member_string(&dict, "featureLevel", "core", ec)?;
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
            let feature = ipc_messages::webgpu::feature_by_name(&name).ok_or_else(|| {
                ec.new_type_error(&format!("{name} is not a valid GPUFeatureName"))
            })?;
            required_features |= feature;
        }
    }
    let mut required_limits = Limits::defaults();
    let mut invalid_required_limits = false;
    if let Some(limits_value) = dict.get_member("requiredLimits", ec)? {
        let entries = crate::webidl::convert_js_to_record(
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
            let Some(value) = value else {
                continue;
            };
            if (name == "minUniformBufferOffsetAlignment"
                || name == "minStorageBufferOffsetAlignment")
                && (value == 0 || value >= (1u64 << 32) || !value.is_power_of_two())
            {
                invalid_required_limits = true;
                continue;
            }
            if !ipc_messages::webgpu::set_limit(&mut required_limits, &name, value) {
                invalid_required_limits = true;
            }
        }
    }
    Ok(DeviceDescriptor {
        label,
        required_features,
        required_limits,
        invalid_required_limits,
    })
}

fn convert_buffer_descriptor(
    value: Option<&JsValue>,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<BufferDescriptor, Types> {
    let dict = dictionary(value, ec)?;
    let label = member_string(&dict, "label", "", ec)?;
    let size = required_u64(&dict, "size", ec)?;
    let usage_value = required_member(&dict, "usage", ec)?;
    let usage_bits = enforce_range_unsigned_long(&usage_value, ec)?;
    let mapped_at_creation = member_bool(&dict, "mappedAtCreation", false, ec)?;
    Ok(BufferDescriptor {
        label,
        size,
        usage: BufferUsages::from_bits_truncate(usage_bits),
        mapped_at_creation,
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
        return Err(ec.new_type_error("GPUPipelineLayout is not implemented"));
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
    Ok(ComputePipelineDescriptor {
        label,
        layout,
        module,
        entry_point,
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
            buffer: buffer_id,
            offset: 0,
            size: None,
        });
    }
    let dict = convert_js_to_dictionary(resource, ec)?;
    if let Some(buffer_value) = dict.get_member("buffer", ec)? {
        let buffer = buffer_id_from_value(&buffer_value, ec)?;
        let offset = member_optional_u64(&dict, "offset", ec)?.unwrap_or(0);
        let size = member_optional_u64(&dict, "size", ec)?;
        return Ok(BindGroupEntryDescriptor {
            binding,
            buffer,
            offset,
            size,
        });
    }
    Err(ec.new_type_error("unsupported GPUBindingResource"))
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
    gpu.wgsl_language_features(ec)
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
    Ok(Types::value_from_object(adapter.features_object(ec)?))
}

fn get_adapter_limits(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let adapter = downcast::<GpuAdapter>(this, ec, "GPUAdapter")?;
    Ok(Types::value_from_object(adapter.limits_object(ec)?))
}

fn get_adapter_info(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let adapter = downcast::<GpuAdapter>(this, ec, "GPUAdapter")?;
    Ok(Types::value_from_object(adapter.info_object(ec)?))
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
    ($def:ident, $fn_name:ident, $member:literal) => {
        fn $fn_name(
            this: &JsValue,
            _args: &[JsValue],
            ec: &mut dyn ExecutionContext<Types>,
        ) -> Completion<JsValue, Types> {
            let limits = downcast::<GpuSupportedLimits>(this, ec, "GPUSupportedLimits")?;
            let value = limits.value($member);
            Ok(ec.value_from_number(value as f64))
        }
        attribute!($def, $member, $fn_name);
    };
}

fn define_limit_attributes(def: &mut InterfaceDefinition<Types>) {
    limit_attribute!(def, get_max_texture_dimension_1d, "maxTextureDimension1D");
    limit_attribute!(def, get_max_texture_dimension_2d, "maxTextureDimension2D");
    limit_attribute!(def, get_max_texture_dimension_3d, "maxTextureDimension3D");
    limit_attribute!(def, get_max_texture_array_layers, "maxTextureArrayLayers");
    limit_attribute!(def, get_max_bind_groups, "maxBindGroups");
    limit_attribute!(
        def,
        get_max_bind_groups_plus_vertex_buffers,
        "maxBindGroupsPlusVertexBuffers"
    );
    limit_attribute!(
        def,
        get_max_bindings_per_bind_group,
        "maxBindingsPerBindGroup"
    );
    limit_attribute!(
        def,
        get_max_dynamic_uniform_buffers_per_pipeline_layout,
        "maxDynamicUniformBuffersPerPipelineLayout"
    );
    limit_attribute!(
        def,
        get_max_dynamic_storage_buffers_per_pipeline_layout,
        "maxDynamicStorageBuffersPerPipelineLayout"
    );
    limit_attribute!(
        def,
        get_max_sampled_textures_per_shader_stage,
        "maxSampledTexturesPerShaderStage"
    );
    limit_attribute!(
        def,
        get_max_samplers_per_shader_stage,
        "maxSamplersPerShaderStage"
    );
    limit_attribute!(
        def,
        get_max_storage_buffers_per_shader_stage,
        "maxStorageBuffersPerShaderStage"
    );
    limit_attribute!(
        def,
        get_max_storage_buffers_in_vertex_stage,
        "maxStorageBuffersInVertexStage"
    );
    limit_attribute!(
        def,
        get_max_storage_buffers_in_fragment_stage,
        "maxStorageBuffersInFragmentStage"
    );
    limit_attribute!(
        def,
        get_max_storage_textures_per_shader_stage,
        "maxStorageTexturesPerShaderStage"
    );
    limit_attribute!(
        def,
        get_max_storage_textures_in_vertex_stage,
        "maxStorageTexturesInVertexStage"
    );
    limit_attribute!(
        def,
        get_max_storage_textures_in_fragment_stage,
        "maxStorageTexturesInFragmentStage"
    );
    limit_attribute!(
        def,
        get_max_uniform_buffers_per_shader_stage,
        "maxUniformBuffersPerShaderStage"
    );
    limit_attribute!(
        def,
        get_max_uniform_buffer_binding_size,
        "maxUniformBufferBindingSize"
    );
    limit_attribute!(
        def,
        get_max_storage_buffer_binding_size,
        "maxStorageBufferBindingSize"
    );
    limit_attribute!(
        def,
        get_min_uniform_buffer_offset_alignment,
        "minUniformBufferOffsetAlignment"
    );
    limit_attribute!(
        def,
        get_min_storage_buffer_offset_alignment,
        "minStorageBufferOffsetAlignment"
    );
    limit_attribute!(def, get_max_vertex_buffers, "maxVertexBuffers");
    limit_attribute!(def, get_max_buffer_size, "maxBufferSize");
    limit_attribute!(def, get_max_vertex_attributes, "maxVertexAttributes");
    limit_attribute!(
        def,
        get_max_vertex_buffer_array_stride,
        "maxVertexBufferArrayStride"
    );
    limit_attribute!(
        def,
        get_max_inter_stage_shader_variables,
        "maxInterStageShaderVariables"
    );
    limit_attribute!(def, get_max_color_attachments, "maxColorAttachments");
    limit_attribute!(
        def,
        get_max_color_attachment_bytes_per_sample,
        "maxColorAttachmentBytesPerSample"
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_storage_size,
        "maxComputeWorkgroupStorageSize"
    );
    limit_attribute!(
        def,
        get_max_compute_invocations_per_workgroup,
        "maxComputeInvocationsPerWorkgroup"
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_size_x,
        "maxComputeWorkgroupSizeX"
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_size_y,
        "maxComputeWorkgroupSizeY"
    );
    limit_attribute!(
        def,
        get_max_compute_workgroup_size_z,
        "maxComputeWorkgroupSizeZ"
    );
    limit_attribute!(
        def,
        get_max_compute_workgroups_per_dimension,
        "maxComputeWorkgroupsPerDimension"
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
        operation!(def, "createShaderModule", 1, device_create_shader_module);
        operation!(def, "createBindGroup", 1, device_create_bind_group);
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
    Ok(Types::value_from_object(device.features_object(ec)?))
}
fn get_device_limits(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    Ok(Types::value_from_object(device.limits_object(ec)?))
}
fn get_device_adapter_info(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    Ok(Types::value_from_object(device.adapter_info_object(ec)?))
}
fn get_device_queue(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    Ok(Types::value_from_object(device.queue_object(ec)?))
}
fn get_device_lost(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    Ok(Types::value_from_object(device.lost_promise_object(ec)?))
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
    Ok(Types::value_from_object(
        device.create_buffer(descriptor, ec)?,
    ))
}
fn device_create_shader_module(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_shader_module_descriptor(args.first(), ec)?;
    Ok(Types::value_from_object(
        device.create_shader_module(descriptor, ec)?,
    ))
}
fn device_create_bind_group(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_bind_group_descriptor(args.first(), ec)?;
    Ok(Types::value_from_object(
        device.create_bind_group(descriptor, ec)?,
    ))
}
fn device_create_compute_pipeline(
    this: &JsValue,
    args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let device = downcast::<GpuDevice>(this, ec, "GPUDevice")?;
    let descriptor = convert_compute_pipeline_descriptor(args.first(), ec)?;
    Ok(Types::value_from_object(
        device.create_compute_pipeline(descriptor, ec)?,
    ))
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
    Ok(Types::value_from_object(
        device.create_command_encoder(label, ec)?,
    ))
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
    Ok(Types::value_from_object(
        pipeline.get_bind_group_layout(index, ec)?,
    ))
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
        operation!(def, "copyBufferToBuffer", 5, encoder_copy_buffer_to_buffer);
        operation!(def, "finish", 0, encoder_finish);
    }
}
fn encoder_begin_compute_pass(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    Ok(Types::value_from_object(encoder.begin_compute_pass(ec)?))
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
fn encoder_finish(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let encoder = downcast::<GpuCommandEncoder>(this, ec, "GPUCommandEncoder")?;
    Ok(Types::value_from_object(encoder.finish(ec)?))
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
        operation!(def, "dispatchWorkgroups", 1, pass_dispatch_workgroups);
        operation!(
            def,
            "dispatchWorkgroupsIndirect",
            2,
            pass_dispatch_workgroups_indirect
        );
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
    let offsets = match args.get(2) {
        Some(value) if !Types::value_is_undefined(value) => {
            convert_js_to_sequence(value.clone(), ec, |item, ec| {
                let offset = convert_js_to_unsigned_long_long(&item, ec)?;
                Ok(offset as u32)
            })?
        }
        _ => Vec::new(),
    };
    pass.set_bind_group(index, group, offsets, ec)?;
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
fn pass_end(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    let pass = downcast::<GpuComputePassEncoder>(this, ec, "GPUComputePassEncoder")?;
    pass.end(ec)?;
    Ok(ec.value_undefined())
}

// ── Errors ────────────────────────────────────────────────────────────────

fn error_message<T: Clone + 'static>(
    this: &JsValue,
    ec: &mut dyn ExecutionContext<Types>,
    _name: &str,
    message: impl FnOnce(&T) -> String,
) -> Completion<JsValue, Types> {
    let error = downcast::<T>(this, ec, "GPUError")?;
    Ok(string_value(ec, &message(&error)))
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
    error_message::<GpuError>(this, ec, "GPUError", |error| error.message())
}

macro_rules! error_interface {
    ($ty:ty, $name:literal, $getter:ident) => {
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
            fn define_members(def: &mut InterfaceDefinition<Types>) {
                attribute!(def, "message", $getter);
            }
        }
    };
}

error_interface!(
    GpuValidationError,
    "GPUValidationError",
    get_validation_error_message
);
error_interface!(
    GpuOutOfMemoryError,
    "GPUOutOfMemoryError",
    get_out_of_memory_error_message
);
error_interface!(
    GpuInternalError,
    "GPUInternalError",
    get_internal_error_message
);

fn get_validation_error_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    error_message::<GpuValidationError>(this, ec, "GPUValidationError", |error| error.message())
}
fn get_out_of_memory_error_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    error_message::<GpuOutOfMemoryError>(this, ec, "GPUOutOfMemoryError", |error| error.message())
}
fn get_internal_error_message(
    this: &JsValue,
    _args: &[JsValue],
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<JsValue, Types> {
    error_message::<GpuInternalError>(this, ec, "GPUInternalError", |error| error.message())
}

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
    Ok(Types::value_from_object(event.error()))
}

pub(crate) fn install_namespaces<E>(engine: &mut E) -> Completion<(), Types>
where
    E: js_engine::JsEngine<Types> + ExecutionContext<Types>,
{
    register_namespace_spec::<Types, GpuBufferUsageNamespace, E>(engine)?;
    register_namespace_spec::<Types, GpuMapModeNamespace, E>(engine)
}

impl WebIdlInterface<Types> for GpuPipelineError {
    const NAME: &'static str = "GPUPipelineError";
    fn parent_name() -> Option<&'static str> {
        Some("DOMException")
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
