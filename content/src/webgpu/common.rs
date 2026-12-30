use std::cell::RefCell;
use std::rc::Rc;

/// <https://www.w3.org/TR/webgpu/#gpuobjectbase>
pub(crate) trait GpuObjectBase {
    fn label(&self) -> &Rc<RefCell<String>>;
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
pub(crate) fn label_value(base: &impl GpuObjectBase) -> String {
    base.label().borrow().clone()
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
pub(crate) fn set_label_value(base: &impl GpuObjectBase, value: String) {
    *base.label().borrow_mut() = value;
}

pub(crate) fn typed_array_element_byte_size(element_type: js_engine::TypedArrayElementType) -> u64 {
    use js_engine::TypedArrayElementType;
    match element_type {
        TypedArrayElementType::Int8
        | TypedArrayElementType::Uint8
        | TypedArrayElementType::Uint8Clamped => 1,
        TypedArrayElementType::Int16
        | TypedArrayElementType::Uint16
        | TypedArrayElementType::Float16 => 2,
        TypedArrayElementType::Int32
        | TypedArrayElementType::Uint32
        | TypedArrayElementType::Float32 => 4,
        TypedArrayElementType::Float64
        | TypedArrayElementType::BigInt64
        | TypedArrayElementType::BigUint64 => 8,
    }
}
