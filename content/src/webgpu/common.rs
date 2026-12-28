use std::cell::RefCell;
use std::rc::Rc;

/// The `GPUObjectBase` mixin shared by WebGPU platform objects.
///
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
