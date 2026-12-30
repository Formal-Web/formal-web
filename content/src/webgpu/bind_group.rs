use std::cell::RefCell;
use std::rc::Rc;

use js_engine::gc_struct;

use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;

/// <https://www.w3.org/TR/webgpu/#gpubindgroup>
#[gc_struct]
pub(crate) struct GpuBindGroup {
    /// The IPC handle for the backend bind group object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuBindGroup {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuBindGroup {
    pub(crate) fn with_label(handle: ObjectHandle, label: String) -> Self {
        Self {
            handle,
            label: Rc::new(RefCell::new(label)),
        }
    }
}
