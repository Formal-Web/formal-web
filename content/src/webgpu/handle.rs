use std::rc::Rc;

use ipc_messages::webgpu::ObjectId;

/// A reference-counted handle to a WebGPU object id. When the last clone is
/// dropped (the wrapper was collected), the id is appended to the realm's
/// list for the event loop to release. Drop performs no engine call and no
/// IPC.
#[derive(Clone)]
pub(crate) struct ObjectHandle {
    inner: Rc<ObjectHandleInner>,
}

struct ObjectHandleInner {
    id: ObjectId,
    collected: Rc<std::cell::RefCell<Vec<ObjectId>>>,
}

impl ObjectHandle {
    pub(crate) fn new(id: ObjectId, collected: Rc<std::cell::RefCell<Vec<ObjectId>>>) -> Self {
        Self {
            inner: Rc::new(ObjectHandleInner { id, collected }),
        }
    }

    pub(crate) fn id(&self) -> ObjectId {
        self.inner.id
    }
}

impl Drop for ObjectHandleInner {
    fn drop(&mut self) {
        self.collected.borrow_mut().push(self.id);
    }
}
