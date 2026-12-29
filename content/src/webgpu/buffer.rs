use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc::IpcSharedRegion;
use ipc_messages::webgpu::{Call, ClientId, MapResult, ObjectId, RequestId};
use js_engine::gc::{GcCell, gc_cell_new};
use js_engine::{Completion, ExecutionContext, JsTypes, gc_struct};

use crate::js::Types;
use crate::webgpu::common::GpuObjectBase;
use crate::webgpu::error::{abort_error, operation_error};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{add_pending, send_call, send_call_with_shmem, take_pending};
use crate::webidl::{create_array_buffer_from_bytes, rejected_promise};

type JsValue = <Types as JsTypes>::JsValue;
type ArrayBuffer = <Types as JsTypes>::ArrayBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapState {
    Unmapped,
    Pending,
    Mapped,
}

impl MapState {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Unmapped => "unmapped",
            Self::Pending => "pending",
            Self::Mapped => "mapped",
        }
    }
}

pub(crate) struct ActiveMapping {
    pub(crate) mode_flags: u32,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) bytes: Vec<u8>,
}

pub(crate) struct BufferState {
    pub(crate) client: ClientId,
    pub(crate) device: ObjectId,
    pub(crate) buffer: ObjectId,
    pub(crate) size: u64,
    pub(crate) usage: u32,
    pub(crate) map_state: MapState,
    pub(crate) pending_map: Option<RequestId>,
    pub(crate) mapping: Option<ActiveMapping>,
    pub(crate) destroyed: bool,
}

#[gc_struct]
pub(crate) struct MappedView {
    #[ignore_trace]
    offset: u64,
    #[ignore_trace]
    size: u64,
    array_buffer: ArrayBuffer,
}

/// The shared buffer state a device holds to unmap its buffers on destroy,
/// without retaining the wrapper's object-release handle.
#[gc_struct]
pub(crate) struct BufferShared {
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<BufferState>>,
    pub(crate) views: GcCell<Vec<MappedView>>,
}

/// <https://www.w3.org/TR/webgpu/#gpubuffer>
#[gc_struct]
pub(crate) struct GpuBuffer {
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<BufferState>>,
    views: GcCell<Vec<MappedView>>,
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    #[ignore_trace]
    next_request: Rc<Cell<usize>>,
    #[ignore_trace]
    label: Rc<RefCell<String>>,
}

impl GpuObjectBase for GpuBuffer {
    fn label(&self) -> &Rc<RefCell<String>> {
        &self.label
    }
}

impl GpuBuffer {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        client: ClientId,
        device: ObjectId,
        buffer: ObjectId,
        size: u64,
        usage: u32,
        mapped_bytes: Option<Vec<u8>>,
        label: String,
        handle: ObjectHandle,
        next_request: Rc<Cell<usize>>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Self {
        let (map_state, mapping) = if let Some(bytes) = mapped_bytes {
            (
                MapState::Mapped,
                Some(ActiveMapping {
                    mode_flags: 0x2,
                    offset: 0,
                    size,
                    bytes,
                }),
            )
        } else {
            (MapState::Unmapped, None)
        };
        Self {
            state: Rc::new(RefCell::new(BufferState {
                client,
                device,
                buffer,
                size,
                usage,
                map_state,
                pending_map: None,
                mapping,
                destroyed: false,
            })),
            views: gc_cell_new(Vec::new(), ec),
            handle,
            next_request,
            label: Rc::new(RefCell::new(label)),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-size>
    pub(crate) fn size(&self) -> u64 {
        self.state.borrow().size
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-usage>
    pub(crate) fn usage(&self) -> u32 {
        self.state.borrow().usage
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapstate>
    pub(crate) fn map_state(&self) -> &'static str {
        self.state.borrow().map_state.as_str()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
    pub(crate) fn map_async(
        &self,
        mode_flags: u32,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Step 1: Let contentTimeline be the current Content timeline.
        let _ = "content timeline";
        let (device, client, buffer_size, buffer) = {
            let state = self.state.borrow();
            (state.device, state.client, state.size, self.handle.id())
        };
        // Step 2: If this.mapState is not "unmapped":
        if self.state.borrow().map_state != MapState::Unmapped {
            // Step 2.1: Issue the early-reject steps on the Device timeline of this.[[device]].
            send_call(
                ec,
                client,
                Call::ReportValidationError {
                    device,
                    message: String::from("buffer map state is not unmapped"),
                },
            )?;
            // Step 2.2: Return a promise rejected with OperationError.
            let reason = operation_error(ec);
            let promise = rejected_promise(reason, ec)?;
            return Ok(Types::value_from_object(promise));
        }
        // Step 3: Let p be a new Promise.
        let (promise, resolvers) = ec.new_promise_pending()?;
        // Step 4: Set this.[[pending_map]] to p.
        let request = RequestId(self.next_request.get());
        self.next_request.set(request.0 + 1);
        let range_size = size.unwrap_or_else(|| buffer_size.saturating_sub(offset));
        {
            let mut state = self.state.borrow_mut();
            state.pending_map = Some(request);
            state.map_state = MapState::Pending;
        }
        // Step 5: Issue the validation steps on the Device timeline of this.[[device]].
        // Note: the rangeSize computation of the device-timeline validation
        // steps is performed here so the command carries the resolved range.
        add_pending(
            ec,
            WebGpuPending::Map {
                request,
                device,
                mode_flags,
                offset,
                size: range_size,
                state: Rc::clone(&self.state),
                resolvers,
            },
        )?;
        send_call(
            ec,
            client,
            Call::MapAsync {
                buffer,
                request,
                mode_flags,
                offset,
                size: range_size,
            },
        )?;
        // Step 6: Return p.
        Ok(promise)
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-getmappedrange>
    pub(crate) fn get_mapped_range(
        &self,
        offset: Option<u64>,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        let offset = offset.unwrap_or(0);
        let (buffer_size, mapping_info) = {
            let state = self.state.borrow();
            let range = state.mapping.as_ref().map(|mapping| {
                (
                    mapping.offset,
                    mapping.size,
                    mapping.mode_flags,
                    mapping.bytes.clone(),
                )
            });
            (state.size, range)
        };
        // Step 1: If size is missing: Let rangeSize be max(0, this.size - offset).
        // Otherwise, let rangeSize be size.
        let range_size = size.unwrap_or_else(|| buffer_size.saturating_sub(offset));
        // Step 2: Check the conditions; throw OperationError and return.
        let Some((mapping_offset, mapping_size, _mode, bytes)) = mapping_info else {
            return Err(operation_error(ec));
        };
        let overlaps = {
            let views = self.views.borrow(ec);
            views.iter().any(|view| {
                let view_end = view.offset + view.size;
                let range_end = offset.saturating_add(range_size);
                offset < view_end && view.offset < range_end
            })
        };
        let valid = offset.is_multiple_of(8)
            && range_size.is_multiple_of(4)
            && offset >= mapping_offset
            && offset
                .checked_add(range_size)
                .is_some_and(|end| end <= mapping_offset + mapping_size)
            && !overlaps;
        if !valid {
            return Err(operation_error(ec));
        }
        // Step 3: Let data be this.[[mapping]].data.
        let relative = (offset - mapping_offset) as usize;
        let length = range_size as usize;
        let view_bytes = bytes
            .get(relative..relative.saturating_add(length))
            .unwrap_or(&[]);
        // Step 4: Let view be ! create an ArrayBuffer of size rangeSize...
        let array_buffer = create_array_buffer_from_bytes(view_bytes, ec)?;
        // Step 5: Set view.[[ArrayBufferDetachKey]] to "WebGPUBufferMapping".
        if ec.array_buffer_detach_key_supported() {
            let key = ec.value_from_string(ec.js_string_from_str("WebGPUBufferMapping"));
            ec.set_array_buffer_detach_key(&array_buffer, key)?;
        }
        // Step 6: Append view to this.[[mapping]].views.
        self.views.borrow_mut(ec).push(MappedView {
            offset,
            size: range_size,
            array_buffer: array_buffer.clone(),
        });
        // Step 7: Return view.
        Ok(Types::value_from_object(Types::object_from_array_buffer(
            array_buffer,
        )))
    }

    pub(crate) fn shared(&self) -> BufferShared {
        BufferShared {
            state: Rc::clone(&self.state),
            views: self.views.clone(),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
    pub(crate) fn unmap(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        unmap_shared(&self.shared(), ec)
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
pub(crate) fn unmap_shared(
    shared: &BufferShared,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    let (device, client, buffer, pending_map) = {
        let state = shared.state.borrow();
        (state.device, state.client, state.buffer, state.pending_map)
    };
    // Step 1: If this.[[pending_map]] is not null:
    if let Some(request) = pending_map {
        // Step 1.1: Reject this.[[pending_map]] with an AbortError.
        reject_pending_map(ec, request)?;
        // Step 1.2: Set this.[[pending_map]] to null.
        shared.state.borrow_mut().pending_map = None;
        shared.state.borrow_mut().map_state = MapState::Unmapped;
    }
    // Step 2: If this.[[mapping]] is null: Return.
    let mapping = shared.state.borrow_mut().mapping.take();
    shared.state.borrow_mut().map_state = MapState::Unmapped;
    let Some(mapping) = mapping else {
        // Note: A pending map is cancelled on the backend with Unmap so
        // a late map callback cannot leave the buffer mapped.
        if pending_map.is_some() {
            send_call(
                ec,
                client,
                Call::Unmap {
                    buffer,
                    data_shmem_key: None,
                    data_len: 0,
                },
            )?;
        }
        return Ok(());
    };
    // Step 3: For each ArrayBuffer ab in this.[[mapping]].views:
    // Perform DetachArrayBuffer(ab, "WebGPUBufferMapping").
    let views = shared.views.take_all(ec);
    let mut updated_bytes = mapping.bytes;
    for view in views {
        // Step 4: Let bufferUpdate be null. If the mapping mode contains
        // WRITE, the view's current bytes are the mapping data.
        if mapping.mode_flags & 0x2 != 0
            && let Some(view_bytes) = ec.array_buffer_data(&view.array_buffer)
        {
            let offset = (view.offset.saturating_sub(mapping.offset)) as usize;
            let end = offset
                .saturating_add(view.size as usize)
                .min(updated_bytes.len());
            if offset < updated_bytes.len() && offset < end {
                let length = end - offset;
                let copy = view_bytes.len().min(length);
                updated_bytes[offset..offset + copy].copy_from_slice(&view_bytes[..copy]);
            }
        }
        let key = if ec.array_buffer_detach_key_supported() {
            Some(ec.value_from_string(ec.js_string_from_str("WebGPUBufferMapping")))
        } else {
            None
        };
        ec.detach_array_buffer(view.array_buffer.clone(), key)?;
    }
    // Step 5: Let bufferUpdate be null. If this.[[mapping]].mode contains WRITE:
    let buffer_update = if mapping.mode_flags & 0x2 != 0 {
        Some(updated_bytes)
    } else {
        None
    };
    // Step 6: Set this.[[mapping]] to null.
    // Note: mapping is owned here and drops at the end of the function.
    // Step 7: Issue the subsequent steps on the Device timeline of this.[[device]].
    // Note: the device timeline steps write the bytes on the queue timeline
    // and mark the buffer available; the backend performs them.
    if let Some(data) = buffer_update {
        let mut shmem = std::collections::HashMap::new();
        let region = IpcSharedRegion::from_bytes(&data);
        shmem.insert(0usize, region);
        send_call_with_shmem(
            ec,
            client,
            Call::Unmap {
                buffer,
                data_shmem_key: Some(0),
                data_len: data.len(),
            },
            shmem,
        )?;
    } else {
        send_call(
            ec,
            client,
            Call::Unmap {
                buffer,
                data_shmem_key: None,
                data_len: 0,
            },
        )?;
    }
    let _ = device;
    Ok(())
}

impl GpuBuffer {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Note: destroying a buffer unmaps it first, detaching its views and
        // cancelling a pending map; then the backend destroys the wgpu buffer.
        self.unmap(ec)?;
        let client = self.state.borrow().client;
        let buffer = self.handle.id();
        self.state.borrow_mut().destroyed = true;
        send_call(ec, client, Call::DestroyBuffer { buffer })
    }
}

fn reject_pending_map(
    ec: &mut dyn ExecutionContext<Types>,
    request: RequestId,
) -> Completion<(), Types> {
    let Some(pending) = take_pending(ec, request)? else {
        return Ok(());
    };
    let WebGpuPending::Map { resolvers, .. } = &pending else {
        return Ok(());
    };
    let reason = abort_error(ec);
    if let Err(reject_error) = resolvers.clone().reject(reason, ec) {
        log::error!(
            "failed to reject cancelled map promise: {}",
            reject_error.display()
        );
    }
    Ok(())
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
pub(crate) fn handle_map_reply(
    pending: &WebGpuPending,
    result: MapResult,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    let WebGpuPending::Map {
        request,
        device,
        mode_flags,
        offset,
        size,
        state,
        resolvers,
    } = pending
    else {
        return Ok(());
    };
    let request = *request;
    let mode_flags = *mode_flags;
    let offset = *offset;
    let size = *size;
    let state = Rc::clone(state);
    let resolvers = resolvers.clone();
    let _ = device;
    let current = { state.borrow().pending_map == Some(request) };
    if !current {
        return Ok(());
    }
    // Content timeline resolution steps: on success update the mapping state
    // and resolve promise with undefined; on failure reject with AbortError
    // or OperationError. A stale reply is dropped.
    match result {
        MapResult::Mapped { bytes } => {
            let data = if mode_flags & 0x1 != 0 {
                bytes
                    .map(|shared| shared.to_vec())
                    .unwrap_or_else(|| vec![0; size as usize])
            } else {
                vec![0; size as usize]
            };
            {
                let mut state = state.borrow_mut();
                state.pending_map = None;
                state.map_state = MapState::Mapped;
                state.mapping = Some(ActiveMapping {
                    mode_flags,
                    offset,
                    size,
                    bytes: data,
                });
            }
            if let Err(resolve_error) = resolvers.resolve(ec.value_undefined(), ec) {
                log::error!("failed to resolve map promise: {}", resolve_error.display());
            }
        }
        MapResult::Failed { aborted } => {
            {
                let mut state = state.borrow_mut();
                state.pending_map = None;
                state.map_state = MapState::Unmapped;
            }
            let reason = if aborted {
                abort_error(ec)
            } else {
                operation_error(ec)
            };
            if let Err(reject_error) = resolvers.reject(reason, ec) {
                log::error!("failed to reject map promise: {}", reject_error.display());
            }
        }
    }
    Ok(())
}
