use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc::IpcSharedRegion;
use ipc_messages::webgpu::{ClientId, DeviceTimeline, MapResult, ObjectId, RequestId};
use js_engine::gc::{GcCell, gc_cell_new};
use js_engine::{Completion, ExecutionContext, JsTypes, gc_struct};

use crate::html::GlobalScope;
use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::error::{abort_error, operation_error};
use crate::webgpu::handle::ObjectHandle;
use crate::webgpu::object_base::GpuObjectBase;
use crate::webgpu::pending::WebGpuPending;
use crate::webgpu::{add_pending, send_call, send_call_with_shmem, trace_client, trace_id};
use crate::webidl::{create_array_buffer_from_bytes, rejected_promise};

type JsValue = <Types as JsTypes>::JsValue;
type ArrayBuffer = <Types as JsTypes>::ArrayBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MapState {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffermapstate-unmapped>
    Unmapped,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffermapstate-pending>
    Pending,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffermapstate-mapped>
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
    /// The `GPUMapMode` flags the mapping was created with.
    pub(crate) mode_flags: u32,
    /// The byte offset of the mapped range within the buffer.
    pub(crate) offset: u64,
    /// The byte length of the mapped range.
    pub(crate) size: u64,
    /// The mapped bytes, synchronized with the mapping's ArrayBuffer views.
    pub(crate) bytes: Vec<u8>,
}

/// A byte range written through a WRITE mapping, kept in write order.
struct WrittenRange {
    /// The byte offset of the range within the buffer.
    offset: u64,
    /// The bytes written to the range.
    bytes: Vec<u8>,
}

pub(crate) struct BufferState {
    /// The WebGPU client this buffer belongs to.
    pub(crate) client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-device-slot>
    pub(crate) device: ObjectId,
    /// The backend buffer object id.
    pub(crate) buffer: ObjectId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-size>
    pub(crate) size: u64,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-usage>
    pub(crate) usage: u32,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapstate>
    pub(crate) map_state: MapState,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-pending_map-slot>
    pub(crate) pending_map: Option<RequestId>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapping-slot>
    pub(crate) mapping: Option<ActiveMapping>,
    /// Bytes written through previous WRITE mappings. A buffer with MAP_WRITE
    /// can only also have COPY_SRC, so the GPU never writes it; these ranges
    /// are the buffer's contents when the next mapping starts.
    write_ranges: Vec<WrittenRange>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-internal-state-slot>
    pub(crate) destroyed: bool,
}

#[gc_struct]
pub(crate) struct MappedView {
    /// The byte offset of the view within the buffer.
    #[ignore_trace]
    offset: u64,
    /// The byte length of the view.
    #[ignore_trace]
    size: u64,
    /// The ArrayBuffer returned by `getMappedRange` for this view.
    array_buffer: ArrayBuffer,
}

/// The shared buffer state a device holds to unmap its buffers on destroy,
/// without retaining the wrapper's object-release handle.
#[gc_struct]
pub(crate) struct BufferShared {
    /// The buffer's mapping and lifecycle state.
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<BufferState>>,
    /// The ArrayBuffer views created from the active mapping.
    pub(crate) views: GcCell<Vec<MappedView>>,
}

/// <https://www.w3.org/TR/webgpu/#gpubuffer>
#[gc_struct]
pub(crate) struct GpuBuffer {
    /// The buffer's mapping and lifecycle state.
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<BufferState>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapping-slot>
    views: GcCell<Vec<MappedView>>,
    /// The IPC handle for the backend buffer object.
    #[ignore_trace]
    pub(crate) handle: ObjectHandle,
    /// The allocator for request ids created for this buffer.
    #[ignore_trace]
    next_request: Rc<Cell<usize>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpuobjectbase-label>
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
                write_ranges: Vec::new(),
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
    /// Content timeline steps:
    pub(crate) fn map_state(&self) -> &'static str {
        // Step 1: If this.[[mapping]] is not null, return "mapped".
        // Step 2: If this.[[pending_map]] is not null, return "pending".
        // Step 3: Return "unmapped".
        // Note: the derived state is mirrored in the `map_state` slot as the
        // mapping and pending_map slots change.
        self.state.borrow().map_state.as_str()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
    /// Content timeline steps:
    pub(crate) fn map_async(
        &self,
        mode_flags: u32,
        offset: u64,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        // Note: These are the Content timeline steps of GPUBuffer.mapAsync; the Device timeline validation steps run in graphics handle_map_async and the later Content timeline steps run in resolve_map_reply.
        // Step 1: Let contentTimeline be the current Content timeline.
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
                DeviceTimeline::MapAsyncEarlyRejectSteps { device },
            )?;
            let request = RequestId(self.next_request.get());
            self.next_request.set(request.0 + 1);
            log_tla_event(
                ec,
                "WebGPU",
                "MapAsyncRejectedCall",
                vec![
                    trace_id(client, request.0),
                    trace_id(client, device.0),
                    trace_id(client, buffer.0),
                    trace_client(client),
                ],
            );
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
        let mode = if mode_flags == 0x1 { "read" } else { "write" };
        log_tla_event(
            ec,
            "WebGPU",
            "MapAsyncCall",
            vec![
                trace_id(client, request.0),
                trace_id(client, device.0),
                trace_id(client, buffer.0),
                String::from(mode),
                trace_client(client),
            ],
        );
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
            DeviceTimeline::MapAsyncValidationSteps {
                device,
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
    /// Content timeline steps:
    pub(crate) fn get_mapped_range(
        &self,
        offset: Option<u64>,
        size: Option<u64>,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsValue, Types> {
        let offset = offset.unwrap_or(0);
        let (buffer_size, client, buffer, mapping_info) = {
            let state = self.state.borrow();
            let range = state
                .mapping
                .as_ref()
                .map(|mapping| (mapping.offset, mapping.size, mapping.bytes.clone()));
            (state.size, state.client, state.buffer, range)
        };
        // Step 1: If size is missing:
        let range_size = size.unwrap_or_else(|| buffer_size.saturating_sub(offset));
        // Step 2: If any of the following conditions are unsatisfied, throw an OperationError and return.
        let Some((mapping_offset, mapping_size, bytes)) = mapping_info else {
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
        log_tla_event(
            ec,
            "WebGPU",
            "GetMappedRangeCall",
            vec![trace_id(client, buffer.0), trace_client(client)],
        );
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
        // The unmap algorithm is shared with GpuDevice::destroy and implemented
        // in unmap_shared.
        unmap_shared(&self.shared(), ec)
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
/// Content timeline steps:
pub(crate) fn unmap_shared(
    shared: &BufferShared,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    // Note: These are the Content timeline steps of GPUBuffer.unmap; step 7 issues the Device timeline subsequent steps, which run in graphics handle_unmap.
    let (client, buffer, pending_map) = {
        let state = shared.state.borrow();
        (state.client, state.buffer, state.pending_map)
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
        // Note: step 2 returns without issuing device-timeline steps; a pending
        // wgpu map is cancelled on the backend with Unmap so a late map callback
        // cannot leave the buffer mapped.
        if pending_map.is_some() {
            log_tla_event(
                ec,
                "WebGPU",
                "BufferUnmapCall",
                vec![trace_id(client, buffer.0), trace_client(client)],
            );
            send_call(
                ec,
                client,
                DeviceTimeline::BufferUnmapSubsequentSteps {
                    buffer,
                    data_shmem_key: None,
                    data_len: 0,
                },
            )?;
        }
        return Ok(());
    };
    // Step 3: For each ArrayBuffer ab in this.[[mapping]].views:
    // Note: the bufferUpdate data (step 5.1) is captured from each view's
    // mapped bytes before the view is detached.
    let views = shared.views.take_all(ec);
    let mut updated_bytes = mapping.bytes;
    for view in views {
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
        // Step 3.1: Perform DetachArrayBuffer(ab, "WebGPUBufferMapping").
        let key = if ec.array_buffer_detach_key_supported() {
            Some(ec.value_from_string(ec.js_string_from_str("WebGPUBufferMapping")))
        } else {
            None
        };
        ec.detach_array_buffer(view.array_buffer.clone(), key)?;
    }
    // Step 4: Let bufferUpdate be null.
    // Step 5: If this.[[mapping]].mode contains WRITE:
    // Step 5.1: Set bufferUpdate to { data: this.[[mapping]].data, offset: this.[[mapping]].range[0] }.
    let buffer_update = if mapping.mode_flags & 0x2 != 0 {
        Some((mapping.offset, updated_bytes))
    } else {
        None
    };
    // Step 6: Set this.[[mapping]] to null.
    // Step 7: Issue the subsequent steps on the Device timeline of this.[[device]].
    // Note: the device timeline steps run in graphics handle_unmap
    // (graphics/src/webgpu/mod.rs); bufferUpdate travels as shared memory and
    // wgpu::Buffer::unmap() performs the Queue-timeline write inside it.
    log_tla_event(
        ec,
        "WebGPU",
        "BufferUnmapCall",
        vec![trace_id(client, buffer.0), trace_client(client)],
    );
    if let Some((offset, data)) = buffer_update {
        let data_len = data.len();
        let region = IpcSharedRegion::from_bytes(&data);
        {
            let mut state = shared.state.borrow_mut();
            if state.usage & 0x2 != 0 {
                state.write_ranges.push(WrittenRange {
                    offset,
                    bytes: data,
                });
            }
        }
        let mut shmem = std::collections::HashMap::new();
        shmem.insert(0usize, region);
        send_call_with_shmem(
            ec,
            client,
            DeviceTimeline::BufferUnmapSubsequentSteps {
                buffer,
                data_shmem_key: Some(0),
                data_len,
            },
            shmem,
        )?;
    } else {
        send_call(
            ec,
            client,
            DeviceTimeline::BufferUnmapSubsequentSteps {
                buffer,
                data_shmem_key: None,
                data_len: 0,
            },
        )?;
    }
    Ok(())
}

impl GpuBuffer {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
    /// Content timeline steps:
    pub(crate) fn destroy(&self, ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
        // Step 1: Call this.unmap().
        self.unmap(ec)?;
        let client = self.state.borrow().client;
        let buffer = self.handle.id();
        {
            let mut state = self.state.borrow_mut();
            state.destroyed = true;
            state.write_ranges.clear();
            state.write_ranges.shrink_to_fit();
        }
        // Step 2: Issue the subsequent steps on the Device timeline of this.[[device]].
        // Note: the graphics process sets the device-timeline destroyed state in
        // handle_destroy_buffer.
        log_tla_event(
            ec,
            "WebGPU",
            "BufferDestroyCall",
            vec![trace_id(client, buffer.0), trace_client(client)],
        );
        send_call(
            ec,
            client,
            DeviceTimeline::BufferDestroySubsequentSteps { buffer },
        )
    }
}

fn reject_pending_map(
    ec: &mut dyn ExecutionContext<Types>,
    request: RequestId,
) -> Completion<(), Types> {
    let pending = with_global_scope(ec, |global_scope, ec| {
        Ok(global_scope.take_webgpu_pending_required(request, ec, "GPUBuffer unmap cancellation"))
    })?;
    let WebGpuPending::Map {
        device, resolvers, ..
    } = &pending
    else {
        panic!(
            "WebGPU GPUBuffer unmap cancellation for request {} matched a different pending variant",
            request.0
        );
    };
    with_global_scope(ec, |global_scope, _ec| {
        global_scope.cancel_webgpu_map(request, *device);
        Ok(())
    })?;
    let reason = abort_error(ec);
    resolvers.reject(reason, ec).map(|_| ())
}

impl GpuBuffer {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
    /// Content timeline steps:
    pub(crate) fn resolve_map_reply(
        global_scope: &GlobalScope,
        request: RequestId,
        result: MapResult,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Note: These are the "Content timeline steps" issued by the map success and map failure steps of GPUBuffer.mapAsync's device timeline step 5; the call-time content timeline steps ran in map_async.
        // Step 1: If this.[[pending_map]] != p:
        // Note: unmap() removes the pending entry and records a cancellation;
        // the promise was already rejected with AbortError, so the remaining
        // steps return.
        let Some(pending) = global_scope.take_webgpu_pending(request, ec) else {
            assert!(
                global_scope.take_webgpu_cancelled_map(request),
                "WebGPU GPUBuffer.mapAsync reply for request {} has no pending entry and was not cancelled",
                request.0
            );
            return Ok(());
        };
        let WebGpuPending::Map {
            request: pending_request,
            mode_flags,
            offset,
            size,
            state,
            resolvers,
            ..
        } = &pending
        else {
            panic!(
                "WebGPU GPUBuffer.mapAsync reply for request {} matched a different pending variant",
                request.0
            );
        };
        let request = *pending_request;
        let mode_flags = *mode_flags;
        let offset = *offset;
        let size = *size;
        let current = { state.borrow().pending_map == Some(request) };
        assert!(
            current,
            "WebGPU GPUBuffer.mapAsync reply for request {} arrived after the buffer stopped pending it",
            request.0
        );
        let client = state.borrow().client;
        let outcome = match &result {
            MapResult::Mapped { .. } => "resolved",
            MapResult::Failed { .. } => "rejected",
        };
        log_tla_event(
            ec,
            "WebGPU",
            "Settle",
            vec![
                trace_id(client, request.0),
                String::from(outcome),
                trace_client(client),
            ],
        );
        match result {
            MapResult::Mapped { bytes } => {
                // Step 2: Assert p is pending.
                // Step 3: Assert internalStateAtCompletion is "unavailable".
                // Step 4: Let mapping be initialize an active buffer mapping with mode mode and range [offset, offset + rangeSize].
                // Note: allocation failure (steps 4.1-4.2) is not reported here;
                // the backing vector is allocated up front.
                let data = if mode_flags & 0x1 != 0 {
                    bytes
                        .map(|shared| shared.to_vec())
                        .unwrap_or_else(|| vec![0; size as usize])
                } else {
                    let mut data = vec![0; size as usize];
                    let state_ref = state.borrow();
                    let map_start = offset;
                    let map_end = offset + size;
                    for range in &state_ref.write_ranges {
                        let range_start = range.offset;
                        let range_end = range_start + range.bytes.len() as u64;
                        let overlap_start = range_start.max(map_start);
                        let overlap_end = range_end.min(map_end);
                        if overlap_start < overlap_end {
                            let source_start = (overlap_start - range_start) as usize;
                            let source_end = (overlap_end - range_start) as usize;
                            let destination_start = (overlap_start - map_start) as usize;
                            let destination_end = destination_start + (source_end - source_start);
                            if destination_end <= data.len() && source_end <= range.bytes.len() {
                                data[destination_start..destination_end]
                                    .copy_from_slice(&range.bytes[source_start..source_end]);
                            }
                        }
                    }
                    data
                };
                // Step 5: Set the content of mapping.data to dataForMappedRegion.
                // Step 6: Set this.[[mapping]] to mapping.
                // Step 7: Set this.[[pending_map]] to null, and resolve p.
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
                resolvers.resolve(ec.value_undefined(), ec)?;
            }
            MapResult::Failed { aborted } => {
                // Step 2: Assert p is still pending.
                // Step 3: Set this.[[pending_map]] to null.
                // Step 4: If deviceLost:
                // Step 4.1: Reject p with an AbortError.
                // Step 4.2: Reject p with an OperationError.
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
                resolvers.reject(reason, ec)?;
            }
        }
        Ok(())
    }
}
