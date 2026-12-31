use std::collections::HashMap;

use crossbeam_channel::Sender;
use ipc::{IpcSharedRegion, SharedBytes};
use ipc_messages::webgpu::{ContentTimelineSteps, MapResult, ObjectId, RequestId};
use wgpu::MapMode;
use wgpu_types::BufferDescriptor;

use super::{
    BackendEvent, ContentTimeline, GpuErrorData, GpuErrorKind, PendingQueueStep, Resource,
    device_state, dispatch_one_error, queue_device, run_device_operation, send_poll_request,
    start_map_async, trace, trace_event,
};

pub(super) struct BufferResource {
    /// The backend device object id.
    pub(super) device: ObjectId,
    /// The backend buffer.
    pub(super) buffer: wgpu::Buffer,
    /// The `size` field.
    pub(super) size: u64,
    /// The allowed usages.
    pub(super) usage: wgpu::BufferUsages,
    /// Whether the resource was destroyed.
    pub(super) destroyed: bool,
    /// Whether the buffer is currently mapped.
    pub(super) mapped: bool,
    /// The active map mode.
    pub(super) map_mode: Option<MapMode>,
    /// The active map byte offset.
    pub(super) map_offset: u64,
    /// The active map byte length.
    pub(super) map_size: u64,
    /// The pending map request id.
    pub(super) current_map: Option<RequestId>,
}

pub(super) fn handle_create_buffer(
    client: &mut ContentTimeline,
    device_id: ObjectId,
    buffer_id: ObjectId,
    descriptor: BufferDescriptor<String>,
) {
    let errored = run_device_operation(client, device_id, |client| {
        // Step 1: If any of the following requirements are unmet, generate a validation error, invalidate b and return.
        let Some(state) = device_state(client, device_id) else {
            client.objects.insert(buffer_id, Resource::Invalid);
            return;
        };
        let (lost, max_buffer_size) = {
            let state = state.borrow();
            (state.lost, state.webgpu_limits.max_buffer_size)
        };
        let usage_bits = descriptor.usage.bits();
        let map_read = 0x0001;
        let map_write = 0x0002;
        let copy_src = 0x0004;
        let copy_dst = 0x0008;
        let invalid_usage = usage_bits == 0
            || usage_bits & !0x03ff != 0
            || (usage_bits & map_read != 0 && usage_bits & !(copy_dst | map_read) != 0)
            || (usage_bits & map_write != 0 && usage_bits & !(copy_src | map_write) != 0);
        let validation_message = if lost {
            Some(String::from("device is lost"))
        } else if invalid_usage {
            Some(String::from("buffer usage is invalid"))
        } else if descriptor.size > max_buffer_size {
            Some(String::from("buffer size exceeds maxBufferSize"))
        } else {
            None
        };
        if let Some(message) = validation_message {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message,
                },
            );
            client.objects.insert(buffer_id, Resource::Invalid);
            return;
        }
        let device = state.borrow().device.clone();
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(descriptor.label.as_str()),
            size: descriptor.size,
            usage: descriptor.usage,
            mapped_at_creation: descriptor.mapped_at_creation,
        });
        client.objects.insert(
            buffer_id,
            Resource::Buffer(BufferResource {
                device: device_id,
                buffer,
                size: descriptor.size,
                usage: descriptor.usage,
                destroyed: false,
                mapped: descriptor.mapped_at_creation,
                map_mode: descriptor.mapped_at_creation.then_some(MapMode::Write),
                map_offset: 0,
                map_size: descriptor.size,
                current_map: None,
            }),
        );
    });
    trace_event(
        client,
        "Create",
        vec![
            trace::trace_id(client.client, buffer_id),
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            String::from("buffer"),
        ],
    );
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
/// Device timeline steps:
pub(super) fn handle_destroy_buffer(client: &mut ContentTimeline, buffer_id: ObjectId) {
    let Some(Resource::Buffer(_)) = client.objects.get(&buffer_id) else {
        return;
    };
    let mut destroyed = false;
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id)
        && !buffer_resource.destroyed
    {
        // Step 1: Set this.[[internal state]] to "destroyed".
        buffer_resource.destroyed = true;
        if buffer_resource.mapped || buffer_resource.current_map.is_some() {
            buffer_resource.buffer.unmap();
        }
        buffer_resource.mapped = false;
        buffer_resource.current_map = None;
        destroyed = true;
        // Note: wgpu rejects bind groups referencing a destroyed buffer, while
        // WebGPU keeps a destroyed buffer valid to use with its device. The
        // wgpu buffer stays alive until the object is released; submit checks
        // `destroyed` for command buffers that use it.
    }
    if destroyed {
        trace_event(
            client,
            "DestroyObject",
            vec![trace::trace_id(client.client, buffer_id)],
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
/// Device timeline steps:
#[allow(clippy::too_many_arguments)]
pub(super) fn handle_map_async(
    event_tx: &Sender<BackendEvent>,
    client: &mut ContentTimeline,
    device_id: ObjectId,
    buffer_id: ObjectId,
    request: RequestId,
    mode_flags: u32,
    offset: u64,
    size: u64,
) {
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = device_state(client, device_id) else {
            client.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                },
            );
            return;
        };
        if state.borrow().lost {
            client.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        }
        if !matches!(client.objects.get(&buffer_id), Some(Resource::Buffer(_))) {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("buffer is invalid"),
                },
            );
            client.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                },
            );
            return;
        }
        let (buffer_handle, buffer_size, usage, destroyed) = match client.objects.get(&buffer_id) {
            Some(Resource::Buffer(buffer_resource)) => (
                buffer_resource.buffer.clone(),
                buffer_resource.size,
                buffer_resource.usage,
                buffer_resource.destroyed,
            ),
            _ => {
                client.queue_global_task_for_gpudevice(
                    device_id,
                    ContentTimelineSteps::Map {
                        request,
                        result: MapResult::Failed { aborted: false },
                    },
                );
                return;
            }
        };
        // Step 1: If size is undefined:
        // Step 2: If any of the following conditions are unsatisfied: this.[[device]] must be valid.
        // Step 2.1: Set deviceLost to true.
        // Step 2.2: Issue the map failure steps on contentTimeline.
        // Step 2.3: Return.
        // Note: the lost-device branch already returned above with MapResult::Failed
        // { aborted: true }; the map failure content steps run in content.
        // Step 3: If any of the following conditions are unsatisfied: this must be valid, this.[[internal state]] is "available", offset is a multiple of 8, rangeSize is a multiple of 4, offset + rangeSize ≤ this.size, mode contains only bits defined in GPUMapMode, mode contains exactly one of READ or WRITE, If mode contains READ then this.usage must contain MAP_READ, If mode contains WRITE then this.usage must contain MAP_WRITE. Then: Set deviceLost to false. Issue the map failure steps on contentTimeline. Generate a validation error. Return.
        // Note: the rangeSize defaulting (step 1) ran in content before the call;
        // the checks below cover the remaining step 3 conditions. The content
        // timeline map failure steps run when this reply returns Failed.
        let valid_mode = matches!(mode_flags, 0x1 | 0x2);
        let mut validation_message = None;
        if destroyed {
            validation_message = Some(String::from("buffer is destroyed"));
        } else if !valid_mode {
            validation_message = Some(String::from("map mode must be READ or WRITE"));
        } else if !offset.is_multiple_of(8) {
            validation_message = Some(String::from("map offset must be a multiple of 8"));
        } else if !size.is_multiple_of(4) {
            validation_message = Some(String::from("map size must be a multiple of 4"));
        } else if offset.checked_add(size).is_none_or(|end| end > buffer_size) {
            validation_message = Some(String::from("map range is outside the buffer"));
        } else if mode_flags == 0x1 && !usage.contains(wgpu::BufferUsages::MAP_READ) {
            validation_message = Some(String::from("buffer usage does not include MAP_READ"));
        } else if mode_flags == 0x2 && !usage.contains(wgpu::BufferUsages::MAP_WRITE) {
            validation_message = Some(String::from("buffer usage does not include MAP_WRITE"));
        }
        if let Some(message) = validation_message {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message,
                },
            );
            client.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                },
            );
            return;
        }
        // Step 4: Set this.[[internal state]] to "unavailable".
        let map_mode = if mode_flags == 0x1 {
            MapMode::Read
        } else {
            MapMode::Write
        };
        if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
            buffer_resource.current_map = Some(request);
            buffer_resource.map_mode = Some(map_mode);
            buffer_resource.map_offset = offset;
            buffer_resource.map_size = size;
            buffer_resource.mapped = false;
        }
        // Step 5: When either of the following events occur (whichever comes first), or if either has already occurred: The device timeline becomes informed of the completion of an unspecified queue timeline point after the completion of currently-enqueued operations that use this and no later than the completion of all currently-enqueued operations (regardless of whether they use this); this.[[device]] becomes lost. Then issue the subsequent steps on the device timeline of this.[[device]].
        // Note: when queue work is batched, the map runs after submit_queues
        // hands that batch to wgpu; the wgpu map callback then reports the
        // completion through BackendEvent::Map to handle_map_callback.
        let has_pending = !state.borrow().pending_queue_steps.is_empty();
        if has_pending {
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::Map {
                    buffer: buffer_handle,
                    buffer_id,
                    request,
                    mode_flags,
                    offset,
                    size,
                });
        } else {
            start_map_async(
                event_tx,
                client.client,
                device_id,
                buffer_handle,
                buffer_id,
                request,
                mode_flags,
                offset,
                size,
            );
            send_poll_request(&state, event_tx);
        }
    });
    trace_event(
        client,
        "MapAsyncDevice",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            trace::trace_id(client.client, buffer_id),
        ],
    );
}

impl ContentTimeline {
    /// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
    /// Device timeline steps:
    pub(super) fn handle_map_callback(
        &mut self,
        device_id: ObjectId,
        buffer_id: ObjectId,
        request: RequestId,
        success: bool,
    ) {
        let Some(Resource::Buffer(buffer_resource)) = self.objects.get(&buffer_id) else {
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        };
        let device_id = buffer_resource.device;
        let Some(state) = device_state(self, device_id) else {
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        };
        if state.borrow().lost {
            return;
        }
        let current = buffer_resource.current_map;
        let destroyed = buffer_resource.destroyed;
        let map_mode = buffer_resource.map_mode;
        let map_offset = buffer_resource.map_offset;
        let map_size = buffer_resource.map_size;
        let buffer_handle = buffer_resource.buffer.clone();
        // Step 1: Set deviceLost to true if this.[[device]] is lost, and false otherwise.
        // Step 2: If deviceLost:
        // Step 2.2: Let internalStateAtCompletion be this.[[internal state]].
        // Step 2.3: Let dataForMappedRegion be the contents of this starting at offset offset, for rangeSize bytes.
        // Step 2.4: Issue the map success steps on the contentTimeline.
        // Note: the device-lost check already returned; a map cancelled by unmap() or a destroyed buffer reports an aborted failure to content instead of running the success steps.
        if current != Some(request) || destroyed {
            trace_event(
                self,
                "MapComplete",
                vec![
                    trace::request_id(self.client, request),
                    trace::trace_id(self.client, device_id),
                    trace::trace_id(self.client, buffer_id),
                    String::from("aborted"),
                ],
            );
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: true },
                },
            );
            return;
        }
        if !success {
            if let Some(Resource::Buffer(buffer_resource)) = self.objects.get_mut(&buffer_id) {
                buffer_resource.current_map = None;
                buffer_resource.mapped = false;
            }
            if !destroyed {
                trace_event(
                    self,
                    "SetAvailable",
                    vec![trace::trace_id(self.client, buffer_id)],
                );
            }
            trace_event(
                self,
                "MapComplete",
                vec![
                    trace::request_id(self.client, request),
                    trace::trace_id(self.client, device_id),
                    trace::trace_id(self.client, buffer_id),
                    String::from("failed"),
                ],
            );
            self.queue_global_task_for_gpudevice(
                device_id,
                ContentTimelineSteps::Map {
                    request,
                    result: MapResult::Failed { aborted: false },
                },
            );
            return;
        }
        let bytes = if map_mode == Some(MapMode::Read) {
            match buffer_handle
                .slice(map_offset..map_offset + map_size)
                .get_mapped_range()
            {
                Ok(view) => Some(SharedBytes::from_vec(view.to_vec())),
                Err(map_error) => {
                    dispatch_one_error(
                        self,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: format!("failed to read mapped range: {map_error}"),
                        },
                    );
                    if let Some(Resource::Buffer(buffer_resource)) =
                        self.objects.get_mut(&buffer_id)
                    {
                        buffer_resource.current_map = None;
                        buffer_resource.mapped = false;
                    }
                    if !destroyed {
                        trace_event(
                            self,
                            "SetAvailable",
                            vec![trace::trace_id(self.client, buffer_id)],
                        );
                    }
                    trace_event(
                        self,
                        "MapComplete",
                        vec![
                            trace::request_id(self.client, request),
                            trace::trace_id(self.client, device_id),
                            trace::trace_id(self.client, buffer_id),
                            String::from("failed"),
                        ],
                    );
                    self.queue_global_task_for_gpudevice(
                        device_id,
                        ContentTimelineSteps::Map {
                            request,
                            result: MapResult::Failed { aborted: false },
                        },
                    );
                    return;
                }
            }
        } else {
            None
        };
        if let Some(Resource::Buffer(buffer_resource)) = self.objects.get_mut(&buffer_id) {
            buffer_resource.mapped = true;
        }
        trace_event(
            self,
            "MapComplete",
            vec![
                trace::request_id(self.client, request),
                trace::trace_id(self.client, device_id),
                trace::trace_id(self.client, buffer_id),
                String::from("mapped"),
            ],
        );
        self.queue_global_task_for_gpudevice(
            device_id,
            ContentTimelineSteps::Map {
                request,
                result: MapResult::Mapped { bytes },
            },
        );
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
/// Device timeline steps:
pub(super) fn handle_unmap(
    client: &mut ContentTimeline,
    buffer_id: ObjectId,
    data_shmem_key: Option<usize>,
    data_len: usize,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
        return;
    };
    let device_id = buffer_resource.device;
    let Some(state) = device_state(client, device_id) else {
        return;
    };
    trace_event(
        client,
        "UnmapDevice",
        vec![trace::trace_id(client.client, buffer_id)],
    );
    let (buffer_handle, destroyed, mapped, current_map, map_mode, map_offset, map_size) =
        match client.objects.get(&buffer_id) {
            Some(Resource::Buffer(buffer_resource)) => (
                buffer_resource.buffer.clone(),
                buffer_resource.destroyed,
                buffer_resource.mapped,
                buffer_resource.current_map,
                buffer_resource.map_mode,
                buffer_resource.map_offset,
                buffer_resource.map_size,
            ),
            _ => return,
        };
    // Step 1: If any of the following conditions are unsatisfied, return. this is valid to use with this.[[device]].
    // Step 2: Assert this.[[internal state]] is "unavailable".
    // Step 3: If bufferUpdate is not null:
    // Step 3.1: Issue the following steps on the Queue timeline of this.[[device]].queue:
    // Step 3.1.1: Update the contents of this at offset bufferUpdate.offset with the data bufferUpdate.data.
    // Step 4: Set this.[[internal state]] to "available".
    // Note: bufferUpdate arrives as the shared-memory bytes copied into the
    // mapped range below. Step 3.1.1 runs inside buffer_handle.unmap(), whose
    // wgpu implementation flushes the mapped range and unmaps the buffer; this
    // process enqueues no separate Queue-timeline job for the update.
    let had_mapping = mapped || current_map.is_some();
    if !destroyed && had_mapping {
        if mapped
            && let Some(key) = data_shmem_key
            && map_mode == Some(MapMode::Write)
        {
            let bytes = shmem_regions
                .get(&key)
                .map(|region| region.as_slice())
                .unwrap_or(&[]);
            let copy_len = bytes.len().min(data_len).min(map_size as usize);
            match buffer_handle
                .slice(map_offset..map_offset + map_size)
                .get_mapped_range_mut()
            {
                Ok(mut view) => {
                    if copy_len > 0 {
                        view.slice(0..copy_len).copy_from_slice(&bytes[..copy_len]);
                    }
                }
                Err(map_error) => {
                    dispatch_one_error(
                        client,
                        device_id,
                        &state,
                        GpuErrorData {
                            kind: GpuErrorKind::Validation,
                            message: format!("failed to write mapped range: {map_error}"),
                        },
                    );
                }
            }
        }
        let has_pending = !state.borrow().pending_queue_steps.is_empty();
        if has_pending {
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::Unmap {
                    buffer: buffer_handle,
                });
        } else {
            buffer_handle.unmap();
        }
    }
    if let Some(Resource::Buffer(buffer_resource)) = client.objects.get_mut(&buffer_id) {
        buffer_resource.current_map = None;
        buffer_resource.mapped = false;
    }
}

/// <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
/// Device timeline steps:
pub(super) fn handle_write_buffer(
    client: &mut ContentTimeline,
    queue_id: ObjectId,
    buffer_id: ObjectId,
    offset: u64,
    data_shmem_key: usize,
    data_len: usize,
    shmem_regions: &HashMap<usize, IpcSharedRegion>,
) {
    let device_id = match client.objects.get(&queue_id) {
        Some(Resource::Queue { device }) => *device,
        _ => return,
    };
    let errored = run_device_operation(client, device_id, |client| {
        let Some(state) = queue_device(client, queue_id) else {
            return;
        };
        if state.borrow().lost {
            return;
        }
        let Some(Resource::Buffer(buffer_resource)) = client.objects.get(&buffer_id) else {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("writeBuffer target is not a valid buffer"),
                },
            );
            return;
        };
        let buffer_handle = buffer_resource.buffer.clone();
        let buffer_size = buffer_resource.size;
        let buffer_device = buffer_resource.device;
        let destroyed = buffer_resource.destroyed;
        let mapped = buffer_resource.mapped;
        let pending_map = buffer_resource.current_map.is_some();
        let usage = buffer_resource.usage;
        let Some(region) = shmem_regions.get(&data_shmem_key) else {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message: String::from("writeBuffer data is missing"),
                },
            );
            return;
        };
        // Step 1: If any of the following conditions are unsatisfied, generate a validation error and return. buffer is valid to use with this. buffer.[[internal state]] is "available". buffer.usage includes COPY_DST. bufferOffset, converted to bytes, is a multiple of 4 bytes. bufferOffset + contentsSize, converted to bytes, ≤ buffer.size bytes.
        let bytes = region.as_slice();
        let mut validation_message = None;
        if buffer_device != device_id {
            validation_message = Some(String::from("buffer belongs to another device"));
        } else if destroyed {
            validation_message = Some(String::from("buffer is destroyed"));
        } else if mapped {
            validation_message = Some(String::from("buffer is mapped"));
        } else if pending_map {
            validation_message = Some(String::from("buffer has a pending map"));
        } else if !usage.contains(wgpu::BufferUsages::COPY_DST) {
            validation_message = Some(String::from("buffer usage does not include COPY_DST"));
        } else if data_len > bytes.len() {
            validation_message = Some(String::from("writeBuffer data length is invalid"));
        } else if !offset.is_multiple_of(4) || !(data_len as u64).is_multiple_of(4) {
            validation_message = Some(String::from(
                "writeBuffer offset and size must be multiples of 4",
            ));
        } else if offset
            .checked_add(data_len as u64)
            .is_none_or(|end| end > buffer_size)
        {
            validation_message = Some(String::from("writeBuffer range is outside the buffer"));
        }
        if let Some(message) = validation_message {
            dispatch_one_error(
                client,
                device_id,
                &state,
                GpuErrorData {
                    kind: GpuErrorKind::Validation,
                    message,
                },
            );
            return;
        }
        // Step 2: Issue the subsequent steps on the Queue timeline of this.
        // Step 1: Write contents into buffer starting at bufferOffset.
        // Note: wgpu::Queue::write_buffer enqueues the write on the queue
        // timeline once submit_queues runs the batch.
        let has_pending = !state.borrow().pending_queue_steps.is_empty();
        if has_pending {
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::WriteBuffer {
                    buffer: buffer_handle,
                    offset,
                    data: bytes[..data_len].to_vec(),
                });
        } else {
            state
                .borrow()
                .queue
                .write_buffer(&buffer_handle, offset, &bytes[..data_len]);
        }
    });
    trace_event(
        client,
        "WriteBuffer",
        vec![
            trace::trace_id(client.client, device_id),
            String::from(if errored { "errored" } else { "ok" }),
            trace::trace_id(client.client, buffer_id),
        ],
    );
}
