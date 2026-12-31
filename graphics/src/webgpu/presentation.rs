use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crossbeam_channel::Sender;
use ipc_messages::content::CanvasId;
use ipc_messages::webgpu::{CanvasAlphaMode, CanvasPresentationData, ObjectId};
use log::error;
#[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
use wgpu::MapMode;

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
use crate::iosurface::create_iosurface_texture_for_device;

#[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
use super::send_poll_request;
use super::{
    BackendEvent, ContentTimeline, DeviceState, PendingQueueStep, Resource,
    WebGpuPresentationEvent, device_state, submit_queues,
};
#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
use super::{DevicePollDone, PresentationSurface, send_poll_request_with_done};

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
pub(super) struct CanvasSurfaces {
    /// The backend device object id.
    device: ObjectId,
    /// The width in pixels.
    width: u32,
    /// The height in pixels.
    height: u32,
    /// The next surface index to assign.
    next_index: usize,
    /// The per-pipeline presentation surfaces.
    surfaces: Vec<PipelineCanvasSurface>,
}

#[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
struct PipelineCanvasSurface {
    /// The backend texture.
    texture: wgpu::Texture,
    /// The backend texture id.
    texture_id: u64,
    /// The compositor surface id.
    surface_id: u32,
    /// The Mach port carrying the shared surface.
    port: ipc_channel::platform::OsMachPort,
}

pub(super) struct BlitPipelines {
    /// The bind group layout used by the blit pipelines.
    bind_group_layout: wgpu::BindGroupLayout,
    /// The blit pipeline for opaque alpha.
    opaque: wgpu::RenderPipeline,
    /// The blit pipeline for premultiplied alpha.
    premultiplied: wgpu::RenderPipeline,
    /// The blit pipeline for unpremultiplied alpha.
    unpremultiplied: wgpu::RenderPipeline,
}

fn ensure_blit_pipelines(state: &Rc<RefCell<DeviceState>>) -> bool {
    if state.borrow().blit.is_some() {
        return true;
    }
    let device = state.borrow().device.clone();
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("webgpu-canvas-blit"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    return vec4<f32>(positions[index], 0.0, 1.0);
}

@group(0) @binding(0) var source: texture_2d<f32>;

@fragment
fn fs_opaque(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(source, vec2<i32>(position.xy), 0);
    return vec4<f32>(color.rgb, 1.0);
}

@fragment
fn fs_premultiplied(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(source, vec2<i32>(position.xy), 0);
}

@fragment
fn fs_unpremultiplied(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let color = textureLoad(source, vec2<i32>(position.xy), 0);
    return vec4<f32>(color.rgb * color.a, color.a);
}
"#
            .into(),
        ),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("webgpu-canvas-blit-bindings"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        }],
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("webgpu-canvas-blit-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let make_pipeline = |entry_point: &'static str, label: &'static str| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    let pipelines = BlitPipelines {
        bind_group_layout,
        opaque: make_pipeline("fs_opaque", "webgpu-canvas-blit-opaque"),
        premultiplied: make_pipeline("fs_premultiplied", "webgpu-canvas-blit-premultiplied"),
        unpremultiplied: make_pipeline("fs_unpremultiplied", "webgpu-canvas-blit-unpremultiplied"),
    };
    state.borrow_mut().blit = Some(pipelines);
    true
}

fn record_canvas_blit(
    state: &Rc<RefCell<DeviceState>>,
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Texture,
    target: &wgpu::TextureView,
    width: u32,
    height: u32,
    alpha_mode: CanvasAlphaMode,
) {
    if !ensure_blit_pipelines(state) {
        return;
    }
    let (device, bind_group_layout, pipeline) = {
        let guard = state.borrow();
        let Some(blit) = guard.blit.as_ref() else {
            return;
        };
        (
            guard.device.clone(),
            blit.bind_group_layout.clone(),
            match alpha_mode {
                CanvasAlphaMode::Opaque => blit.opaque.clone(),
                CanvasAlphaMode::Premultiplied => blit.premultiplied.clone(),
                CanvasAlphaMode::Unpremultiplied => blit.unpremultiplied.clone(),
            },
        )
    };
    let source_view = source.create_view(&wgpu::TextureViewDescriptor::default());
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("webgpu-canvas-blit-bind-group"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureView(&source_view),
        }],
    });
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("webgpu-canvas-blit-pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
    pass.draw(0..3, 0..1);
}

struct CanvasPresentItem {
    /// The canvas the message refers to.
    canvas_id: CanvasId,
    /// The presentation sequence number.
    presentation: u64,
    /// The backend texture.
    texture: wgpu::Texture,
    /// The width in pixels.
    width: u32,
    /// The height in pixels.
    height: u32,
    /// The `alpha_mode` field.
    alpha_mode: CanvasAlphaMode,
}

fn send_presentation_failure(
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    canvas_id: CanvasId,
    presentation: u64,
) {
    if let Err(send_error) = presentation_tx.send(WebGpuPresentationEvent {
        canvas_id,
        presentation,
        surface: None,
    }) {
        error!("[webgpu] failed to deliver presentation failure: {send_error}");
    }
}

/// Blits each presented canvas texture into a presentation surface and submits
/// the blit; not a WebGPU spec algorithm.
pub(super) fn handle_present(
    event_tx: &Sender<BackendEvent>,
    presentation_tx: &Sender<WebGpuPresentationEvent>,
    client: &mut ContentTimeline,
    presentations: Vec<CanvasPresentationData>,
) {
    let mut groups: HashMap<ObjectId, Vec<CanvasPresentItem>> = HashMap::new();
    for presentation in presentations {
        let item = match client.objects.get(&presentation.texture) {
            Some(Resource::Texture(texture))
                if !texture.destroyed
                    && texture
                        .canvas
                        .as_ref()
                        .is_some_and(|(canvas_id, _)| *canvas_id == presentation.canvas_id) =>
            {
                let alpha_mode = texture
                    .canvas
                    .as_ref()
                    .map(|(_, mode)| *mode)
                    .unwrap_or(CanvasAlphaMode::Opaque);
                let width = texture.descriptor.size.width.max(1);
                let height = texture.descriptor.size.height.max(1);
                let supported_format = matches!(
                    texture.descriptor.format,
                    wgpu::TextureFormat::Rgba8Unorm
                        | wgpu::TextureFormat::Bgra8Unorm
                        | wgpu::TextureFormat::Rgba16Float
                );
                if !supported_format {
                    None
                } else {
                    Some((
                        texture.device,
                        CanvasPresentItem {
                            canvas_id: presentation.canvas_id,
                            presentation: presentation.presentation,
                            texture: texture.texture.clone(),
                            width,
                            height,
                            alpha_mode,
                        },
                    ))
                }
            }
            _ => None,
        };
        match item {
            Some((device_id, item)) => groups.entry(device_id).or_default().push(item),
            None => send_presentation_failure(
                presentation_tx,
                presentation.canvas_id,
                presentation.presentation,
            ),
        }
    }
    for (device_id, items) in groups {
        let Some(state) = device_state(client, device_id) else {
            for item in items {
                send_presentation_failure(presentation_tx, item.canvas_id, item.presentation);
            }
            continue;
        };
        if state.borrow().lost {
            for item in items {
                send_presentation_failure(presentation_tx, item.canvas_id, item.presentation);
            }
            continue;
        }
        let device = state.borrow().device.clone();
        let mut encoder = device.create_command_encoder(&Default::default());
        #[cfg(all(target_os = "macos", not(feature = "cpu_readback")))]
        {
            let raw_device = {
                // SAFETY: this device was created on the Metal backend (the
                // default macOS backend), so downcasting to the Metal hal device
                // is valid; the returned raw device is cloned for importing the
                // IOSurface textures on the same device.
                let hal_device = unsafe { device.as_hal::<wgpu::hal::metal::Api>() };
                hal_device.map(|hal_device| hal_device.raw_device().clone())
            };
            let Some(raw_device) = raw_device else {
                for item in items {
                    send_presentation_failure(presentation_tx, item.canvas_id, item.presentation);
                }
                continue;
            };
            let mut done = Vec::new();
            let mut failed = Vec::new();
            for item in &items {
                let needs_new = match client.canvas_surfaces.get(&item.canvas_id) {
                    Some(surfaces) => {
                        surfaces.device != device_id
                            || surfaces.width != item.width
                            || surfaces.height != item.height
                            || surfaces.surfaces.is_empty()
                    }
                    None => true,
                };
                if needs_new {
                    let mut surfaces = Vec::new();
                    for _ in 0..3 {
                        let texture_id = client.next_presentation_texture_id;
                        client.next_presentation_texture_id += 1;
                        let Some(created) = create_iosurface_texture_for_device(
                            &device,
                            raw_device.clone(),
                            item.width,
                            item.height,
                            texture_id,
                            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                        ) else {
                            break;
                        };
                        let surface_id = created.surface_id();
                        let port = created.port_for_frame();
                        surfaces.push(PipelineCanvasSurface {
                            texture: created.texture,
                            texture_id: created.texture_id,
                            surface_id,
                            port,
                        });
                    }
                    if surfaces.len() != 3 {
                        failed.push((item.canvas_id, item.presentation));
                        continue;
                    }
                    client.canvas_surfaces.insert(
                        item.canvas_id,
                        CanvasSurfaces {
                            device: device_id,
                            width: item.width,
                            height: item.height,
                            next_index: 0,
                            surfaces,
                        },
                    );
                }
                let canvas_surfaces = client
                    .canvas_surfaces
                    .get_mut(&item.canvas_id)
                    .expect("canvas surfaces inserted above");
                let index = canvas_surfaces.next_index % canvas_surfaces.surfaces.len();
                canvas_surfaces.next_index = index + 1;
                let surface = &canvas_surfaces.surfaces[index];
                let target_view = surface
                    .texture
                    .create_view(&wgpu::TextureViewDescriptor::default());
                record_canvas_blit(
                    &state,
                    &mut encoder,
                    &item.texture,
                    &target_view,
                    item.width,
                    item.height,
                    item.alpha_mode,
                );
                done.push((
                    item.canvas_id,
                    item.presentation,
                    Some(PresentationSurface::SharedTexture {
                        texture_id: surface.texture_id,
                        surface_id: surface.surface_id,
                        port: surface.port.clone(),
                        width: item.width,
                        height: item.height,
                    }),
                ));
            }
            for (canvas_id, presentation) in failed {
                send_presentation_failure(presentation_tx, canvas_id, presentation);
            }
            let command_buffer = encoder.finish();
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::Submit(command_buffer));
            submit_queues(client, &state, event_tx);
            if !done.is_empty() {
                send_poll_request_with_done(
                    &state,
                    event_tx,
                    Some(DevicePollDone {
                        presentations: done,
                    }),
                );
            }
        }
        #[cfg(any(not(target_os = "macos"), feature = "cpu_readback"))]
        {
            let mut mapped_any = false;
            for item in &items {
                let target = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("webgpu-canvas-readback-target"),
                    size: wgpu::Extent3d {
                        width: item.width,
                        height: item.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
                record_canvas_blit(
                    &state,
                    &mut encoder,
                    &item.texture,
                    &target_view,
                    item.width,
                    item.height,
                    item.alpha_mode,
                );
                let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
                let bytes_per_row = (item.width * 4).div_ceil(alignment) * alignment;
                let buffer_size = bytes_per_row as u64 * u64::from(item.height);
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("webgpu-canvas-readback"),
                    size: buffer_size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &target,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(bytes_per_row),
                            rows_per_image: Some(item.height),
                        },
                    },
                    wgpu::Extent3d {
                        width: item.width,
                        height: item.height,
                        depth_or_array_layers: 1,
                    },
                );
                let callback_tx = event_tx.clone();
                let canvas_id = item.canvas_id;
                let presentation = item.presentation;
                let width = item.width;
                let height = item.height;
                let row_bytes = (width * 4) as usize;
                let aligned = bytes_per_row as usize;
                let callback_buffer = buffer.clone();
                encoder.map_buffer_on_submit(
                    &buffer,
                    MapMode::Read,
                    0..buffer_size,
                    move |result| {
                        if result.is_err() {
                            if let Err(send_error) =
                                callback_tx.send(BackendEvent::PresentationFailed {
                                    canvas_id,
                                    presentation,
                                })
                            {
                                error!(
                                    "[webgpu] failed to report presentation failure: {send_error}"
                                );
                            }
                            return;
                        }
                        let mut pixels = vec![0u8; row_bytes * height as usize];
                        if let Ok(data) = callback_buffer.slice(..).get_mapped_range() {
                            for row in 0..height as usize {
                                let source_start = row * aligned;
                                let destination_start = row * row_bytes;
                                if source_start + row_bytes <= data.len() {
                                    pixels[destination_start..destination_start + row_bytes]
                                        .copy_from_slice(
                                            &data[source_start..source_start + row_bytes],
                                        );
                                }
                            }
                        }
                        callback_buffer.unmap();
                        if let Err(send_error) =
                            callback_tx.send(BackendEvent::PresentationPixels {
                                canvas_id,
                                presentation,
                                width,
                                height,
                                bytes: std::sync::Arc::from(pixels),
                            })
                        {
                            error!("[webgpu] failed to report presentation pixels: {send_error}");
                        }
                    },
                );
                mapped_any = true;
            }
            let command_buffer = encoder.finish();
            state
                .borrow_mut()
                .pending_queue_steps
                .push(PendingQueueStep::Submit(command_buffer));
            submit_queues(client, &state, event_tx);
            if mapped_any {
                send_poll_request(&state, event_tx);
            }
        }
    }
}
