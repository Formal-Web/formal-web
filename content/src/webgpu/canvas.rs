use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::content::{CanvasId, DocumentId, Event as ContentEvent};
use ipc_messages::graphics::GraphicsCommand;
use ipc_messages::webgpu::{
    CanvasAlphaMode, CanvasPresentationData, ClientId, DeviceTimeline, ObjectId, WebGpuCommand,
};
use js_engine::{Completion, ExecutionContext, gc_struct};
use wgpu_types::{
    Extent3d, Features, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
};

use crate::html::{GlobalScopeKind, HTMLElement, OffscreenCanvas, canvas_dimensions_from_element};
use crate::js::Types;
use crate::js::platform_objects::{log_tla_event, with_global_scope};
use crate::webgpu::send_call;
use crate::webgpu::texture::GpuTexture;
use crate::webgpu::{trace_client, trace_id, validate_texture_format_required_features};
use crate::webidl::dom_exception::invalid_state_error_value;

/// The canvas a ``GPUCanvasContext`` is bound to.
#[derive(Clone)]
pub(crate) enum CanvasOwner {
    /// An `HTMLCanvasElement` canvas.
    Html(HTMLElement),
    /// An `OffscreenCanvas` canvas.
    Offscreen(OffscreenCanvas),
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpucanvasconfiguration>
#[derive(Clone)]
pub(crate) struct CanvasConfiguration {
    /// The label for the canvas texture created from this configuration.
    pub label: String,
    /// The WebGPU client that owns the configured device.
    pub client: ClientId,
    /// The device features required for format validation.
    pub features: Features,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-device>
    pub device: ObjectId,
    /// The allocator for object ids created for the canvas texture.
    pub next_object: Rc<Cell<usize>>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-format>
    pub format: TextureFormat,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-alphamode>
    pub alpha_mode: CanvasAlphaMode,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-usage>
    pub usage: TextureUsages,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-viewformats>
    pub view_formats: Vec<TextureFormat>,
}

#[derive(Clone)]
pub(crate) struct CurrentCanvasTexture {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-currenttexture-slot>
    pub texture: GpuTexture,
    /// The presentation sequence number this texture belongs to.
    pub presentation: u64,
}

pub(crate) struct GpuCanvasState {
    /// The canvas this context presents into.
    pub canvas_id: CanvasId,
    /// The document the presented texture belongs to.
    pub document_id: DocumentId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-configuration-slot>
    pub configuration: Option<CanvasConfiguration>,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-currenttexture-slot>
    pub current_texture: Option<CurrentCanvasTexture>,
    /// The next presentation sequence number to assign.
    pub next_presentation: u64,
    /// The current texture generation; incremented when it is expired.
    pub next_generation: u64,
}

/// <https://www.w3.org/TR/webgpu/#gpucanvascontext>
#[gc_struct]
pub(crate) struct GpuCanvasContext {
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-canvas>
    #[ignore_trace]
    owner: CanvasOwner,
    /// The canvas configuration and current texture state.
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<GpuCanvasState>>,
}

impl GpuCanvasContext {
    pub(crate) fn new_html(
        canvas_id: CanvasId,
        html_element: HTMLElement,
        document_id: DocumentId,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Self {
        let state = Rc::new(RefCell::new(GpuCanvasState {
            canvas_id,
            document_id,
            configuration: None,
            current_texture: None,
            next_presentation: 1,
            next_generation: 1,
        }));
        register_canvas_state(&state, ec);
        Self {
            owner: CanvasOwner::Html(html_element),
            state,
        }
    }

    pub(crate) fn new_offscreen(
        canvas_id: CanvasId,
        offscreen: OffscreenCanvas,
        document_id: DocumentId,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Self {
        let state = Rc::new(RefCell::new(GpuCanvasState {
            canvas_id,
            document_id,
            configuration: None,
            current_texture: None,
            next_presentation: 1,
            next_generation: 1,
        }));
        register_canvas_state(&state, ec);
        Self {
            owner: CanvasOwner::Offscreen(offscreen),
            state,
        }
    }

    pub(crate) fn owner(&self) -> CanvasOwner {
        self.owner.clone()
    }

    fn dimensions(&self) -> (u32, u32) {
        match &self.owner {
            CanvasOwner::Html(element) => canvas_dimensions_from_element(element),
            CanvasOwner::Offscreen(canvas) => (canvas.width(), canvas.height()),
        }
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-configure>
    /// Content timeline steps:
    pub(crate) fn configure(
        &self,
        configuration: CanvasConfiguration,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Let device be configuration.device.
        // Step 2: ? Validate texture format required features of configuration.format with device.[[device]].
        validate_texture_format_required_features(
            configuration.format,
            configuration.features,
            ec,
        )?;
        // Step 3: ? Validate texture format required features of each element of configuration.viewFormats with device.[[device]].
        for format in &configuration.view_formats {
            validate_texture_format_required_features(*format, configuration.features, ec)?;
        }
        // Step 4: If Supported context formats does not contain configuration.format, throw a TypeError.
        if !is_supported_canvas_format(configuration.format) {
            return Err(ec.new_type_error("configuration.format is not a supported canvas format"));
        }
        // Step 5: If configuration.usage includes the TRANSIENT_ATTACHMENT bit, throw a TypeError.
        if configuration
            .usage
            .contains(TextureUsages::TRANSIENT_ATTACHMENT)
        {
            return Err(ec.new_type_error("configuration.usage includes TRANSIENT_ATTACHMENT"));
        }
        // Step 6: Let descriptor be the GPUTextureDescriptor for the canvas and configuration(this.canvas, configuration).
        // Note: the descriptor is built on each get_current_texture() call
        // instead of being stored.
        // Step 7: Set this.[[configuration]] to configuration.
        // Step 8: Set this.[[textureDescriptor]] to descriptor.
        // Step 9: Replace the drawing buffer of this.
        // Step 10: Issue the subsequent steps on the Device timeline of device.
        // Note: the device-timeline descriptor validation runs in graphics
        // handle_configure_canvas; the remaining texture descriptor validation
        // runs when get_current_texture creates the canvas texture.
        let (width, height) = self.dimensions();
        let (width, height) = (width.max(1), height.max(1));
        let device = configuration.device;
        let client = configuration.client;
        let format = configuration.format;
        let view_formats = configuration.view_formats.clone();
        let mut state = self.state.borrow_mut();
        state.current_texture = None;
        state.next_generation += 1;
        state.configuration = Some(configuration);
        drop(state);
        send_call(
            ec,
            client,
            DeviceTimeline::ConfigureCanvasSteps {
                device,
                format,
                view_formats,
                width,
                height,
            },
        )?;
        Ok(())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-unconfigure>
    /// Content timeline steps:
    pub(crate) fn unconfigure(&self) {
        // Step 1: Set this.[[configuration]] to null.
        // Step 2: Set this.[[textureDescriptor]] to null.
        // Step 3: Replace the drawing buffer of this.
        // Note: textureDescriptor is not stored; clearing the current texture
        // replaces the drawing buffer.
        let mut state = self.state.borrow_mut();
        if state.configuration.is_none() {
            return;
        }
        state.current_texture = None;
        state.next_generation += 1;
        state.configuration = None;
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-getconfiguration>
    /// Content timeline steps:
    pub(crate) fn configuration(&self) -> Option<CanvasConfiguration> {
        // Step 1: Let configuration be a copy of this.[[configuration]].
        // Step 2: Return configuration.
        self.state.borrow().configuration.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-getcurrenttexture>
    /// Content timeline steps:
    pub(crate) fn get_current_texture(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<GpuTexture, Types> {
        let (configuration, existing, dimensions) = {
            let state = self.state.borrow();
            let Some(configuration) = state.configuration.clone() else {
                return Err(invalid_state_error_value(ec));
            };
            let existing = state
                .current_texture
                .as_ref()
                .map(|current| current.texture.clone())
                .filter(|texture| !texture.is_destroyed());
            (configuration, existing, self.dimensions())
        };
        // Step 1: If this.[[configuration]] is null, throw an InvalidStateError and return.
        // Step 2: Assert this.[[textureDescriptor]] is not null.
        // Step 3: Let device be this.[[configuration]].device.
        // Note: the texture descriptor is built on demand below; the device id
        // lives in the configuration.
        if let Some(existing) = existing {
            return Ok(existing);
        }
        // Step 4: If this.[[currentTexture]] is null:
        // Step 4.1: Replace the drawing buffer of this.
        // Step 4.2: Set this.[[currentTexture]] to the result of calling device.createTexture() with this.[[textureDescriptor]], except with the GPUTexture’s underlying storage pointing to this.[[drawingBuffer]].
        let texture_id = ObjectId(configuration.next_object.get());
        configuration.next_object.set(texture_id.0 + 1);
        let (width, height) = (dimensions.0.max(1), dimensions.1.max(1));
        let descriptor = TextureDescriptor {
            label: String::from("canvas texture"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: configuration.format,
            usage: configuration.usage,
            view_formats: configuration.view_formats.clone(),
        };
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(texture_id))
        })?;
        log_tla_event(
            ec,
            "WebGPU",
            "CreateObject",
            vec![
                trace_id(configuration.client, texture_id.0),
                trace_id(configuration.client, configuration.device.0),
                String::from("texture"),
                trace_client(configuration.client),
            ],
        );
        let texture_descriptor = TextureDescriptor {
            usage: descriptor.usage
                | TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING
                | TextureUsages::COPY_SRC
                | TextureUsages::COPY_DST,
            ..descriptor.clone()
        };
        send_call(
            ec,
            configuration.client,
            DeviceTimeline::CreateCanvasTextureInitialisationSteps {
                device: configuration.device,
                texture: texture_id,
                canvas_id: self.state.borrow().canvas_id,
                descriptor: texture_descriptor,
                alpha_mode: configuration.alpha_mode,
            },
        )?;
        let texture = GpuTexture::new(
            configuration.client,
            configuration.device,
            Rc::clone(&configuration.next_object),
            handle,
            &descriptor,
            configuration.features,
        );
        {
            let mut state = self.state.borrow_mut();
            let presentation = state.next_presentation;
            state.next_presentation += 1;
            state.current_texture = Some(CurrentCanvasTexture {
                texture: texture.clone(),
                presentation,
            });
        }
        // Step 5: Optionally, queue an automatic expiry task with device device and the following steps: Expire the current texture of this.
        // Note: canvas updates expire the texture through
        // expire_current_texture.
        // Step 6: Return this.[[currentTexture]].
        request_rendering_update(ec)?;
        Ok(texture)
    }

    pub(crate) fn expire_current_texture(&self) {
        let mut state = self.state.borrow_mut();
        state.current_texture = None;
        state.next_generation += 1;
    }
}

fn register_canvas_state(
    state: &Rc<RefCell<GpuCanvasState>>,
    ec: &mut dyn ExecutionContext<Types>,
) {
    if let Err(error) = with_global_scope(ec, |global_scope, _ec| {
        global_scope.register_webgpu_canvas(state);
        Ok(())
    }) {
        log::error!(
            "failed to register WebGPU canvas state: {}",
            error.display()
        );
    }
}

fn request_rendering_update(ec: &mut dyn ExecutionContext<Types>) -> Completion<(), Types> {
    with_global_scope(ec, |global_scope, _ec| {
        // A canvas texture presentation changes only the canvas embed site's
        // presented surface, not the document's recorded scene, so ask for a
        // rendering update without marking the document paint-dirty.
        if matches!(global_scope.kind, GlobalScopeKind::Window)
            && let Some(event_sender) = global_scope.event_sender()
            && let Some(navigable_id) = global_scope.source_navigable_id()
            && let Err(error) = event_sender.send(ContentEvent::NoteUiStateUpdate(navigable_id))
        {
            log::error!("failed to request a WebGPU rendering update: {error}");
        }
        Ok(())
    })
}

pub(crate) fn take_presentations(
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Vec<(DocumentId, CanvasId, u64)>, Types> {
    with_global_scope(ec, |global_scope, _ec| {
        let states = global_scope.webgpu_canvas_states();
        let mut taken = Vec::new();
        for state in states {
            let mut state = state.borrow_mut();
            if let Some(current) = state.current_texture.take() {
                state.next_generation += 1;
                taken.push((
                    state.document_id,
                    state.canvas_id,
                    current.presentation,
                    current.texture.handle.id(),
                ));
            }
        }
        let presentations: Vec<CanvasPresentationData> = taken
            .iter()
            .map(
                |(_, canvas_id, presentation, texture)| CanvasPresentationData {
                    canvas_id: *canvas_id,
                    texture: *texture,
                    presentation: *presentation,
                },
            )
            .collect();
        if !presentations.is_empty() {
            let client = global_scope
                .webgpu_client_id()
                .expect("WebGPU canvas presentation requires a client id");
            let graphics_sender = global_scope
                .graphics_sender()
                .expect("WebGPU canvas presentation requires a graphics sender");
            let command = GraphicsCommand::WebGpu(WebGpuCommand::DeviceTimeline {
                client,
                steps: DeviceTimeline::Present { presentations },
            });
            if let Err(error) = graphics_sender.send(command) {
                log::error!("failed to send WebGPU Present command: {error}");
            }
            global_scope.set_webgpu_needs_flush(false);
        }
        Ok(taken
            .into_iter()
            .map(|(document_id, canvas_id, presentation, _)| (document_id, canvas_id, presentation))
            .collect())
    })
}

pub(crate) fn has_current_canvas_texture(
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<bool, Types> {
    with_global_scope(ec, |global_scope, _ec| {
        Ok(global_scope
            .webgpu_canvas_states()
            .into_iter()
            .any(|state| state.borrow().current_texture.is_some()))
    })
}

/// Whether a configuration descriptor is for a supported canvas format.
pub(crate) fn is_supported_canvas_format(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb
    )
}

/// Worker canvas presentation at the end of a task.
pub(crate) fn present_worker_canvases(
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    take_presentations(ec)?;
    Ok(())
}
