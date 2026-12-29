use std::cell::{Cell, RefCell};
use std::rc::Rc;

use ipc_messages::content::{CanvasId, DocumentId, Event as ContentEvent};
use ipc_messages::graphics::GraphicsCommand;
use ipc_messages::webgpu::{
    Call, CanvasAlphaMode, CanvasPresentationData, ClientId, ObjectId, WebGpuCommand,
};
use js_engine::gc::{GcCell, gc_cell_new};
use js_engine::{Completion, ExecutionContext, JsTypes, gc_struct};
use wgpu_types::{Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages};

use crate::html::{GlobalScopeKind, HTMLElement, OffscreenCanvas, canvas_dimensions_from_element};
use crate::js::Types;
use crate::js::platform_objects::{resolve_element_object, with_global_scope};
use crate::webgpu::send_call;
use crate::webgpu::texture::GpuTexture;
use crate::webidl::bindings::create_interface_instance;
use crate::webidl::dom_exception::invalid_state_error_value;

type JsObject = <Types as JsTypes>::JsObject;

/// The canvas a ``GPUCanvasContext`` is bound to.
#[derive(Clone)]
pub(crate) enum CanvasOwner {
    Html(HTMLElement),
    Offscreen(OffscreenCanvas),
}

/// <https://www.w3.org/TR/webgpu/#dictdef-gpucanvasconfiguration>
#[derive(Clone)]
pub(crate) struct CanvasConfiguration {
    pub label: String,
    pub client: ClientId,
    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvasconfiguration-device>
    pub device: ObjectId,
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
    pub texture: ObjectId,
    pub presentation: u64,
}

pub(crate) struct GpuCanvasState {
    pub canvas_id: CanvasId,
    pub document_id: DocumentId,
    pub configuration: Option<CanvasConfiguration>,
    pub current_texture: Option<CurrentCanvasTexture>,
    pub next_presentation: u64,
    pub next_generation: u64,
}

/// <https://www.w3.org/TR/webgpu/#gpucanvascontext>
#[gc_struct]
pub(crate) struct GpuCanvasContext {
    /// The JS object implementing this interface, set by the Web IDL layer.
    pub(crate) reflector: Option<JsObject>,
    #[ignore_trace]
    owner: CanvasOwner,
    #[ignore_trace]
    pub(crate) state: Rc<RefCell<GpuCanvasState>>,
    current_texture_object: GcCell<Option<JsObject>>,
    #[ignore_trace]
    current_texture_id: Rc<RefCell<Option<ObjectId>>>,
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
            reflector: None,
            owner: CanvasOwner::Html(html_element),
            state,
            current_texture_object: gc_cell_new(None, ec),
            current_texture_id: Rc::new(RefCell::new(None)),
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
            reflector: None,
            owner: CanvasOwner::Offscreen(offscreen),
            state,
            current_texture_object: gc_cell_new(None, ec),
            current_texture_id: Rc::new(RefCell::new(None)),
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
    pub(crate) fn configure(
        &self,
        configuration: CanvasConfiguration,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<(), Types> {
        // Step 1: Let device be configuration.device.
        // Step 2: If configuration.format is not a supported context format,
        // throw a TypeError.
        // Note: format validation happens in the binding before the descriptor
        // is built.
        // Step 3: [SameObject] is not required for configure.
        // Note: the configuration is stored on the context; the drawing buffer
        // is created when getCurrentTexture first runs.
        // Step 7: If this.[[configuration]] is not null, expire the current texture.
        let mut state = self.state.borrow_mut();
        state.current_texture = None;
        state.next_generation += 1;
        state.configuration = Some(configuration);
        drop(state);
        let _ = ec;
        Ok(())
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-unconfigure>
    pub(crate) fn unconfigure(&self) {
        // The unconfigure() method steps are:
        // 1. If this.[[configuration]] is null, return.
        // 2. Expire the current texture.
        // 3. Set this.[[configuration]] to null.
        let mut state = self.state.borrow_mut();
        if state.configuration.is_none() {
            return;
        }
        state.current_texture = None;
        state.next_generation += 1;
        state.configuration = None;
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-getconfiguration>
    pub(crate) fn configuration(&self) -> Option<CanvasConfiguration> {
        // The getConfiguration() method steps are to return a copy of this.[[configuration]].
        self.state.borrow().configuration.clone()
    }

    /// <https://www.w3.org/TR/webgpu/#dom-gpucanvascontext-getcurrenttexture>
    pub(crate) fn get_current_texture(
        &self,
        ec: &mut dyn ExecutionContext<Types>,
    ) -> Completion<JsObject, Types> {
        let (configuration, existing, dimensions) = {
            let state = self.state.borrow();
            let Some(configuration) = state.configuration.clone() else {
                return Err(invalid_state_error_value(ec));
            };
            (
                configuration,
                state.current_texture.clone(),
                self.dimensions(),
            )
        };
        // Step 1: If this.[[configuration]] is null, throw an InvalidStateError.
        // Step 2: Let texture be this.[[currentTexture]].
        if let Some(existing) = existing
            && *self.current_texture_id.borrow() == Some(existing.texture)
            && let Some(object) = self.current_texture_object.get(ec)
        {
            return Ok(object);
        }
        // Step 3: If texture is null or texture.[[texture]] is destroyed or
        // expired, create a new texture.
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
        let (presentation, generation) = {
            let mut state = self.state.borrow_mut();
            let presentation = state.next_presentation;
            state.next_presentation += 1;
            let generation = state.next_generation;
            state.current_texture = Some(CurrentCanvasTexture {
                texture: texture_id,
                presentation,
            });
            (presentation, generation)
        };
        let _ = generation;
        let handle = with_global_scope(ec, |global_scope, _ec| {
            Ok(global_scope.webgpu_object_handle(texture_id))
        })?;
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
            Call::CreateCanvasTexture {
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
        );
        let object = create_interface_instance::<Types, GpuTexture>(texture, ec)?;
        self.current_texture_object.set(Some(object.clone()), ec);
        *self.current_texture_id.borrow_mut() = Some(texture_id);
        let _ = presentation;
        // Step 4: Return texture.
        request_rendering_update(ec)?;
        Ok(object)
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
        global_scope.mark_document_dirty();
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
                    current.texture,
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
        if !presentations.is_empty()
            && let Some(client) = global_scope.webgpu_client_id()
            && let Some(graphics_sender) = global_scope.graphics_sender()
        {
            let command = GraphicsCommand::WebGpu(WebGpuCommand::Call {
                client,
                call: Call::Present { presentations },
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

pub(crate) fn has_current_canvas_texture(ec: &mut dyn ExecutionContext<Types>) -> bool {
    with_global_scope(ec, |global_scope, _ec| {
        Ok(global_scope
            .webgpu_canvas_states()
            .into_iter()
            .any(|state| state.borrow().current_texture.is_some()))
    })
    .unwrap_or(false)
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
    let _ = take_presentations(ec)?;
    Ok(())
}

/// A helper used by the bindings to expose the context's canvas object.
pub(crate) fn canvas_object(
    owner: &CanvasOwner,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<Option<JsObject>, Types> {
    match owner {
        CanvasOwner::Html(element) => {
            let object = resolve_element_object(element.element.node.node_id, ec)?;
            Ok(Some(object))
        }
        CanvasOwner::Offscreen(canvas) => Ok(canvas.reflector.clone()),
    }
}
