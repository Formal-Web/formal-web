use js_engine::{Completion, ExecutionContext};
use wgpu_types::{Color, Extent3d, Origin3d};

use crate::js::Types;

/// <https://www.w3.org/TR/webgpu/#typedefdef-gpuextent3d>
#[derive(Clone, Copy)]
pub(crate) struct GpuExtent3d {
    /// The width component.
    pub(crate) width: u32,
    /// The height component.
    pub(crate) height: u32,
    /// The depth or array layer component.
    pub(crate) depth_or_array_layers: u32,
    /// The sequence size when the value came from a sequence, or `None` for a dictionary.
    pub(crate) sequence_len: Option<usize>,
}

impl GpuExtent3d {
    pub(crate) fn sequence(values: &[u32]) -> Self {
        Self {
            width: values.first().copied().unwrap_or(0),
            height: values.get(1).copied().unwrap_or(1),
            depth_or_array_layers: values.get(2).copied().unwrap_or(1),
            sequence_len: Some(values.len()),
        }
    }

    pub(crate) fn dictionary(width: u32, height: u32, depth_or_array_layers: u32) -> Self {
        Self {
            width,
            height,
            depth_or_array_layers,
            sequence_len: None,
        }
    }

    pub(crate) fn to_extent3d(self) -> Extent3d {
        Extent3d {
            width: self.width,
            height: self.height,
            depth_or_array_layers: self.depth_or_array_layers,
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#typedefdef-gpuorigin3d>
#[derive(Clone, Copy)]
pub(crate) struct GpuOrigin3d {
    /// The x component.
    pub(crate) x: u32,
    /// The y component.
    pub(crate) y: u32,
    /// The z component.
    pub(crate) z: u32,
    /// The sequence size when the value came from a sequence, or `None` for a dictionary.
    pub(crate) sequence_len: Option<usize>,
}

impl GpuOrigin3d {
    pub(crate) fn sequence(values: &[u32]) -> Self {
        Self {
            x: values.first().copied().unwrap_or(0),
            y: values.get(1).copied().unwrap_or(0),
            z: values.get(2).copied().unwrap_or(0),
            sequence_len: Some(values.len()),
        }
    }

    pub(crate) fn dictionary(x: u32, y: u32, z: u32) -> Self {
        Self {
            x,
            y,
            z,
            sequence_len: None,
        }
    }

    pub(crate) fn zero() -> Self {
        Self::dictionary(0, 0, 0)
    }

    pub(crate) fn to_origin3d(self) -> Origin3d {
        Origin3d {
            x: self.x,
            y: self.y,
            z: self.z,
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#typedefdef-gpucolor>
#[derive(Clone, Copy)]
pub(crate) struct GpuColor {
    /// The red channel value.
    pub(crate) r: f64,
    /// The green channel value.
    pub(crate) g: f64,
    /// The blue channel value.
    pub(crate) b: f64,
    /// The alpha channel value.
    pub(crate) a: f64,
    /// The sequence size when the value came from a sequence, or `None` for a dictionary.
    pub(crate) sequence_len: Option<usize>,
}

impl GpuColor {
    pub(crate) fn sequence(values: &[f64]) -> Self {
        Self {
            r: values.first().copied().unwrap_or(0.0),
            g: values.get(1).copied().unwrap_or(0.0),
            b: values.get(2).copied().unwrap_or(0.0),
            a: values.get(3).copied().unwrap_or(1.0),
            sequence_len: Some(values.len()),
        }
    }

    pub(crate) fn dictionary(r: f64, g: f64, b: f64, a: f64) -> Self {
        Self {
            r,
            g,
            b,
            a,
            sequence_len: None,
        }
    }

    pub(crate) fn to_color(self) -> Color {
        Color {
            r: self.r,
            g: self.g,
            b: self.b,
            a: self.a,
        }
    }
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-validate-gpuextent3d-shape>
/// Content timeline steps:
pub(crate) fn validate_gpuextent3d_shape(
    extent: &GpuExtent3d,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    // Step 1: Throw a TypeError if:
    // - extent is a sequence, and
    // - extent.size < 1 or extent.size > 3.
    if let Some(size) = extent.sequence_len
        && !(1..=3).contains(&size)
    {
        return Err(ec.new_type_error("GPUExtent3D sequence must have 1 to 3 elements"));
    }
    Ok(())
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-validate-gpuorigin3d-shape>
/// Content timeline steps:
pub(crate) fn validate_gpuorigin3d_shape(
    origin: &GpuOrigin3d,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    // Step 1: Throw a TypeError if origin is a sequence and origin.size > 3.
    if let Some(size) = origin.sequence_len
        && size > 3
    {
        return Err(ec.new_type_error("GPUOrigin3D sequence must have at most 3 elements"));
    }
    Ok(())
}

/// <https://www.w3.org/TR/webgpu/#abstract-opdef-validate-gpucolor-shape>
/// Content timeline steps:
pub(crate) fn validate_gpucolor_shape(
    color: &GpuColor,
    ec: &mut dyn ExecutionContext<Types>,
) -> Completion<(), Types> {
    // Step 1: Throw a TypeError if color is a sequence and color.size ≠ 4.
    if let Some(size) = color.sequence_len
        && size != 4
    {
        return Err(ec.new_type_error("GPUColor sequence must have 4 elements"));
    }
    Ok(())
}
