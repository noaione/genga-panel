//! Reading and returning `gambaran.Image` without requiring gambaran at runtime.

use gambaran_dasar::python::ImageLayout;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

/// Whether `object` is a `gambaran.Image`, without importing gambaran.
pub(crate) fn is_image(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let modules = object.py().import("sys")?.getattr("modules")?;
    let module = modules.call_method1("get", ("gambaran",))?;
    Ok(!module.is_none() && object.is_instance(&module.getattr("Image")?)?)
}

/// The layout of a gambaran image, or `None` for any other object.
///
/// Palette, YUV, Lab, XYZ and CMYK samples would be misread as gray or RGB.
pub(crate) fn layout(object: &Bound<'_, PyAny>) -> PyResult<Option<ImageLayout>> {
    if !is_image(object)? {
        return Ok(None);
    }
    let layout: ImageLayout = object.extract()?;
    if layout.mode.starts_with("CMYK") {
        return Err(PyValueError::new_err(
            "a CMYK image is not RGB; call convert() first",
        ));
    }
    Ok(Some(layout))
}

/// Check a caller's `bit_depth` against the depth the image states.
pub(crate) fn bit_depth(own: Option<u8>, given: Option<u8>) -> PyResult<Option<u8>> {
    if given.is_some() && given != own {
        return Err(PyValueError::new_err(
            "bit_depth does not match the gambaran image",
        ));
    }
    Ok(own)
}

/// A new gambaran image of `pixels`, in the mode, depth and profile of `layout`.
pub(crate) fn image<'py>(
    layout: &ImageLayout,
    pixels: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = pixels.py();
    let options = PyDict::new(py);
    options.set_item("bit_depth", layout.bit_depth)?;
    if let Some(profile) = &layout.icc_profile {
        options.set_item("profile", PyBytes::new(py, profile))?;
    }
    py.import("gambaran")?
        .call_method("from_array", (pixels, &layout.mode), Some(&options))
}
