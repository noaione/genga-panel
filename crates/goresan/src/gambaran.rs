//! Reading and returning `gambaran.Image` without requiring gambaran at runtime.

use gambaran_dasar::python::ImageLayout;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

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

/// What to read for a gambaran image, as its samples and their depth.
pub(crate) fn input<'py>(
    object: &Bound<'py, PyAny>,
    given: Option<u8>,
) -> PyResult<Option<(Bound<'py, PyAny>, Option<u8>)>> {
    if !is_image(object)? {
        return Ok(None);
    }
    // YUVA is left to `layout` to refuse: the filters have no use for alpha.
    if object.getattr("mode")?.extract::<String>()? == "YUV" {
        let depth = object.getattr("bit_depth")?.extract()?;
        let depth = bit_depth(Some(depth), given)?;
        return Ok(Some((object.getattr("planes")?, depth)));
    }
    let Some(layout) = layout(object)? else {
        return Ok(None);
    };
    let depth = bit_depth((!layout.float).then_some(layout.bit_depth), given)?;
    Ok(Some((object.clone(), depth)))
}

/// Filtered planes as buffers, or in a copy of the image they came from.
pub(crate) fn output<'py>(
    py: Python<'py>,
    source: Option<&Py<PyAny>>,
    mut planes: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    match source {
        Some(image) => image.bind(py).call_method1("with_planes", (planes,)),
        None if planes.len() == 1 => Ok(planes.remove(0)),
        None => PyTuple::new(py, planes).map(Bound::into_any),
    }
}
