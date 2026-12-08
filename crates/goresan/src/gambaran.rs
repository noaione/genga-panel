//! Reading and returning `gambaran.Image` without requiring gambaran at runtime.
//!
//! The filters work on gray, RGB and YUV samples, and on the lightness of Lab.
//! `levels` and `posterize` edit the colours of a palette. Other images are
//! converted by gambaran first, and the result stays in the converted mode.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyMemoryView, PyTuple};

use crate::lut::LookupTable;

/// Whether `object` is a `gambaran.Image`, without importing gambaran.
pub(crate) fn is_image(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let modules = object.py().import("sys")?.getattr("modules")?;
    let module = modules.call_method1("get", ("gambaran",))?;
    Ok(!module.is_none() && object.is_instance(&module.getattr("Image")?)?)
}

pub(crate) fn mode(image: &Bound<'_, PyAny>) -> PyResult<String> {
    image.getattr("mode")?.extract()
}

/// The integer bit depth of an image, or `None` for float samples.
pub(crate) fn depth(image: &Bound<'_, PyAny>) -> PyResult<Option<u8>> {
    let depth: u8 = image.getattr("bit_depth")?.extract()?;
    Ok((depth != 32).then_some(depth))
}

/// Refuse a caller's `bit_depth` that contradicts the image.
pub(crate) fn check_depth(image: &Bound<'_, PyAny>, given: Option<u8>) -> PyResult<()> {
    if given.is_some() && given != depth(image)? {
        return Err(PyValueError::new_err(
            "bit_depth does not match the gambaran image",
        ));
    }
    Ok(())
}

fn convert<'py>(
    image: &Bound<'py, PyAny>,
    mode: &str,
    bit_depth: Option<u8>,
) -> PyResult<Bound<'py, PyAny>> {
    let options = PyDict::new(image.py());
    if let Some(bit_depth) = bit_depth {
        options.set_item("bit_depth", bit_depth)?;
    }
    image.call_method("convert", (mode,), Some(&options))
}

fn rgb_mode(mode: &str) -> &'static str {
    if mode.ends_with('A') { "RGBA" } else { "RGB" }
}

fn to_srgb<'py>(image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let options = PyDict::new(image.py());
    // Lab means the same without a profile; XYZ does not say enough.
    if image.getattr("icc_profile")?.is_none() && mode(image)?.starts_with("LAB") {
        options.set_item("input_profile", "lab")?;
    }
    image.call_method("icc_transform", ("srgb",), Some(&options))
}

/// The same picture as gray, RGB, Lab or full range YUV samples, with any alpha.
pub(crate) fn colour<'py>(image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = image.py();
    let mode = mode(image)?;
    match mode.as_str() {
        "P" => image.call_method0("convert"),
        "CMYK" | "CMYKA" if image.getattr("icc_profile")?.is_none() => {
            convert(image, rgb_mode(&mode), None)
        }
        "CMYK" | "CMYKA" | "XYZ" | "XYZA" => to_srgb(image),
        "YUV" | "YUVA" => {
            let cicp: Option<(u8, u8, u8, bool)> = image.getattr("cicp")?.extract()?;
            match cicp {
                // Identity and YCgCo planes are not luma and chroma.
                Some((_, _, 0 | 8, _)) => convert(image, rgb_mode(&mode), None),
                // The filters map to the whole code range.
                Some((_, _, _, false)) => {
                    let options = PyDict::new(py);
                    options.set_item("full_range", true)?;
                    image.call_method("convert", (mode,), Some(&options))
                }
                _ => Ok(image.clone()),
            }
        }
        _ => Ok(image.clone()),
    }
}

/// A float image's samples as 16-bit, for the operations that count levels.
pub(crate) fn to_integer<'py>(image: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let mode = mode(image)?;
    convert(image, if mode == "F" { "L" } else { &mode }, Some(16))
}

/// A 16-bit result in the float mode of `original`.
pub(crate) fn to_float<'py>(
    result: &Bound<'py, PyAny>,
    original: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    convert(result, &mode(original)?, Some(32))
}

/// The prepared image behind `object`, when it is a float gambaran image.
pub(crate) fn float_image<'py>(object: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !is_image(object)? || depth(object)?.is_some() {
        return Ok(None);
    }
    colour(object).map(Some)
}

/// An 8-bit image for the detectors: RGB, RGBA when there is alpha (spread
/// detection lays it over white), or gray where `gray` allows.
pub(crate) fn detector_input<'py>(
    image: &Bound<'py, PyAny>,
    gray: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let image = match mode(image)?.as_str() {
        // Converting out of YUV handles range and matrix itself.
        "YUV" | "YUVA" => image.clone(),
        "LAB" | "LABA" => to_srgb(image)?,
        _ => colour(image)?,
    };
    let mode = mode(&image)?;
    let target = match mode.as_str() {
        "L" | "F" if gray => "L",
        mode if mode.ends_with('A') => "RGBA",
        _ => "RGB",
    };
    if mode == target && depth(&image)? == Some(8) {
        return Ok(image);
    }
    convert(&image, target, Some(8))
}

/// Filtered planes as buffers, or in a copy of the image they came from.
pub(crate) fn output<'py>(
    py: Python<'py>,
    source: Option<&Py<PyAny>>,
    mut planes: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let Some(source) = source else {
        return if planes.len() == 1 {
            Ok(planes.remove(0))
        } else {
            PyTuple::new(py, planes).map(Bound::into_any)
        };
    };
    let image = source.bind(py);
    match mode(image)?.as_str() {
        "LA" | "RGBA" | "LAB" | "LABA" => {
            planes[0] = crate::frame::restore_channels(image, &planes[0])?;
        }
        "YUVA" => planes.push(image.getattr("planes")?.get_item(3)?),
        _ => {}
    }
    image.call_method1("with_planes", (planes,))
}

pub(crate) fn is_palette(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(is_image(object)? && mode(object)? == "P")
}

/// A palette image with `table` applied to its colours, not to their alpha.
pub(crate) fn map_palette<'py>(
    image: &Bound<'py, PyAny>,
    table: &LookupTable,
) -> PyResult<Bound<'py, PyAny>> {
    let LookupTable::U8(table) = table else {
        return Err(PyValueError::new_err("a palette is 8-bit"));
    };
    let py = image.py();
    let palette = PyBuffer::<u8>::get(&image.getattr("palette")?)?;
    let &[count, width @ (3 | 4)] = palette.shape() else {
        return Err(PyValueError::new_err("a palette is (entries, 3 or 4)"));
    };
    let mut entries = palette.to_vec(py)?;
    for entry in entries.chunks_exact_mut(width) {
        for sample in &mut entry[..3] {
            *sample = table[usize::from(*sample)];
        }
    }
    let colours = PyMemoryView::from(PyBytes::new(py, &entries).as_any())?
        .call_method1("cast", ("B", (count, width)))?;
    image.call_method1("with_palette", (colours,))
}
