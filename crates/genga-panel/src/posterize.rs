use nimages::posterize::{self, PosterizeError};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::frame::{Format, Frame, max_sample};
use crate::gray_shades::GrayShades;

fn to_py_err(error: PosterizeError) -> PyErr {
    if error == PosterizeError::Allocation {
        PyMemoryError::new_err(error.message())
    } else {
        PyValueError::new_err(error.message())
    }
}

/// Reduce the number of levels in each plane, preserving the input sample format.
#[pyfunction(signature = (image, *, bits=None, method=0, shades=None, bit_depth=None))]
fn apply_posterize<'py>(
    image: &Bound<'py, PyAny>,
    bits: Option<u8>,
    method: u8,
    shades: Option<PyRef<'py, GrayShades>>,
    bit_depth: Option<u8>,
) -> PyResult<Bound<'py, PyAny>> {
    if method > 1 {
        return Err(PyValueError::new_err("posterize method must be 0 or 1"));
    }
    let mut frame = Frame::read(image, bit_depth, false)?;
    let depth = frame.format.integer_depth()?;
    let bits = match (bits, shades) {
        (Some(bits), None) => bits,
        (None, Some(shades)) if shades.bit_depth == depth => {
            let count = shades.__len__();
            if count == 0 {
                return Err(PyValueError::new_err(
                    "shade-derived posterization requires at least one shade",
                ));
            }
            (usize::BITS - (count - 1).leading_zeros()).max(1) as u8
        }
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "gray shades bit depth does not match the image",
            ));
        }
        _ => return Err(PyValueError::new_err("pass either bits or gray shades")),
    };
    if !(1..=depth).contains(&bits) {
        return Err(PyValueError::new_err(format!(
            "posterize bits must be between 1 and {depth}"
        )));
    }
    let py = image.py();
    py.detach(|| -> PyResult<()> {
        let fitted = if method == 1 {
            let hist = frame.histogram(false)?;
            Some(posterize::lloyd_max_levels(hist.counts(), 1usize << bits).map_err(to_py_err)?)
        } else {
            None
        };
        match (frame.format, fitted) {
            (Format::U8, Some(levels)) => {
                frame.map_u8(&posterize::posterize_lut_from_levels_u8(&levels).map_err(to_py_err)?);
            }
            (Format::U8, None) => {
                let table = posterize::posterize_lut(bits)
                    .ok_or_else(|| PyValueError::new_err("invalid posterize bits"))?;
                frame.map_u8(&table);
            }
            (_, Some(levels)) => {
                frame.map_u16(
                    &posterize::posterize_lut_from_levels_u16(&levels, max_sample(depth))
                        .map_err(to_py_err)?,
                );
            }
            (_, None) => {
                frame.map_u16(&posterize::posterize_lut_u16(bits, depth).map_err(to_py_err)?)
            }
        }
        Ok(())
    })?;
    frame.into_python(py)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(apply_posterize, module)?)
}
