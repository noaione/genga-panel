use nimages::levels::{self, LevelError};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::frame::{Format, Frame, Samples, max_sample};
use crate::peaks::PeakStats;

fn to_py_err(error: LevelError) -> PyErr {
    if error == LevelError::Allocation {
        PyMemoryError::new_err(error.message())
    } else {
        PyValueError::new_err(error.message())
    }
}

fn code_value(value: f64, name: &str, max: u16) -> PyResult<i64> {
    if !(0.0..=f64::from(max)).contains(&value) || value.fract() != 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be a whole code value between 0 and {max}"
        )));
    }
    Ok(value as i64)
}

#[pyfunction]
fn apply_levels<'py>(
    image: &Bound<'py, PyAny>,
    bit_depth: Option<u8>,
    endpoints: (Option<f64>, Option<f64>),
    gamma: f64,
    peak_offset: i64,
    auto_gamma: bool,
    stats: Option<PyRef<'py, PeakStats>>,
) -> PyResult<Bound<'py, PyAny>> {
    let stats = stats.map(|stats| *stats);
    let (black, white) = endpoints;
    if stats.is_some() && (black.is_some() || white.is_some()) {
        return Err(PyValueError::new_err(
            "pass either stats or fixed black and white endpoints",
        ));
    }
    let mut frame = Frame::read(image, bit_depth, true)?;
    let py = image.py();
    py.detach(|| -> PyResult<()> {
        let Some(depth) = frame.format.depth() else {
            if frame.is_yuv() || stats.is_some() || peak_offset != 0 || auto_gamma {
                return Err(PyValueError::new_err(
                    "float32 levels require Gray or RGB with fixed endpoints, and no peak offset or auto_gamma",
                ));
            }
            let black = black.unwrap_or(0.0) / 255.0;
            let white = white.unwrap_or(255.0) / 255.0;
            levels::validate(black, white, gamma).map_err(to_py_err)?;
            for plane in frame.planes_mut() {
                if let Samples::F32(samples) = &mut plane.samples {
                    for sample in samples {
                        *sample = levels::apply_float_level(*sample, black, white, gamma);
                    }
                }
            }
            return Ok(());
        };
        let max = max_sample(depth);
        let (raw_black, white) = match stats {
            Some(stats) if stats.bit_depth == depth => (i64::from(stats.black), i64::from(stats.white())),
            Some(_) => return Err(PyValueError::new_err("peak stats bit depth does not match the image")),
            None => (
                code_value(black.unwrap_or(0.0), "black", max)?,
                code_value(white.unwrap_or(f64::from(max)), "white", max)?,
            ),
        };
        let black = raw_black.checked_add(peak_offset)
            .ok_or_else(|| PyValueError::new_err("black plus peak_offset exceeds the integer range"))?;
        if !(0..=i64::from(max)).contains(&black) || black >= white {
            return Err(PyValueError::new_err(format!(
                "black plus peak_offset must be within the sample range and below white ({white}), got {black}"
            )));
        }
        let gamma = if auto_gamma {
            levels::automatic_gamma_for_range(raw_black as u16, max)
                .ok_or_else(|| PyValueError::new_err("auto_gamma requires a raw black point below half the sample range"))?
        } else {
            gamma
        };
        if frame.format == Format::U8 {
            let table = levels::levels_lut(levels::percent_black(black), white as f64, gamma)
                .map_err(to_py_err)?;
            frame.map_u8(&table);
        } else {
            let table = levels::levels_lut_u16(black as u16, white as u16, gamma, max)
                .map_err(to_py_err)?;
            frame.map_u16(&table);
        }
        Ok(())
    })?;
    frame.into_python(py)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(apply_levels, module)?)
}
