use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// Decoded samples in C order, owned before the caller detaches from Python.
pub(crate) struct Pixels {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) channels: usize,
    pub(crate) data: Vec<u8>,
}

impl Pixels {
    pub(crate) fn read(image: &Bound<'_, PyAny>, channels: &[usize]) -> PyResult<Self> {
        let buffer = PyBuffer::<u8>::get(image)
            .map_err(|_| PyTypeError::new_err("expected a uint8 buffer (e.g. a numpy array)"))?;
        let (height, width, count) = match *buffer.shape() {
            [height, width] => (height, width, 1),
            [height, width, count] => (height, width, count),
            _ => {
                return Err(PyValueError::new_err(
                    "image must have shape (H, W) or (H, W, C)",
                ));
            }
        };
        if !channels.contains(&count) {
            return Err(PyValueError::new_err(format!(
                "image has {count} channels, expected one of {channels:?}"
            )));
        }
        if width == 0 || height == 0 {
            return Err(PyValueError::new_err("invalid image: zero-sized image"));
        }
        let expected = width
            .checked_mul(height)
            .and_then(|size| size.checked_mul(count));
        if expected != Some(buffer.len_bytes()) {
            return Err(PyValueError::new_err(
                "invalid image: buffer length does not match shape",
            ));
        }
        Ok(Self {
            width,
            height,
            channels: count,
            data: buffer.to_vec(image.py())?,
        })
    }
}
