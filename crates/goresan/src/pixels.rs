use pyo3::buffer::{PyBuffer, PyUntypedBuffer};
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
        let converted;
        let image = if crate::gambaran::is_image(image)? {
            converted = crate::gambaran::detector_input(image, channels.contains(&1))?;
            &converted
        } else {
            image
        };
        let buffer = PyBuffer::<u8>::get(image)
            .map_err(|_| PyTypeError::new_err("expected a uint8 buffer (e.g. a numpy array)"))?;
        let shape = Shape::read(&buffer, channels)?;
        Ok(Self {
            width: shape.width,
            height: shape.height,
            channels: shape.channels(),
            data: buffer.to_vec(image.py())?,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) width: usize,
    pub(crate) height: usize,
    channel_axis: Option<usize>,
}

impl Shape {
    pub(crate) fn read(buffer: &PyUntypedBuffer, channels: &[usize]) -> PyResult<Self> {
        let (height, width, channel_axis) = match *buffer.shape() {
            [height, width] => (height, width, None),
            [height, width, count] => (height, width, Some(count)),
            _ => {
                return Err(PyValueError::new_err(
                    "image must have shape (H, W) or (H, W, C)",
                ));
            }
        };
        let count = channel_axis.unwrap_or(1);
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
            .and_then(|size| size.checked_mul(count))
            .and_then(|size| size.checked_mul(buffer.item_size()));
        if expected != Some(buffer.len_bytes()) {
            return Err(PyValueError::new_err(
                "invalid image: buffer length does not match shape",
            ));
        }
        Ok(Self {
            width,
            height,
            channel_axis,
        })
    }

    pub(crate) fn channels(self) -> usize {
        self.channel_axis.unwrap_or(1)
    }

    pub(crate) fn with_channels(self, channels: usize) -> Self {
        Self {
            channel_axis: Some(channels),
            ..self
        }
    }

    pub(crate) fn dimensions(self) -> Vec<usize> {
        let mut dimensions = vec![self.height, self.width];
        dimensions.extend(self.channel_axis);
        dimensions
    }
}
