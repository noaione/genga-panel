use std::mem::size_of_val;
use std::slice;
use std::sync::Arc;

use gambaran_dasar::python::ImageLayout;
use nimages::histogram::Histogram;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMemoryView, PyTuple};

use crate::gambaran;
use crate::pixels::Shape;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Format {
    U8,
    U16(u8),
    F32,
}

impl Format {
    pub(crate) fn depth(self) -> Option<u8> {
        match self {
            Self::U8 => Some(8),
            Self::U16(depth) => Some(depth),
            Self::F32 => None,
        }
    }

    pub(crate) fn integer_depth(self) -> PyResult<u8> {
        self.depth()
            .ok_or_else(|| PyTypeError::new_err("expected integer samples"))
    }
}

pub(crate) fn max_sample(depth: u8) -> u16 {
    (u16::MAX) >> (16 - depth)
}

pub(crate) enum Samples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

pub(crate) struct Plane {
    pub(crate) shape: Shape,
    pub(crate) samples: Samples,
}

impl Plane {
    fn read(
        object: &Bound<'_, PyAny>,
        channels: &[usize],
        bit_depth: Option<u8>,
        allow_float: bool,
    ) -> PyResult<(Self, Format)> {
        let buffer = PyUntypedBuffer::get(object)
            .map_err(|_| PyTypeError::new_err("expected a decoded image buffer"))?;
        let shape = Shape::read(&buffer, channels)?;
        let py = object.py();
        let (samples, format) = if let Ok(buffer) = buffer.as_typed::<u8>() {
            if bit_depth.is_some_and(|depth| depth != 8) {
                return Err(PyValueError::new_err("uint8 buffers require bit_depth=8"));
            }
            (Samples::U8(buffer.to_vec(py)?), Format::U8)
        } else if let Ok(buffer) = buffer.as_typed::<u16>() {
            let Some(depth @ 9..=16) = bit_depth else {
                return Err(PyValueError::new_err(
                    "uint16 buffers require bit_depth between 9 and 16",
                ));
            };
            (Samples::U16(buffer.to_vec(py)?), Format::U16(depth))
        } else if let (true, Ok(buffer)) = (allow_float, buffer.as_typed::<f32>()) {
            if bit_depth.is_some() {
                return Err(PyValueError::new_err("omit bit_depth for float32 buffers"));
            }
            (Samples::F32(buffer.to_vec(py)?), Format::F32)
        } else {
            return Err(PyTypeError::new_err(if allow_float {
                "expected a native-endian uint8, uint16, or float32 buffer"
            } else {
                "expected a native-endian uint8 or uint16 buffer"
            }));
        };
        Ok((Self { shape, samples }, format))
    }

    fn into_python(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        let (bytes, code) = match &self.samples {
            Samples::U8(samples) => (samples.as_slice(), "B"),
            Samples::U16(samples) => (u16_bytes(samples), "H"),
            Samples::F32(samples) => (f32_bytes(samples), "f"),
        };
        let owner = PyBytes::new(py, bytes);
        shaped_view(&owner, self.shape, code)
    }
}

pub(crate) fn shaped_view<'py>(
    owner: &Bound<'py, PyBytes>,
    shape: Shape,
    code: &str,
) -> PyResult<Bound<'py, PyAny>> {
    PyMemoryView::from(owner.as_any())?.call_method1("cast", (code, shape.dimensions()))
}

pub(crate) fn u16_bytes(samples: &[u16]) -> &[u8] {
    // SAFETY: initialized u16 samples have no padding and the slice keeps them alive.
    unsafe { slice::from_raw_parts(samples.as_ptr().cast(), size_of_val(samples)) }
}

pub(crate) fn f32_bytes(samples: &[f32]) -> &[u8] {
    // SAFETY: initialized f32 samples have no padding and the slice keeps them alive.
    unsafe { slice::from_raw_parts(samples.as_ptr().cast(), size_of_val(samples)) }
}

enum Planes {
    Packed(Plane),
    Yuv([Plane; 3]),
}

pub(crate) struct Frame {
    planes: Planes,
    pub(crate) format: Format,
    /// Set when the input was a gambaran image, so the output is one too.
    pub(crate) layout: Option<Arc<ImageLayout>>,
}

impl Frame {
    pub(crate) fn read(
        image: &Bound<'_, PyAny>,
        bit_depth: Option<u8>,
        allow_float: bool,
    ) -> PyResult<Self> {
        Self::read_with_channels(image, bit_depth, allow_float, &[1, 3])
    }

    pub(crate) fn read_with_channels(
        image: &Bound<'_, PyAny>,
        bit_depth: Option<u8>,
        allow_float: bool,
        packed_channels: &[usize],
    ) -> PyResult<Self> {
        let layout = gambaran::layout(image)?;
        let bit_depth = match &layout {
            Some(layout) => {
                gambaran::bit_depth((!layout.float).then_some(layout.bit_depth), bit_depth)?
            }
            None => bit_depth,
        };
        let (planes, format) = if let Ok(tuple) = image.cast::<PyTuple>() {
            let (y, u, v): (Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>) =
                tuple.extract()?;
            let (y, format) = Plane::read(&y, &[1], bit_depth, allow_float)?;
            let (u, u_format) = Plane::read(&u, &[1], bit_depth, allow_float)?;
            let (v, v_format) = Plane::read(&v, &[1], bit_depth, allow_float)?;
            if format != u_format || format != v_format {
                return Err(PyValueError::new_err(
                    "YUV planes must have the same sample format",
                ));
            }
            if (u.shape.width, u.shape.height) != (v.shape.width, v.shape.height)
                || u.shape.width > y.shape.width
                || u.shape.height > y.shape.height
            {
                return Err(PyValueError::new_err(
                    "YUV chroma planes must have matching dimensions within luma dimensions",
                ));
            }
            (Planes::Yuv([y, u, v]), format)
        } else {
            let (plane, format) = Plane::read(image, packed_channels, bit_depth, allow_float)?;
            (Planes::Packed(plane), format)
        };
        Ok(Self {
            planes,
            format,
            layout: layout.map(Arc::new),
        })
    }

    pub(crate) fn is_yuv(&self) -> bool {
        matches!(self.planes, Planes::Yuv(_))
    }

    pub(crate) fn luma_source(&self) -> &Plane {
        match &self.planes {
            Planes::Packed(plane) | Planes::Yuv([plane, ..]) => plane,
        }
    }

    pub(crate) fn planes_mut(&mut self) -> &mut [Plane] {
        match &mut self.planes {
            Planes::Packed(plane) => slice::from_mut(plane),
            Planes::Yuv(planes) => planes,
        }
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn planes(&self) -> &[Plane] {
        match &self.planes {
            Planes::Packed(plane) => slice::from_ref(plane),
            Planes::Yuv(planes) => planes,
        }
    }

    pub(crate) fn into_python(self, py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
        match self.planes {
            Planes::Packed(plane) => {
                let pixels = plane.into_python(py)?;
                match self.layout {
                    Some(layout) => gambaran::image(&layout, &pixels),
                    None => Ok(pixels),
                }
            }
            Planes::Yuv([y, u, v]) => {
                let planes = [y.into_python(py)?, u.into_python(py)?, v.into_python(py)?];
                PyTuple::new(py, planes).map(Bound::into_any)
            }
        }
    }

    pub(crate) fn histogram(&self, median_filter: bool) -> PyResult<Histogram> {
        let depth = self.format.integer_depth()?;
        let max = max_sample(depth);
        let plane = self.luma_source();
        let Shape { width, height, .. } = plane.shape;
        let channels = plane.shape.channels();

        let histogram = match &plane.samples {
            Samples::U8(samples) if channels == 1 && !median_filter => {
                Histogram::from_plane(samples, width, width, height)
            }
            Samples::U16(samples) if channels == 1 && !median_filter => {
                Histogram::from_u16_plane(u16_bytes(samples), width * 2, width, height, max)
            }
            Samples::U8(samples) => count_luma(width, height, max, median_filter, |index| {
                if channels == 1 {
                    u16::from(samples[index])
                } else {
                    let index = index * 3;
                    u16::from(nimages::luma::luma(
                        samples[index],
                        samples[index + 1],
                        samples[index + 2],
                    ))
                }
            }),
            Samples::U16(samples) => count_luma(width, height, max, median_filter, |index| {
                if channels == 1 {
                    samples[index]
                } else {
                    let index = index * 3;
                    nimages::luma::luma_u16(samples[index], samples[index + 1], samples[index + 2])
                }
            }),
            Samples::F32(_) => return Err(PyTypeError::new_err("expected integer samples")),
        };
        histogram.ok_or_else(|| PyMemoryError::new_err("could not allocate the image histogram"))
    }

    pub(crate) fn map_u8(&mut self, table: &[u8; 256]) {
        for plane in self.planes_mut() {
            if let Samples::U8(samples) = &mut plane.samples {
                for sample in samples {
                    *sample = table[usize::from(*sample)];
                }
            }
        }
    }

    pub(crate) fn map_u16(&mut self, table: &[u16]) {
        let max = table.len() - 1;
        for plane in self.planes_mut() {
            if let Samples::U16(samples) = &mut plane.samples {
                for sample in samples {
                    *sample = table[usize::from(*sample).min(max)];
                }
            }
        }
    }
}

/// The luminance source for histogram-based CPU and Vulkan filters.
pub(crate) enum HistogramInput {
    Cpu(Frame),
    #[cfg(feature = "vulkan")]
    Gpu(Py<crate::gpu::GpuFrame>),
}

impl HistogramInput {
    pub(crate) fn read(image: &Bound<'_, PyAny>, bit_depth: Option<u8>) -> PyResult<Self> {
        #[cfg(feature = "vulkan")]
        if let Ok(frame) = image.cast::<crate::gpu::GpuFrame>() {
            frame.get().check_depth(bit_depth)?;
            frame.get().integer_depth()?;
            return Ok(Self::Gpu(frame.clone().unbind()));
        }
        // Analysis only reads luma, so a YUV image needs no conversion.
        if gambaran::is_image(image)?
            && image
                .getattr("mode")?
                .extract::<String>()?
                .starts_with("YUV")
        {
            let depth = image.getattr("bit_depth")?.extract()?;
            let depth = gambaran::bit_depth(Some(depth), bit_depth)?;
            let luma = image.getattr("planes")?.get_item(0)?;
            return Frame::read(&luma, depth, false).map(Self::Cpu);
        }
        Frame::read(image, bit_depth, false).map(Self::Cpu)
    }

    pub(crate) fn count(&self, median: bool) -> PyResult<(Histogram, u8)> {
        match self {
            Self::Cpu(frame) => Ok((frame.histogram(median)?, frame.format.integer_depth()?)),
            #[cfg(feature = "vulkan")]
            Self::Gpu(frame) => Ok((frame.get().histogram(median)?, frame.get().integer_depth()?)),
        }
    }
}

fn count_luma(
    width: usize,
    height: usize,
    max: u16,
    median_filter: bool,
    sample: impl Fn(usize) -> u16,
) -> Option<Histogram> {
    if median_filter {
        return nimages::median::histogram(width, height, max, |x, y| sample(y * width + x));
    }
    let pixels = width * height;
    let bins = usize::from(max) + 1;
    let mut counts = Vec::new();
    counts.try_reserve_exact(bins).ok()?;
    counts.resize(bins, 0);
    for index in 0..pixels {
        counts[usize::from(sample(index).min(max))] += 1;
    }
    Histogram::from_counts_for_range(counts, pixels as u64, max)
}
