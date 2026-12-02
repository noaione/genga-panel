use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

#[cfg(feature = "vulkan")]
use {
    crate::frame::{Format, Frame, Plane, Samples, u16_bytes},
    crate::lut::LookupTable,
    crate::pixels::Shape,
    pyo3::exceptions::PyValueError,
};

#[pyclass(module = "genga_panel.gpu", frozen)]
struct Device {
    #[cfg(feature = "vulkan")]
    inner: genga_vulkan::Device,
}

#[pymethods]
impl Device {
    #[new]
    #[pyo3(signature = (device_index=0))]
    fn new(py: Python<'_>, device_index: usize) -> PyResult<Self> {
        #[cfg(feature = "vulkan")]
        {
            let inner = py
                .detach(|| genga_vulkan::Device::new(device_index))
                .map_err(to_py_err)?;
            Ok(Self { inner })
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (py, device_index);
            Err(PyRuntimeError::new_err(
                "genga-panel was built without the vulkan feature",
            ))
        }
    }

    #[cfg(feature = "vulkan")]
    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    /// Upload a decoded integer image and retain its format on the device.
    #[cfg(feature = "vulkan")]
    #[pyo3(signature = (image, *, bit_depth=None))]
    fn upload(&self, image: &Bound<'_, PyAny>, bit_depth: Option<u8>) -> PyResult<GpuFrame> {
        let frame = Frame::read(image, bit_depth, false)?;
        let bit_depth = frame.format.integer_depth()?;
        image.py().detach(|| {
            let planes = frame
                .planes()
                .iter()
                .map(|plane| {
                    let shape = plane.shape;
                    let width = shape.width * shape.channels();
                    // Vulkan's packed-word shader expects little-endian samples.
                    let storage = match &plane.samples {
                        Samples::U8(samples) => self.inner.upload(samples, width, shape.height, 1),
                        Samples::U16(samples) if cfg!(target_endian = "little") => self
                            .inner
                            .upload(u16_bytes(samples), width, shape.height, 2),
                        Samples::U16(samples) => {
                            let bytes: Vec<u8> = samples
                                .iter()
                                .flat_map(|sample| sample.to_le_bytes())
                                .collect();
                            self.inner.upload(&bytes, width, shape.height, 2)
                        }
                        Samples::F32(_) => {
                            return Err(PyValueError::new_err(
                                "Vulkan upload requires integer samples",
                            ));
                        }
                    }
                    .map_err(to_py_err)?;
                    Ok(GpuPlane { shape, storage })
                })
                .collect::<PyResult<_>>()?;
            Ok(GpuFrame {
                device: self.inner.clone(),
                bit_depth,
                planes,
            })
        })
    }

    /// Download a device frame as the same buffer layout used by CPU filters.
    #[cfg(feature = "vulkan")]
    fn download<'py>(
        &self,
        py: Python<'py>,
        frame: &Bound<'_, GpuFrame>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let frame = frame.get();
        let image = py.detach(|| {
            let planes = frame
                .planes
                .iter()
                .map(|plane| {
                    let bytes = self.inner.download(&plane.storage).map_err(to_py_err)?;
                    let samples = if frame.bit_depth == 8 {
                        Samples::U8(bytes)
                    } else {
                        Samples::U16(
                            bytes
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&bytes| u16::from_le_bytes(bytes))
                                .collect(),
                        )
                    };
                    Ok(Plane {
                        shape: plane.shape,
                        samples,
                    })
                })
                .collect::<PyResult<_>>()?;
            let format = if frame.bit_depth == 8 {
                Format::U8
            } else {
                Format::U16(frame.bit_depth)
            };
            Frame::from_planes(format, planes)
        })?;
        image.into_python(py)
    }
}

#[cfg(feature = "vulkan")]
struct GpuPlane {
    shape: Shape,
    storage: genga_vulkan::Plane,
}

/// An integer image on a Vulkan device.
#[pyclass(module = "genga_panel.gpu", frozen)]
pub(crate) struct GpuFrame {
    #[cfg(feature = "vulkan")]
    device: genga_vulkan::Device,
    #[pyo3(get)]
    pub(crate) bit_depth: u8,
    #[cfg(feature = "vulkan")]
    planes: Vec<GpuPlane>,
}

#[cfg(feature = "vulkan")]
impl GpuFrame {
    pub(crate) fn check_depth(&self, bit_depth: Option<u8>) -> PyResult<()> {
        if bit_depth.is_some_and(|depth| depth != self.bit_depth) {
            return Err(PyValueError::new_err(
                "bit_depth does not match the uploaded frame",
            ));
        }
        Ok(())
    }

    pub(crate) fn map(&self, table: LookupTable) -> PyResult<Self> {
        let inputs: Vec<_> = self.planes.iter().map(|plane| &plane.storage).collect();
        let outputs = self
            .device
            .map(&inputs, &table.words())
            .map_err(to_py_err)?;
        let planes = self
            .planes
            .iter()
            .zip(outputs)
            .map(|(plane, storage)| GpuPlane {
                shape: plane.shape,
                storage,
            })
            .collect();
        Ok(Self {
            device: self.device.clone(),
            bit_depth: self.bit_depth,
            planes,
        })
    }
}

#[cfg(feature = "vulkan")]
fn to_py_err(error: genga_vulkan::Error) -> PyErr {
    let message = error.to_string();
    match error {
        genga_vulkan::Error::InvalidPlane | genga_vulkan::Error::WrongDevice => {
            PyValueError::new_err(message)
        }
        _ => PyRuntimeError::new_err(message),
    }
}

/// Report whether this build includes the Vulkan backend.
#[pyfunction]
fn vulkan_is_built() -> bool {
    cfg!(feature = "vulkan")
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Device>()?;
    module.add_class::<GpuFrame>()?;
    module.add_function(wrap_pyfunction!(vulkan_is_built, module)?)
}
