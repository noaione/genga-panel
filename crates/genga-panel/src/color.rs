use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

#[cfg(feature = "vulkan")]
use crate::gpu::GpuFrame;
use crate::pixels::Pixels;

pub(crate) fn to_py_err(error: mangacolor::Error) -> PyErr {
    let message = error.to_string();
    match error {
        mangacolor::Error::Asset { .. } => PyRuntimeError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

#[pyclass(module = "genga_panel.color", frozen)]
struct OgsovPrediction {
    #[pyo3(get)]
    score: f32,
    #[pyo3(get)]
    is_color: bool,
    #[pyo3(get)]
    confidence: f64,
    #[pyo3(get)]
    fast_gray: bool,
    probabilities: [f32; mangacolor::weights::OGSOV_CLASSIFIERS],
}

#[pymethods]
impl OgsovPrediction {
    #[getter]
    fn probabilities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.probabilities)
    }
}

#[pyclass(module = "genga_panel.color", frozen, get_all)]
struct OgsoxPrediction {
    score: f32,
    is_color: bool,
    confidence: f64,
    fast_gray: bool,
}

/// Report whether the OGSOV model is embedded and usable.
#[pyfunction]
fn ogsov_available() -> bool {
    mangacolor::ogsov_available()
}

/// Report whether the OGSOX model is embedded and usable.
#[pyfunction]
fn ogsox_available() -> bool {
    mangacolor::ogsox_available()
}

/// Run OGSOV on a uint8 RGB or RGBA buffer shaped (H, W, 3|4). Alpha is ignored.
#[pyfunction]
fn detect_ogsov(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<OgsovPrediction> {
    #[cfg(feature = "vulkan")]
    if let Ok(frame) = image.cast::<GpuFrame>() {
        let frame = frame.get();
        return py
            .detach(|| frame.classify(genga_vulkan::Device::detect_ogsov))
            .map(OgsovPrediction::from);
    }
    let px = Pixels::read(image, &[3, 4])?;
    let p = py
        .detach(|| mangacolor::detect_ogsov(&px.data, px.width, px.height, px.channels))
        .map_err(to_py_err)?;
    Ok(p.into())
}

impl From<mangacolor::ogsov::OgsovPrediction> for OgsovPrediction {
    fn from(p: mangacolor::ogsov::OgsovPrediction) -> Self {
        Self {
            score: p.score,
            is_color: p.is_color,
            confidence: p.confidence,
            fast_gray: p.fast_gray,
            probabilities: p.probabilities,
        }
    }
}

/// Run OGSOX on a uint8 RGB or RGBA buffer shaped (H, W, 3|4). Alpha is ignored.
#[pyfunction]
fn detect_ogsox(py: Python<'_>, image: &Bound<'_, PyAny>) -> PyResult<OgsoxPrediction> {
    #[cfg(feature = "vulkan")]
    if let Ok(frame) = image.cast::<GpuFrame>() {
        let frame = frame.get();
        return py
            .detach(|| frame.classify(genga_vulkan::Device::detect_ogsox))
            .map(OgsoxPrediction::from);
    }
    let px = Pixels::read(image, &[3, 4])?;
    let p = py
        .detach(|| mangacolor::detect_ogsox(&px.data, px.width, px.height, px.channels))
        .map_err(to_py_err)?;
    Ok(p.into())
}

impl From<mangacolor::ogsox::OgsoxPrediction> for OgsoxPrediction {
    fn from(p: mangacolor::ogsox::OgsoxPrediction) -> Self {
        Self {
            score: p.score,
            is_color: p.is_color,
            confidence: p.confidence,
            fast_gray: p.fast_gray,
        }
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<OgsovPrediction>()?;
    module.add_class::<OgsoxPrediction>()?;
    module.add_function(wrap_pyfunction!(ogsov_available, module)?)?;
    module.add_function(wrap_pyfunction!(ogsox_available, module)?)?;
    module.add_function(wrap_pyfunction!(detect_ogsov, module)?)?;
    module.add_function(wrap_pyfunction!(detect_ogsox, module)?)
}
