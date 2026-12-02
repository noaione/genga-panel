//! genga native modules.
//!
//! The Python-facing API lives in the genga package.
//! Most of the work are done in the other crates

use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pymodule]
fn _genga(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
