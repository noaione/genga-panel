//! Native extension for the `genga_panel` Python package.

use pyo3::prelude::*;

#[pymodule]
fn _genga_panel(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
