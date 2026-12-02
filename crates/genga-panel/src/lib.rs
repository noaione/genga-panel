//! Native extension for the `genga_panel` Python package.

use pyo3::prelude::*;

mod color;
mod pixels;
mod spreads;

#[pymodule]
fn _genga_panel(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    spreads::register(module)?;
    color::register(module)
}
