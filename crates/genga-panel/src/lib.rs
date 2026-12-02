//! Native extension for the `genga_panel` Python package.

use pyo3::prelude::*;

mod color;
mod deblur;
mod frame;
mod gpu;
mod gray_shades;
mod levels;
mod lut;
mod peaks;
mod pixels;
mod posterize;
mod spreads;

#[pymodule]
fn _genga_panel(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    spreads::register(module)?;
    color::register(module)?;
    gpu::register(module)?;
    peaks::register(module)?;
    gray_shades::register(module)?;
    levels::register(module)?;
    posterize::register(module)?;
    deblur::register(module)
}
