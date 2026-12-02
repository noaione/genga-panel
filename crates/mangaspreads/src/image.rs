use std::fmt;

/// Pixel layout of a decoded 8-bit page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channels {
    Gray,
    Rgb,
    Rgba,
}

impl Channels {
    pub const fn count(self) -> usize {
        match self {
            Channels::Gray => 1,
            Channels::Rgb => 3,
            Channels::Rgba => 4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Zero-sized image, or a buffer that doesn't match width x height x channels.
    InvalidImage(String),
    /// A forced pair that isn't two consecutive page numbers.
    NotConsecutive(u64, u64),
    /// The same page number was given twice.
    DuplicatePage(u64),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidImage(msg) => write!(f, "invalid image: {msg}"),
            Error::NotConsecutive(a, b) => write!(f, "pair {a}-{b} is not two consecutive pages"),
            Error::DuplicatePage(n) => write!(f, "page {n} given more than once"),
        }
    }
}

impl std::error::Error for Error {}

/// Borrowed, row-major, interleaved 8-bit pixels.
#[derive(Clone, Copy, Debug)]
pub struct PageImage<'a> {
    pub width: u32,
    pub height: u32,
    pub channels: Channels,
    pub data: &'a [u8],
}

impl<'a> PageImage<'a> {
    pub fn new(width: u32, height: u32, channels: Channels, data: &'a [u8]) -> Result<Self, Error> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidImage("zero-sized image".into()));
        }
        let expected = width as usize * height as usize * channels.count();
        if data.len() != expected {
            return Err(Error::InvalidImage(format!(
                "expected {expected} bytes for {width}x{height} {channels:?}, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }
}
