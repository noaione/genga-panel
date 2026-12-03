use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::lookup::MASK_ELEMENTS;
use crate::weights::{self, OGSOV_CLASSIFIER_BYTES, OGSOV_CLASSIFIERS, OGSOV_MAGIC, OGSOX_MAGIC};
use crate::{Error, OgsovModel, OgsoxModel, Result};

const MAGIC: &[u8; 4] = b"MCLR";
const CONTAINER_VERSION: u32 = 1;
const HEADER_BYTES: usize = 20;
const MAX_MANIFEST_BYTES: usize = 1 << 20;
// The largest current model, with up to one lookup run per table entry
// plus an optional leading false run of length zero.
const MAX_FILE_BYTES: usize = HEADER_BYTES
    + MAX_MANIFEST_BYTES
    + 16
    + OGSOV_CLASSIFIERS * OGSOV_CLASSIFIER_BYTES
    + (MASK_ELEMENTS + 1) * 4;

type Decode = fn(&'static str, &[u8]) -> Result<Model>;

/// A loaded model. The packed file identifies its family and revision.
#[derive(Debug)]
pub enum Model {
    Ogsov(OgsovModel),
    Ogsox(OgsoxModel),
}

impl Model {
    /// Read one self-contained `.mclrpack` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let io_error = |error: std::io::Error| {
            Error::asset("Color model", format!("{}: {error}", path.display()))
        };
        let mut bytes = Vec::new();
        File::open(path)
            .map_err(io_error)?
            .take(MAX_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(io_error)?;

        Self::from_bytes(&bytes).map_err(|error| match error {
            Error::Asset { asset, detail } => {
                Error::asset(asset, format!("{}: {detail}", path.display()))
            }
            error => error,
        })
    }

    /// Load one model from its packed representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if !bytes.starts_with(MAGIC) {
            return Err(Error::asset("Color model", "expected an MCLR header"));
        }
        let (family, decode): (&str, Decode) = match bytes.get(4..8) {
            Some(tag) if tag == OGSOV_MAGIC => ("OGSOV", |name, data| {
                weights::load_ogsov(name, data).map(Self::Ogsov)
            }),
            Some(tag) if tag == OGSOX_MAGIC => ("OGSOX", |name, data| {
                weights::load_ogsox(name, data).map(Self::Ogsox)
            }),
            _ => return Err(Error::asset("Color model", "unknown model family")),
        };
        let header = bytes
            .get(8..HEADER_BYTES)
            .ok_or_else(|| Error::asset(family, "truncated MCLR header"))?;
        let fields = header.as_chunks::<4>().0;
        let version = u32::from_le_bytes(fields[0]);
        let revision = u32::from_le_bytes(fields[1]);
        let manifest_bytes = u32::from_le_bytes(fields[2]) as usize;
        if version != CONTAINER_VERSION {
            return Err(Error::asset(
                family,
                format!("MCLR format version {version} is unsupported"),
            ));
        }
        if revision != 1 {
            return Err(Error::asset(
                family,
                format!("model revision {revision} is unsupported"),
            ));
        }
        if manifest_bytes > MAX_MANIFEST_BYTES || bytes.len() > MAX_FILE_BYTES {
            return Err(Error::asset(family, "packed file exceeds size limits"));
        }
        let (manifest, payload) = bytes[HEADER_BYTES..]
            .split_at_checked(manifest_bytes)
            .ok_or_else(|| Error::asset(family, "truncated manifest"))?;
        std::str::from_utf8(manifest).map_err(|_| Error::asset(family, "manifest is not UTF-8"))?;
        decode(family, payload)
    }

    /// The model family name.
    pub fn family(&self) -> &'static str {
        match self {
            Self::Ogsov(_) => "OGSOV",
            Self::Ogsox(_) => "OGSOX",
        }
    }

    /// The revision within the model family.
    pub fn revision(&self) -> u32 {
        match self {
            Self::Ogsov(_) | Self::Ogsox(_) => 1,
        }
    }
}
