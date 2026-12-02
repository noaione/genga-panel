use crate::image::{Channels, PageImage};
use crate::resample::{self, Filter, Plane};

/// Every page is compared at this height.
pub const WORK_H: usize = 1200;
/// Columns kept per side, column 0 = the edge itself.
pub const EDGE_BAND: usize = 8;

/// A (WORK_H x EDGE_BAND) float band, stored column by column.
#[derive(Clone, Debug, PartialEq)]
pub struct Band(pub(crate) Vec<f32>);

impl Band {
    pub(crate) fn zeros() -> Self {
        Band(vec![0.0; WORK_H * EDGE_BAND])
    }

    /// Column-major samples (`EDGE_BAND` columns of `WORK_H` rows), or `None` on a wrong length.
    pub fn from_vec(samples: Vec<f32>) -> Option<Self> {
        (samples.len() == WORK_H * EDGE_BAND).then_some(Band(samples))
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    #[inline]
    pub fn col(&self, c: usize) -> &[f32] {
        &self.0[c * WORK_H..(c + 1) * WORK_H]
    }

    #[inline]
    pub(crate) fn col_mut(&mut self, c: usize) -> &mut [f32] {
        &mut self.0[c * WORK_H..(c + 1) * WORK_H]
    }
}

/// Everything detection needs from one page, a few tens of KB instead of the image.
#[derive(Clone, Debug)]
pub struct EdgeFeatures {
    pub height: u32,
    pub width: u32,
    /// Column 0 = left edge.
    pub left: Band,
    /// Column 0 = right edge.
    pub right: Band,
    /// Brightness of blank paper on this page.
    pub paper: f64,
}

impl EdgeFeatures {
    pub fn portrait(&self) -> bool {
        self.width as f64 <= self.height as f64 * 1.05
    }
}

/// OpenCV's COLOR_RGB2GRAY in 15-bit fixed point.
#[inline]
fn gray(r: u8, g: u8, b: u8) -> f32 {
    ((r as i32 * 9798 + g as i32 * 19235 + b as i32 * 3735 + 16384) >> 15) as f32
}

/// Transparent areas are composited onto white, mirroring numpy's float32 arithmetic.
#[inline]
fn gray_rgba(px: &[u8]) -> f32 {
    let a = px[3] as f32 / 255.0f32;
    let mix = |c: u8| (c as f32 * a + 255.0f32 * (1.0f32 - a)) as u8;
    gray(mix(px[0]), mix(px[1]), mix(px[2]))
}

fn percentile99(plane: &[u8]) -> f64 {
    // four interleaved histograms avoid store-to-load stalls on flat regions
    let mut hists = [[0usize; 256]; 4];
    let (quads, rest) = plane.as_chunks::<4>();
    for q in quads {
        for (h, &v) in hists.iter_mut().zip(q) {
            h[v as usize] += 1;
        }
    }
    for &v in rest {
        hists[0][v as usize] += 1;
    }
    let hist: [usize; 256] = std::array::from_fn(|i| hists.iter().map(|h| h[i]).sum());
    let nth = |k: usize| -> f64 {
        let mut seen = 0;
        for (v, &c) in hist.iter().enumerate() {
            seen += c;
            if seen > k {
                return v as f64;
            }
        }
        255.0
    };
    let virt = (plane.len() - 1) as f64 * (99.0 / 100.0);
    let prev = virt.floor();
    let t = virt - prev;
    let a = nth(prev as usize);
    let b = nth((prev as usize + 1).min(plane.len() - 1));
    let diff = b - a;
    if t >= 0.5 {
        b - diff * (1.0 - t)
    } else {
        a + diff * t
    }
}

fn plane(data: &[u8], width: usize, height: usize, channels: usize) -> Plane<'_> {
    Plane {
        data,
        width,
        height,
        channels,
    }
}

pub fn edge_features(img: &PageImage<'_>) -> EdgeFeatures {
    let (w, h) = (img.width as usize, img.height as usize);
    let width = ((w * WORK_H) as f64 / h as f64)
        .round_ties_even()
        .max((2 * EDGE_BAND) as f64) as usize;
    let cols: Vec<usize> = (0..EDGE_BAND).chain(width - EDGE_BAND..width).collect();
    let c = img.channels.count();
    let same_size = width == w && WORK_H == h;

    let small = if img.channels == Channels::Rgba && !same_size {
        let pre = resample::premultiply(img.data);
        let mut r = resample::resize(plane(&pre, w, h, c), (width, WORK_H), Filter::Box, &cols);
        resample::unpremultiply(&mut r);
        r
    } else {
        resample::resize(
            plane(img.data, w, h, c),
            (width, WORK_H),
            Filter::Box,
            &cols,
        )
    };

    let nc = cols.len();
    let mut left = Band::zeros();
    let mut right = Band::zeros();
    for row in 0..WORK_H {
        for j in 0..nc {
            let px = &small[(row * nc + j) * c..(row * nc + j + 1) * c];
            let g = match img.channels {
                Channels::Gray => px[0] as f32,
                Channels::Rgb => gray(px[0], px[1], px[2]),
                Channels::Rgba => gray_rgba(px),
            };
            if j < EDGE_BAND {
                left.col_mut(j)[row] = g;
            } else {
                right.col_mut(nc - 1 - j)[row] = g;
            }
        }
    }

    let luma = resample::to_luma(img.data, img.channels);
    let all: Vec<usize> = (0..width).collect();
    let plane = resample::resize(
        plane(&luma, w, h, 1),
        (width, WORK_H),
        Filter::Bilinear,
        &all,
    );
    EdgeFeatures {
        height: img.height,
        width: img.width,
        left,
        right,
        paper: percentile99(&plane),
    }
}
