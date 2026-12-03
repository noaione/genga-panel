use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use mangacolor::lookup::LookupTable;
use mangacolor::ogsov::{self, HISTOGRAM_LEN, OgsovPrediction, OgsovScratch};
use mangacolor::ogsox::{self, OgsoxPrediction, OgsoxScratch, TileAggregates};

use crate::runtime::{Buffer, Core, Grid, Pipeline, Readback};
use crate::{Device, Error, Plane, Result};

#[derive(Default)]
pub(super) struct Cache {
    shared: Mutex<Option<Arc<Shared>>>,
    ogsox: Mutex<Option<Arc<Ogsox>>>,
}

struct Shared {
    lookup: Buffer,
    histogram: Pipeline,
}

struct Ogsox {
    chroma: Buffer,
    gather: Pipeline,
    reduce: Pipeline,
}

impl Cache {
    fn shared(&self, core: &Arc<Core>, lookup: &LookupTable) -> Result<Arc<Shared>> {
        let mut cache = self.shared.lock().map_err(|_| Error::ColorResources)?;
        if let Some(shared) = cache.as_ref() {
            return Ok(Arc::clone(shared));
        }
        // Both embedded models share the same bitset. The shader reads each
        // 64-bit word as its low and high 32-bit halves.
        let lookup = Buffer::words(
            core,
            (0..lookup.words().len() * 2).map(|i| (lookup.words()[i / 2] >> (32 * (i % 2))) as u32),
        )?;
        let histogram = Pipeline::new(core, include_bytes!("../shaders/ogsov.spv"), 3, 6)?;
        let shared = Arc::new(Shared { lookup, histogram });
        *cache = Some(Arc::clone(&shared));
        Ok(shared)
    }

    fn ogsox(&self, core: &Arc<Core>) -> Result<Arc<Ogsox>> {
        let mut cache = self.ogsox.lock().map_err(|_| Error::ColorResources)?;
        if let Some(ogsox) = cache.as_ref() {
            return Ok(Arc::clone(ogsox));
        }
        let ogsox = Arc::new(Ogsox {
            chroma: Buffer::words(core, ogsox::chroma_table())?,
            gather: Pipeline::new(core, include_bytes!("../shaders/ogsox_gather.spv"), 4, 5)?,
            reduce: Pipeline::new(core, include_bytes!("../shaders/ogsox_reduce.spv"), 3, 3)?,
        });
        *cache = Some(Arc::clone(&ogsox));
        Ok(ogsox)
    }
}

thread_local! {
    static OGSOV_SCRATCH: RefCell<OgsovScratch> = RefCell::new(OgsovScratch::new());
    static OGSOX_SCRATCH: RefCell<OgsoxScratch> = RefCell::new(OgsoxScratch::new());
}

impl Device {
    /// Classify packed uint8 RGB or RGBA with the embedded OGSOV model.
    pub fn detect_ogsov(&self, plane: &Plane, channels: u32) -> Result<OgsovPrediction> {
        let (width, height) = self.color_dimensions(plane, channels)?;
        let model = mangacolor::embedded_ogsov()
            .ok_or_else(|| mangacolor::missing_model(mangacolor::assets::OGSOV_ASSET))?;
        let core = &self.0.core;
        let shared = self.0.color.shared(core, &model.lookup)?;
        let readback = Readback::new(core, ((HISTOGRAM_LEN + 1) * 4) as u64)?;
        let grid = Grid::new(width.div_ceil(4) * height);
        self.0.compute(1, |batch| {
            batch.clear(&readback.target);
            batch.compute_barrier();
            batch.dispatch(
                &shared.histogram,
                grid,
                [&plane.buffer, &shared.lookup, &readback.target],
                [
                    width,
                    height,
                    plane.layout.pitch,
                    channels,
                    u32::from(model.lookup.min_spread()),
                    HISTOGRAM_LEN as u32,
                ],
            )?;
            readback.finish(batch);
            Ok(())
        })?;
        let pixels = width * height;
        readback.read_words(|words| {
            if words[0] == pixels {
                return Ok(OgsovPrediction::fast_gray());
            }
            OGSOV_SCRATCH.with_borrow_mut(|scratch| {
                let features = ogsov::features_from_histogram(
                    scratch,
                    &words[..HISTOGRAM_LEN],
                    u64::from(pixels),
                    words[HISTOGRAM_LEN],
                    false,
                )?;
                Ok(ogsov::predict(model, &features, scratch, false))
            })
        })?
    }

    /// Classify packed uint8 RGB or RGBA with the embedded OGSOX model.
    pub fn detect_ogsox(&self, plane: &Plane, channels: u32) -> Result<OgsoxPrediction> {
        let (width, height) = self.color_dimensions(plane, channels)?;
        let model = mangacolor::embedded_ogsox()
            .ok_or_else(|| mangacolor::missing_model(mangacolor::assets::OGSOX_ASSET))?;
        let core = &self.0.core;
        let shared = self.0.color.shared(core, &model.lookup)?;
        let kernels = self.0.color.ogsox(core)?;
        let samples = Buffer::scratch(core, (u64::from(width) * u64::from(height) + 1) * 4)?;
        let origins = ogsox::tile_origins(width as usize, height as usize);
        let tiles = Buffer::words(
            core,
            (0..origins.len() * 2).map(|i| {
                let (y, x) = origins[i / 2];
                if i.is_multiple_of(2) {
                    x as u32
                } else {
                    y as u32
                }
            }),
        )?;
        let readback = Readback::new(core, (origins.len() * 8 * 4 * 4) as u64)?;
        self.0.compute(2, |batch| {
            batch.clear_prefix(&samples, 4);
            batch.compute_barrier();
            batch.dispatch(
                &kernels.gather,
                Grid::new(width * height),
                [&plane.buffer, &shared.lookup, &kernels.chroma, &samples],
                [
                    width,
                    height,
                    plane.layout.pitch,
                    channels,
                    u32::from(model.lookup.min_spread()),
                ],
            )?;
            batch.compute_barrier();
            batch.dispatch(
                &kernels.reduce,
                Grid::with_local_size(origins.len() as u32 * 8, 32),
                [&samples, &tiles, &readback.target],
                [width, height, origins.len() as u32],
            )?;
            readback.finish(batch);
            Ok(())
        })?;
        readback.read_words(|words| {
            let tiles = words.as_chunks::<32>().0;
            if tiles
                .iter()
                .all(|tile| tile.as_chunks::<4>().0.iter().all(|lane| lane[2] == 0))
            {
                return Ok(OgsoxPrediction::fast_gray());
            }
            OGSOX_SCRATCH.with_borrow_mut(|scratch| {
                let tiles = tiles.iter().map(tile_aggregates);
                let score = ogsox::score_from_tiles(
                    model,
                    width as usize,
                    height as usize,
                    tiles,
                    scratch,
                )?;
                Ok(OgsoxPrediction::from_score(score))
            })
        })?
    }

    fn color_dimensions(&self, plane: &Plane, channels: u32) -> Result<(u32, u32)> {
        self.check_device(plane)?;
        let layout = plane.layout;
        if layout.sample_bytes != 1
            || !matches!(channels, 3 | 4)
            || !layout.width.is_multiple_of(channels)
        {
            return Err(Error::ColorFormat);
        }
        Ok((layout.width / channels, layout.height))
    }
}

fn tile_aggregates(words: &[u32; 32]) -> TileAggregates {
    let lanes = words.as_chunks::<4>().0;
    TileAggregates {
        lanes: std::array::from_fn(|lane| f32::from_bits(lanes[lane][0])),
        squared_lanes: std::array::from_fn(|lane| f32::from_bits(lanes[lane][1])),
        maximum: f32::from_bits(lanes.iter().map(|lane| lane[2]).max().unwrap_or(0)),
        hits: lanes.iter().map(|lane| lane[3]).sum(),
    }
}
