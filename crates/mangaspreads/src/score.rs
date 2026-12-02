use crate::dsp::Gaussian;
use crate::features::{Band, EDGE_BAND, EdgeFeatures, WORK_H};
use crate::image::PageImage;
use crate::simd::mean_abs_diff;

/// Up to MAX_TRIM-1 columns may be missing on each side of a seam.
pub const MAX_TRIM: usize = 3;
/// Vertical misalignment searched, in rows at WORK_H.
pub const SHIFT: usize = 6;
/// High-pass scale: ignores gradients and screentone dots.
pub const HP_SIGMA: f64 = 12.0;
/// The edge is split into this many pieces for correlation.
pub const SEGMENTS: usize = 12;
/// A piece needs this much detail on both sides to count.
pub const SEG_ACTIVITY: f64 = 6.0;
/// Pixels this much darker than the paper count as artwork.
pub const PAPER_MARGIN: f64 = 25.0;
/// Other pages needed for the distinctiveness test; with fewer, a strict fixed rule is used.
pub const MIN_POOL: usize = 16;
/// Vertical smoothing applied before the distinctiveness test.
pub const DISTINCT_SIGMA: f64 = 4.0;
pub const STRICT_SEAM_RATIO: f64 = 2.0;
pub const STRICT_CORR: f64 = 0.5;
pub const STRICT_COVERAGE: f64 = 0.2;

const ROWS: std::ops::Range<usize> = SHIFT..WORK_H - SHIFT;
const N: usize = WORK_H - 2 * SHIFT;
const REFINE: usize = 16;

#[derive(Clone, Debug)]
pub struct SeamScore {
    pub is_spread: bool,
    pub reason: &'static str,
    /// Seam difference / in-page column difference (~1 = seamless).
    pub seam_ratio: f64,
    /// Median correlation of the detail along the seam.
    pub corr: f64,
    /// Share of the (emptier) edge that is artwork.
    pub coverage: f64,
    /// Pieces of the edge with detail on both sides.
    pub segments: usize,
    /// Seam fit / best fit with any other page (smoothed); NaN when not computed.
    pub distinct: f64,
    /// Mean absolute difference across the seam.
    pub mad: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectionParams {
    pub max_distinct: f64,
    pub max_seam_ratio: f64,
    pub min_coverage: f64,
    pub min_segments: usize,
    pub height_tol: f64,
}

impl Default for DetectionParams {
    fn default() -> Self {
        Self {
            max_distinct: 0.7,
            max_seam_ratio: 2.5,
            min_coverage: 0.05,
            min_segments: 3,
            height_tol: 0.02,
        }
    }
}

fn highpass(p: &[f32]) -> Vec<f32> {
    let mut blur = vec![0.0f32; p.len()];
    Gaussian::new(HP_SIGMA).blur(p, &mut blur);
    p.iter().zip(&blur).map(|(a, b)| a - b).collect()
}

/// Vertical smoothing used by the distinctiveness test.
pub fn smooth_band(band: &Band) -> Band {
    let g = Gaussian::new(DISTINCT_SIGMA);
    let mut out = Band::zeros();
    for c in 0..EDGE_BAND {
        g.blur(band.col(c), out.col_mut(c));
    }
    out
}

fn std_dev(x: &[f32]) -> f64 {
    let n = x.len() as f64;
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    (x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n).sqrt()
}

fn pearson(x: &[f32], y: &[f32]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let my = y.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        let (da, db) = (a as f64 - mx, b as f64 - my);
        sxy += da * db;
        sxx += da * da;
        syy += db * db;
    }
    (sxy / (sxx.sqrt() * syy.sqrt())).clamp(-1.0, 1.0)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Score the seam between left page `lf` and right page `rf` on its own.
///
/// Fills everything except `distinct`, which needs the other pages; `is_spread`
/// here applies the absolute checks only.
pub fn score_features(lf: &EdgeFeatures, rf: &EdgeFeatures, pr: &DetectionParams) -> SeamScore {
    let fail = |reason| SeamScore {
        is_spread: false,
        reason,
        seam_ratio: f64::INFINITY,
        corr: 0.0,
        coverage: 0.0,
        segments: 0,
        distinct: f64::NAN,
        mad: f64::INFINITY,
    };
    if !(lf.portrait() && rf.portrait()) {
        return fail("already landscape");
    }
    let diff = (lf.height as f64 - rf.height as f64).abs();
    if diff > pr.height_tol * lf.height.max(rf.height) as f64 {
        return fail("heights differ");
    }

    let (inner_l, inner_r) = (&lf.right, &rf.left);
    let mut best = (f64::INFINITY, 0usize, 0usize, 0usize);
    for ol in 0..MAX_TRIM {
        let a = &inner_l.col(ol)[ROWS];
        for orr in 0..MAX_TRIM {
            let col = inner_r.col(orr);
            for k in 0..=2 * SHIFT {
                let d = mean_abs_diff(&col[k..k + N], a);
                if d < best.0 {
                    best = (d, ol, orr, k);
                }
            }
        }
    }
    let (mad, ol, orr, k) = best;
    let a = &inner_l.col(ol)[ROWS];
    let b = &inner_r.col(orr)[k..k + N];

    let gap = ol + orr + 1;
    let intra = 0.5
        * (mean_abs_diff(inner_l.col(ol), inner_l.col(ol + gap))
            + mean_abs_diff(inner_r.col(orr), inner_r.col(orr + gap)));
    let seam_ratio = mad / intra.max(1.0);

    let share = |v: &[f32], paper: f64| {
        let t = (paper - PAPER_MARGIN) as f32;
        v.iter().filter(|&&x| x < t).count() as f64 / v.len() as f64
    };
    let coverage = share(a, lf.paper).min(share(b, rf.paper));

    let (ha, hb) = (highpass(a), highpass(b));
    let step = ha.len() / SEGMENTS;
    let mut local: Vec<f64> = (0..SEGMENTS)
        .filter_map(|s| {
            let (x, y) = (&ha[s * step..(s + 1) * step], &hb[s * step..(s + 1) * step]);
            (std_dev(x) > SEG_ACTIVITY && std_dev(y) > SEG_ACTIVITY).then(|| pearson(x, y))
        })
        .collect();
    let segments = local.len();
    let corr = if local.is_empty() {
        0.0
    } else {
        median(&mut local)
    };

    let mut sc = SeamScore {
        is_spread: false,
        reason: "",
        seam_ratio,
        corr,
        coverage,
        segments,
        distinct: f64::NAN,
        mad,
    };
    if coverage < pr.min_coverage {
        sc.reason = "inner edge mostly blank";
    } else if segments < pr.min_segments {
        sc.reason = "too little detail along the seam";
    } else if seam_ratio > pr.max_seam_ratio {
        sc.reason = "seam does not line up";
    } else {
        sc.is_spread = true;
        sc.reason = "seam lines up";
    }
    sc
}

/// Smallest seam MAD between one inner-edge band and any of `others`, with the
/// same trim/shift search as the main score. Candidates are ranked by an
/// unshifted comparison first and only the closest few get the full search.
fn best_fit(fixed: &Band, others: &[&Band], fixed_is_left: bool) -> f64 {
    if others.is_empty() {
        return f64::INFINITY;
    }
    let mut rough: Vec<(f64, usize)> = others
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let mut m = f64::INFINITY;
            for of in 0..MAX_TRIM {
                for oo in 0..MAX_TRIM {
                    m = m.min(mean_abs_diff(&o.col(oo)[ROWS], &fixed.col(of)[ROWS]));
                }
            }
            (m, i)
        })
        .collect();
    rough.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut best = f64::INFINITY;
    for &(_, i) in rough.iter().take(REFINE) {
        let o = others[i];
        for of in 0..MAX_TRIM {
            for oo in 0..MAX_TRIM {
                let (fc, oc) = (fixed.col(of), o.col(oo));
                for k in 0..=2 * SHIFT {
                    let d = if fixed_is_left {
                        mean_abs_diff(&oc[k..k + N], &fc[ROWS])
                    } else {
                        mean_abs_diff(&oc[ROWS], &fc[k..k + N])
                    };
                    best = best.min(d);
                }
            }
        }
    }
    best
}

/// Final decision for a seam that passed `score_features`.
///
/// `pool_left` / `pool_right`: smoothed left-edge and right-edge bands of every
/// OTHER portrait page.
pub fn apply_distinctiveness(
    sc: &mut SeamScore,
    lf: &EdgeFeatures,
    rf: &EdgeFeatures,
    pool_left: &[&Band],
    pool_right: &[&Band],
    params: &DetectionParams,
) {
    if pool_left.len().min(pool_right.len()) < MIN_POOL {
        let ok = sc.seam_ratio <= STRICT_SEAM_RATIO
            && sc.corr >= STRICT_CORR
            && sc.coverage >= STRICT_COVERAGE;
        sc.is_spread = ok;
        sc.reason = if ok {
            "seam lines up (strict check: too few pages to compare against)"
        } else {
            "strict check failed (too few pages to compare against)"
        };
        return;
    }
    let (inner_l, inner_r) = (smooth_band(&lf.right), smooth_band(&rf.left));
    let own = best_fit(&inner_l, &[&inner_r], true);
    let alt = best_fit(&inner_l, pool_left, true).min(best_fit(&inner_r, pool_right, false));
    sc.distinct = if alt > 1e-3 { own / alt } else { f64::INFINITY };
    if sc.distinct <= params.max_distinct {
        sc.reason = "seam lines up and is distinctive";
    } else {
        sc.is_spread = false;
        sc.reason = "edges fit other pages about as well (coincidental match)";
    }
}

/// Score two decoded images on their own. Without other pages to compare
/// against this applies the strict rule, so it is more conservative than
/// detection inside a folder.
pub fn score_seam(
    left: &PageImage<'_>,
    right: &PageImage<'_>,
    params: &DetectionParams,
) -> SeamScore {
    let (lf, rf) = (
        crate::features::edge_features(left),
        crate::features::edge_features(right),
    );
    let mut sc = score_features(&lf, &rf, params);
    if sc.is_spread {
        apply_distinctiveness(&mut sc, &lf, &rf, &[], &[], params);
    }
    sc
}
