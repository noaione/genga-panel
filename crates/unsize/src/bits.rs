//! sign bit planes. a DCT coefficient only matters here as negative, positive
//! or zero, so each row is packed into two bit planes and inversions between
//! two rows are counted 64 coefficients at a time.

/// words needed for `len` bits.
pub(crate) fn words_for(len: usize) -> usize {
    len.div_ceil(64)
}

/// gathers the low bit of eight 0/1 bytes into one byte with a single multiply.
fn gather(bytes: &[u8]) -> u64 {
    let word = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
    word.wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// packs 64 samples into two words. the comparisons are written as fixed
/// size loops over byte arrays so they compile to vector compares.
fn pack64(chunk: &[f32; 64]) -> (u64, u64) {
    let mut up = [0u8; 64];
    let mut un = [0u8; 64];
    for i in 0..64 {
        up[i] = (chunk[i] > 0.0) as u8;
        un[i] = (chunk[i] < 0.0) as u8;
    }
    let (mut p, mut n) = (0u64, 0u64);
    for g in 0..8 {
        p |= gather(&up[g * 8..g * 8 + 8]) << (g * 8);
        n |= gather(&un[g * 8..g * 8 + 8]) << (g * 8);
    }
    (p, n)
}

/// packs the signs of `row` into `pos` and `neg` (LSB first). NaN counts as
/// zero. unused tail bits stay clear so they never count as inversions.
pub(crate) fn pack_signs(row: &[f32], pos: &mut [u64], neg: &mut [u64]) {
    let (full, tail) = row.as_chunks::<64>();
    let mut words = pos.iter_mut().zip(neg.iter_mut());
    for (chunk, (p, n)) in full.iter().zip(&mut words) {
        (*p, *n) = pack64(chunk);
    }
    if !tail.is_empty() {
        let mut padded = [0.0f32; 64];
        padded[..tail.len()].copy_from_slice(tail);
        let (p, n) = words.next().expect("a word for the tail");
        (*p, *n) = pack64(&padded);
    }
}

/// transposes a 64x64 bit block in place (row r, column c is bit c of word r).
fn transpose64(a: &mut [u64; 64]) {
    let mut j = 32;
    let mut m = 0x0000_0000_FFFF_FFFFu64;
    while j != 0 {
        let mut k = 0;
        while k < 64 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

/// transposes a `rows` x `cols` bit matrix stored with `words_for(cols)` words
/// per row into a `cols` x `rows` one. this is how the height analysis gets its
/// sign planes without a second float transpose.
pub(crate) fn transpose_bits(src: &[u64], rows: usize, cols: usize) -> Vec<u64> {
    let (sw, dw) = (words_for(cols), words_for(rows));
    let mut dst = vec![0u64; cols * dw];
    let mut block = [0u64; 64];
    for bi in 0..dw {
        for bj in 0..sw {
            for (k, slot) in block.iter_mut().enumerate() {
                let r = bi * 64 + k;
                *slot = if r < rows { src[r * sw + bj] } else { 0 };
            }
            transpose64(&mut block);
            for (k, &word) in block.iter().enumerate() {
                let c = bj * 64 + k;
                if c < cols {
                    dst[c * dw + bi] = word;
                }
            }
        }
    }
    dst
}

/// number of positions where one row is positive and the other negative.
pub(crate) fn count_inversions(ap: &[u64], an: &[u64], bp: &[u64], bn: &[u64]) -> u32 {
    let mut total = 0u32;
    for i in 0..ap.len() {
        total += ((ap[i] & bn[i]) | (an[i] & bp[i])).count_ones();
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_matches_naive() {
        let row: Vec<f32> = (0..150)
            .map(|i| match i % 5 {
                0 => 1.0,
                1 => -2.0,
                2 => 0.0,
                3 => f32::NAN,
                _ => -0.0,
            })
            .collect();
        let (mut p, mut n) = (vec![0; 3], vec![0; 3]);
        pack_signs(&row, &mut p, &mut n);
        for (i, v) in row.iter().enumerate() {
            assert_eq!(p[i / 64] >> (i % 64) & 1, (*v > 0.0) as u64, "pos {i}");
            assert_eq!(n[i / 64] >> (i % 64) & 1, (*v < 0.0) as u64, "neg {i}");
        }
        assert_eq!(p[2] >> 22, 0);
    }

    #[test]
    fn transpose_matches_naive() {
        let (rows, cols) = (70, 131);
        let sw = words_for(cols);
        let mut src = vec![0u64; rows * sw];
        let mut s = 12345u64;
        for r in 0..rows {
            for c in 0..cols {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                if s >> 63 == 1 {
                    src[r * sw + c / 64] |= 1 << (c % 64);
                }
            }
        }
        let dst = transpose_bits(&src, rows, cols);
        let dw = words_for(rows);
        for r in 0..rows {
            for c in 0..cols {
                assert_eq!(
                    src[r * sw + c / 64] >> (c % 64) & 1,
                    dst[c * dw + r / 64] >> (r % 64) & 1
                );
            }
        }
    }
}
