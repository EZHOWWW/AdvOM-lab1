use std::{u64, vec::Vec};

use crate::counter::{bump_index_read, bump_vec_write};
use rand::{Rng, RngExt};

#[derive(Clone, Debug)]
pub struct BitVec {
    bits: Vec<u64>,
    n: usize,
}
impl BitVec {
    pub fn zeros(n: usize) -> Self {
        Self {
            bits: vec![0u64; chunks_for(n)],
            n,
        }
    }
    pub fn ones(n: usize) -> Self {
        let mut bits = vec![u64::MAX; chunks_for(n)];
        // Баг #4: обнуляем неиспользуемые биты последнего чанка.
        let rem = n & 63;
        if rem != 0 {
            if let Some(last) = bits.last_mut() {
                *last = (1u64 << rem) - 1;
            }
        }
        Self { bits, n }
    }

    pub fn from_ints<T: PartialEq + Default + Copy>(ints: &[T]) -> Self {
        let zero = T::default();
        let n = ints.len();
        let chunks = chunks_for(n);
        let mut bits = vec![0u64; chunks];
        for (i, &v) in ints.iter().enumerate() {
            if v != zero {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self { bits, n }
    }
    pub fn from_bools(bools: &[bool]) -> Self {
        let n = bools.len();
        let chunks = chunks_for(n);
        let mut bits = vec![0u64; chunks];
        for (i, &b) in bools.iter().enumerate() {
            if b {
                bits[i >> 6] |= 1u64 << (i & 63);
            }
        }
        Self { bits, n }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn get(&self, i: usize) -> Option<bool> {
        if i >= self.n {
            return None;
        }
        bump_index_read(1);
        let word = self.bits[i >> 6];
        Some(word >> (i & 63) & 1 != 0)
    }

    // TODO: get_mut with BitRef
    #[inline]
    pub fn set(&mut self, i: usize, v: bool) -> Option<()> {
        if i >= self.n {
            return None;
        }
        let word = self.bits.get_mut(i >> 6)?;
        let mask = 1u64 << (i & 63);
        if v {
            *word |= mask;
        } else {
            *word &= !mask;
        }
        bump_vec_write(1);
        Some(())
    }

    #[inline]
    pub fn flip(&mut self, i: usize) -> Option<bool> {
        if i >= self.n {
            return None;
        }
        bump_vec_write(1);
        let word = self.bits.get_mut(i >> 6)?;
        let mask = 1u64 << (i & 63);
        *word ^= mask;
        Some(*word >> (i & 63) & 1 != 0)
    }

    pub fn flip_range(&mut self, start: usize, len: usize) -> Option<()> {
        if len == 0 || start + len > self.n {
            return None;
        }

        let end = start + len;
        let first = start >> 6;
        let last = (end - 1) >> 6;

        let target_words = self.bits.get_mut(first..=last)?;

        bump_vec_write(1);

        if first == last {
            let lo = start & 63;
            let hi = end - (first << 6);
            target_words[0] ^= chunk_mask(lo, hi);
        } else {
            target_words[0] ^= chunk_mask(start & 63, 64);

            let mid_len = target_words.len() - 1;
            for word in target_words[1..mid_len].iter_mut() {
                *word ^= u64::MAX;
                bump_vec_write(1);
            }
            let hi = end - (last << 6);
            target_words[mid_len] ^= chunk_mask(0, hi);
            bump_vec_write(1);
        }

        Some(())
    }
    pub fn random(n: usize, rng: &mut impl Rng) -> Self {
        let chunks = chunks_for(n);
        let mut bits: Vec<u64> = (0..chunks).map(|_| rng.random()).collect();
        let rem = n & 63;
        if rem != 0 {
            if let Some(last) = bits.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
        bump_vec_write(chunks as u64);
        Self { bits, n }
    }

    /// Расстояние Хэмминга: число позиций, где биты различаются.
    pub fn hamming(&self, other: &Self) -> u32 {
        debug_assert_eq!(self.n, other.n);
        self.bits
            .iter()
            .zip(other.bits.iter())
            .map(|(&a, &b)| {
                bump_index_read(2);
                (a ^ b).count_ones()
            })
            .sum()
    }

    /// Одноточечный кроссинговер в позиции cut.
    /// child1 = a[0..cut] ++ b[cut..n]
    /// child2 = b[0..cut] ++ a[cut..n]
    pub fn crossover_at(a: &Self, b: &Self, cut: usize) -> (Self, Self) {
        debug_assert_eq!(a.n, b.n);
        let n = a.n;
        debug_assert!(cut <= n);
        let chunks = chunks_for(n);
        let cut_chunk = cut >> 6;
        let cut_bit = cut & 63;

        let mut c1 = vec![0u64; chunks];
        let mut c2 = vec![0u64; chunks];

        for i in 0..cut_chunk {
            bump_index_read(2);
            c1[i] = a.bits[i];
            c2[i] = b.bits[i];
            bump_vec_write(2);
        }

        if cut_chunk < chunks {
            if cut_bit == 0 {
                for i in cut_chunk..chunks {
                    bump_index_read(2);
                    c1[i] = b.bits[i];
                    c2[i] = a.bits[i];
                    bump_vec_write(2);
                }
            } else {
                let lo_mask = (1u64 << cut_bit) - 1;
                let hi_mask = !lo_mask;
                bump_index_read(2);
                c1[cut_chunk] = (a.bits[cut_chunk] & lo_mask) | (b.bits[cut_chunk] & hi_mask);
                c2[cut_chunk] = (b.bits[cut_chunk] & lo_mask) | (a.bits[cut_chunk] & hi_mask);
                bump_vec_write(2);
                for i in (cut_chunk + 1)..chunks {
                    bump_index_read(2);
                    c1[i] = b.bits[i];
                    c2[i] = a.bits[i];
                    bump_vec_write(2);
                }
            }
        }

        (Self { bits: c1, n }, Self { bits: c2, n })
    }

    pub fn count_ones(&self) -> u32 {
        self.bits
            .iter()
            .map(|&c| {
                bump_index_read(1);
                c.count_ones()
            })
            .sum()
    }
}

#[inline(always)]
fn chunks_for(n: usize) -> usize {
    (n + 63) >> 6
}
#[inline]
fn chunk_mask(lo: usize, hi: usize) -> u64 {
    if hi == 64 {
        u64::MAX << lo
    } else {
        ((1u64 << hi) - 1) & (u64::MAX << lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counter::{reset, snapshot};

    macro_rules! count_ops {
        ($body:block) => {{
            reset();
            $body;
            snapshot()
        }};
    }

    // ── Конструкторы ─────────────────────────────────────────────────────────

    #[test]
    fn zeros_all_false() {
        let bv = BitVec::zeros(100);
        for i in 0..100 {
            assert!(!bv.get(i).unwrap(), "bit {i} should be 0");
        }
    }

    #[test]
    fn ones_all_true() {
        let bv = BitVec::ones(100);
        for i in 0..100 {
            assert!(bv.get(i).unwrap(), "bit {i} should be 1");
        }
    }

    // Баг #4: ones() не маскирует лишние биты последнего чанка.
    // count_ones() для ones(100) должен быть 100, не 128.
    #[test]
    fn ones_count_equals_n() {
        for n in [1, 63, 64, 65, 100, 127, 128] {
            let bv = BitVec::ones(n);
            assert_eq!(bv.count_ones() as usize, n, "ones({n}).count_ones() != {n}");
        }
    }

    // Баг #5: get() не должна возвращать Some за пределами n.
    #[test]
    fn get_out_of_bounds_returns_none() {
        let bv = BitVec::zeros(10);
        assert!(bv.get(10).is_none());
        assert!(bv.get(100).is_none());
    }

    // ── set ───────────────────────────────────────────────────────────────────

    #[test]
    fn set_true_then_get() {
        let mut bv = BitVec::zeros(128);
        for i in [0, 1, 7, 8, 63, 64, 65, 127] {
            bv.set(i, true);
            assert!(bv.get(i).unwrap(), "set({i}, true) then get should be true");
        }
    }

    #[test]
    fn set_false_clears_only_target_bit() {
        let mut bv = BitVec::ones(128);
        bv.set(5, false);
        // Бит 5 должен быть 0, все остальные — 1
        assert!(!bv.get(5).unwrap(), "bit 5 should be cleared");
        for i in (0..128).filter(|&x| x != 5) {
            assert!(
                bv.get(i).unwrap(),
                "bit {i} should still be 1 after set(5, false)"
            );
        }
    }

    #[test]
    fn set_roundtrip() {
        let mut bv = BitVec::zeros(64);
        bv.set(3, true);
        bv.set(3, false);
        assert!(!bv.get(3).unwrap());
    }

    // ── flip ──────────────────────────────────────────────────────────────────

    // Баг #1: 1u64 << i & 63 → (1u64 << i) & 63 из-за приоритета операторов.
    #[test]
    fn flip_toggles_correctly_across_word_boundary() {
        let mut bv = BitVec::zeros(128);
        for i in [0, 1, 62, 63, 64, 65, 127] {
            bv.flip(i);
            assert!(bv.get(i).unwrap(), "after flip({i}): should be 1");
            bv.flip(i);
            assert!(!bv.get(i).unwrap(), "after second flip({i}): should be 0");
        }
    }

    // Баг #3: возвращаемое значение использует mask как сдвиг вместо (i & 63).
    #[test]
    fn flip_returns_new_value() {
        let mut bv = BitVec::zeros(128);
        assert_eq!(bv.flip(7), Some(true), "flip 0→1 should return Some(true)");
        assert_eq!(
            bv.flip(7),
            Some(false),
            "flip 1→0 should return Some(false)"
        );
        assert_eq!(bv.flip(64), Some(true), "flip at word boundary");
    }

    #[test]
    fn flip_does_not_disturb_neighbours() {
        let mut bv = BitVec::zeros(128);
        bv.set(4, true);
        bv.set(6, true);
        bv.flip(5); // flip только бит 5
        assert!(bv.get(4).unwrap(), "bit 4 disturbed");
        assert!(bv.get(5).unwrap(), "bit 5 should be 1");
        assert!(bv.get(6).unwrap(), "bit 6 disturbed");
    }

    // ── flip_range ────────────────────────────────────────────────────────────

    #[test]
    fn flip_range_within_single_chunk() {
        let mut bv = BitVec::zeros(64);
        bv.flip_range(2, 4); // биты 2, 3, 4, 5
        for i in 0..64usize {
            let expected = (2..6).contains(&i);
            assert_eq!(bv.get(i).unwrap(), expected, "bit {i}");
        }
    }

    #[test]
    fn flip_range_across_chunk_boundary() {
        let mut bv = BitVec::zeros(128);
        bv.flip_range(60, 8); // биты 60..67, пересекает границу чанков
        for i in 0..128usize {
            let expected = (60..68).contains(&i);
            assert_eq!(bv.get(i).unwrap(), expected, "bit {i}");
        }
    }

    #[test]
    fn flip_range_full_vector() {
        let mut bv = BitVec::zeros(192); // 3 чанка
        bv.flip_range(0, 192);
        assert_eq!(bv.count_ones() as usize, 192);
    }

    #[test]
    fn flip_range_twice_is_identity() {
        let mut bv = BitVec::zeros(200);
        bv.flip_range(10, 100);
        bv.flip_range(10, 100);
        assert_eq!(bv.count_ones(), 0);
    }

    #[test]
    fn flip_range_returns_none_out_of_bounds() {
        let mut bv = BitVec::zeros(10);
        assert!(bv.flip_range(5, 10).is_none()); // 5+10 > 10
        assert!(bv.flip_range(10, 1).is_none());
    }

    #[test]
    fn flip_range_len_zero_is_none() {
        let mut bv = BitVec::zeros(10);
        // len=0 возвращает None по текущей реализации
        assert!(bv.flip_range(0, 0).is_none());
    }

    // ── Подсчёт операций ──────────────────────────────────────────────────────

    #[test]
    fn set_counts_one_vec_write() {
        let ops = count_ops!({
            let mut bv = BitVec::zeros(64);
            bv.set(0, true);
            bv.set(5, false);
        });
        assert_eq!(ops.vec_writes, 2);
    }

    #[test]
    fn get_counts_one_index_read() {
        let ops = count_ops!({
            let bv = BitVec::zeros(64);
            let _ = bv.get(0);
            let _ = bv.get(63);
        });
        assert_eq!(ops.index_reads, 2);
    }

    #[test]
    fn flip_range_counts_touched_chunks() {
        let ops = count_ops!({
            let mut bv = BitVec::zeros(192); // 3 чанка
            bv.flip_range(0, 192);
        });
        assert_eq!(ops.vec_writes, 3);
    }

    // ── chunk_mask ────────────────────────────────────────────────────────────

    #[test]
    fn chunk_mask_low_bits() {
        assert_eq!(chunk_mask(0, 4), 0b1111u64);
    }

    #[test]
    fn chunk_mask_mid_bits() {
        assert_eq!(chunk_mask(2, 5), 0b11100u64);
    }

    #[test]
    fn chunk_mask_full() {
        assert_eq!(chunk_mask(0, 64), u64::MAX);
    }

    #[test]
    fn chunk_mask_high_bit() {
        assert_eq!(chunk_mask(63, 64), 1u64 << 63);
    }
}
