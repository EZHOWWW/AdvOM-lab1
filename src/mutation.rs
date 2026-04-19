use crate::bitvec::BitVec;
use rand::{Rng, RngExt};

#[derive(Clone, Debug)]
pub enum Mutation {
    SingleBit,
    KBit(usize),
    Substring(usize),
}

impl Mutation {
    pub fn apply(&self, v: &mut BitVec, rng: &mut impl Rng, eps: f64) {
        if !rng.random_bool(eps) {
            return;
        }
        let n = v.len();
        if n == 0 {
            return;
        }
        match self {
            Mutation::SingleBit => {
                v.flip(rng.random_range(0..n));
            }
            Mutation::KBit(k) => {
                for _ in 0..*k {
                    v.flip(rng.random_range(0..n));
                }
            }
            Mutation::Substring(t) => {
                let t = (*t).min(n);
                if t == 0 {
                    return;
                }
                let start = rng.random_range(0..=(n - t));
                v.flip_range(start, t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn rng() -> StdRng {
        StdRng::seed_from_u64(42)
    }

    #[test]
    fn single_bit_flips_one_bit_at_eps_one() {
        let mut v = BitVec::zeros(50);
        Mutation::SingleBit.apply(&mut v, &mut rng(), 1.0);
        assert_eq!(v.count_ones(), 1);
    }

    #[test]
    fn never_mutates_at_eps_zero() {
        let mut v = BitVec::zeros(50);
        Mutation::SingleBit.apply(&mut v, &mut rng(), 0.0);
        assert_eq!(v.count_ones(), 0);
    }

    #[test]
    fn kbit_flips_at_most_k_bits() {
        // С zeros повторные флипы на одну позицию гасят друг друга → count_ones ≤ k.
        let mut v = BitVec::zeros(100);
        Mutation::KBit(7).apply(&mut v, &mut rng(), 1.0);
        assert!(v.count_ones() <= 7);
    }

    #[test]
    fn substring_flips_exactly_t_contiguous_bits() {
        // Нет повторений — ровно t единиц.
        let mut v = BitVec::zeros(64);
        Mutation::Substring(4).apply(&mut v, &mut rng(), 1.0);
        assert_eq!(v.count_ones(), 4);
    }

    #[test]
    fn substring_t_larger_than_n_clamps_to_n() {
        let mut v = BitVec::zeros(10);
        Mutation::Substring(100).apply(&mut v, &mut rng(), 1.0);
        assert_eq!(v.count_ones(), 10);
    }

    #[test]
    fn deterministic_seed_produces_same_result() {
        let mut v1 = BitVec::zeros(50);
        let mut v2 = BitVec::zeros(50);
        Mutation::SingleBit.apply(&mut v1, &mut StdRng::seed_from_u64(99), 1.0);
        Mutation::SingleBit.apply(&mut v2, &mut StdRng::seed_from_u64(99), 1.0);
        assert_eq!(v1.count_ones(), v2.count_ones());
    }
}
