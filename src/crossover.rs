use crate::bitvec::BitVec;
use rand::{Rng, RngExt};

#[derive(Clone, Debug)]
pub enum Crossover {
    /// Разрыв строго посередине (детерминированный).
    Deterministic,
    /// Разрыв в случайной позиции 1..n-1 (недетерминированный).
    Random,
}

impl Crossover {
    pub fn apply(&self, a: &BitVec, b: &BitVec, rng: &mut impl Rng) -> (BitVec, BitVec) {
        let n = a.len();
        if n <= 1 {
            return (a.clone(), b.clone());
        }
        let cut = match self {
            Crossover::Deterministic => n / 2,
            Crossover::Random => rng.random_range(1..n),
        };
        BitVec::crossover_at(a, b, cut)
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};
    use super::*;

    fn bv(bits: &[u8]) -> BitVec { BitVec::from_ints(bits) }

    // Пример из условия: cut=1
    //   a = 0 0 1 0  →  child1 = a[0..1] ++ b[1..4] = 0 | 1 0 0 = 0 1 0 0
    //   b = 1 1 0 0  →  child2 = b[0..1] ++ a[1..4] = 1 | 0 1 0 = 1 0 1 0

    #[test]
    fn deterministic_cut_at_mid() {
        // n=4, cut=2 → child1 = a[0..2] ++ b[2..4]
        let (c1, c2) = Crossover::Deterministic.apply(
            &bv(&[0, 0, 1, 0]),
            &bv(&[1, 1, 0, 0]),
            &mut StdRng::seed_from_u64(0),
        );
        // c1: биты 0,1 из a (0,0), биты 2,3 из b (0,0)
        assert_eq!(c1.get(0), Some(false));
        assert_eq!(c1.get(1), Some(false));
        assert_eq!(c1.get(2), Some(false));
        assert_eq!(c1.get(3), Some(false));
        // c2: биты 0,1 из b (1,1), биты 2,3 из a (1,0)
        assert_eq!(c2.get(0), Some(true));
        assert_eq!(c2.get(1), Some(true));
        assert_eq!(c2.get(2), Some(true));
        assert_eq!(c2.get(3), Some(false));
    }

    #[test]
    fn crossover_children_have_same_length() {
        let a = BitVec::random(50, &mut StdRng::seed_from_u64(1));
        let b = BitVec::random(50, &mut StdRng::seed_from_u64(2));
        let (c1, c2) = Crossover::Random.apply(&a, &b, &mut StdRng::seed_from_u64(3));
        assert_eq!(c1.len(), 50);
        assert_eq!(c2.len(), 50);
    }

    #[test]
    fn crossover_preserves_total_ones() {
        // Кроссинговер не создаёт и не уничтожает биты — сумма единиц сохраняется.
        let a = bv(&[1, 1, 0, 0, 1, 0]);
        let b = bv(&[0, 1, 1, 0, 0, 1]);
        let (c1, c2) = Crossover::Deterministic.apply(&a, &b, &mut StdRng::seed_from_u64(0));
        assert_eq!(a.count_ones() + b.count_ones(), c1.count_ones() + c2.count_ones());
    }

    #[test]
    fn random_crossover_is_deterministic_with_same_seed() {
        let a = BitVec::random(30, &mut StdRng::seed_from_u64(10));
        let b = BitVec::random(30, &mut StdRng::seed_from_u64(11));
        let (c1a, _) = Crossover::Random.apply(&a, &b, &mut StdRng::seed_from_u64(99));
        let (c1b, _) = Crossover::Random.apply(&a, &b, &mut StdRng::seed_from_u64(99));
        assert_eq!(c1a.count_ones(), c1b.count_ones());
    }

    #[test]
    fn single_element_returns_clones() {
        let (c1, c2) = Crossover::Random.apply(&bv(&[1]), &bv(&[0]), &mut StdRng::seed_from_u64(0));
        assert_eq!(c1.get(0), Some(true));
        assert_eq!(c2.get(0), Some(false));
    }
}
