use std::f64;

use rand::Rng;

use crate::bitvec::BitVec;
use crate::tracked::TFloat;

#[derive(Debug, Clone)]
pub struct Fitness {
    targets: Vec<BitVec>,
    n: usize,
}

impl Fitness {
    pub fn new(m: usize, n: usize, rng: &mut impl Rng) -> Self {
        assert!(n > 0, "Длина вектора (n) должна быть больше 0");
        assert!(
            m > 0,
            "Количество целевых векторов (m) должно быть больше 0"
        );

        let targets = (0..m).map(|_| BitVec::random(n, rng)).collect();
        Self { targets, n }
    }
    pub fn eval(&self, x: &BitVec) -> f64 {
        let n_f = TFloat::new(self.n as f64);

        self.targets
            .iter()
            .map(|t| {
                let matching = TFloat::new((self.n as u32 - x.hamming(t)) as f64);
                (matching / n_f).get()
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn m(&self) -> usize {
        self.targets.len()
    }

    #[cfg(test)]
    pub fn with_targets(targets: Vec<BitVec>) -> Self {
        assert!(!targets.is_empty());
        let n = targets[0].len();
        Self { targets, n }
    }
}

#[cfg(test)]
mod tests {
    use rand::{SeedableRng, rngs::StdRng};

    use super::*;

    fn bv(bits: &[u8]) -> BitVec {
        BitVec::from_ints(bits)
    }

    // ── Конструкторы ─────────────────────────────────────────────────────────

    #[test]
    fn creation_stores_m_and_n() {
        let mut rng = StdRng::seed_from_u64(42);
        let f = Fitness::new(3, 50, &mut rng);
        assert_eq!(f.m(), 3);
        assert_eq!(f.n(), 50);
    }

    #[test]
    #[should_panic(expected = "Длина вектора (n) должна быть больше 0")]
    fn creation_panics_on_zero_n() {
        Fitness::new(3, 0, &mut StdRng::seed_from_u64(0));
    }

    #[test]
    #[should_panic(expected = "Количество целевых векторов (m) должно быть больше 0")]
    fn creation_panics_on_zero_m() {
        Fitness::new(0, 50, &mut StdRng::seed_from_u64(0));
    }

    // ── eval ─────────────────────────────────────────────────────────────────
    //
    // Пример из условия:
    //   x  = 0011
    //   t1 = 0101  → 2/4 = 0.50
    //   t2 = 0100  → 1/4 = 0.25
    //   t3 = 1011  → 3/4 = 0.75  ← максимум

    #[test]
    fn eval_task_example() {
        let f = Fitness::with_targets(vec![
            bv(&[0, 1, 0, 1]),
            bv(&[0, 1, 0, 0]),
            bv(&[1, 0, 1, 1]),
        ]);
        let result = f.eval(&bv(&[0, 0, 1, 1]));
        assert!((result - 0.75).abs() < 1e-10, "expected 0.75, got {result}");
    }

    #[test]
    fn eval_perfect_match_is_one() {
        let x = bv(&[1, 0, 1, 0, 1]);
        let f = Fitness::with_targets(vec![x.clone()]);
        assert!((f.eval(&x) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn eval_all_opposite_is_zero() {
        let f = Fitness::with_targets(vec![bv(&[0, 0, 0, 0])]);
        assert!((f.eval(&bv(&[1, 1, 1, 1])) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn eval_returns_max_not_first() {
        let f = Fitness::with_targets(vec![
            bv(&[0, 0, 0, 0]), // 0.0 против [1,1,1,1]
            bv(&[1, 1, 1, 1]), // 1.0
        ]);
        assert!((f.eval(&bv(&[1, 1, 1, 1])) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn eval_result_in_unit_interval() {
        let mut rng = StdRng::seed_from_u64(123);
        let f = Fitness::new(5, 50, &mut rng);
        for _ in 0..20 {
            let x = BitVec::random(50, &mut rng);
            let v = f.eval(&x);
            assert!(v >= 0.0 && v <= 1.0, "eval out of [0,1]: {v}");
        }
    }

    #[test]
    fn eval_single_bit_vector() {
        let f0 = Fitness::with_targets(vec![bv(&[0])]);
        assert!((f0.eval(&bv(&[0])) - 1.0).abs() < 1e-10);
        assert!((f0.eval(&bv(&[1])) - 0.0).abs() < 1e-10);
    }
}
