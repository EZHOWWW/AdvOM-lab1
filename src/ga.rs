use crate::crossover::Crossover;
use crate::fitness::Fitness;
use crate::mutation::Mutation;
use crate::population::{Individual, Population};
use rand::{Rng, RngExt};

#[derive(Debug, Clone)]
pub struct GaConfig {
    pub p: usize,
    pub eps: f64,
    pub th: f64,
    pub max_epochs: usize,
    pub crossover: Crossover,
    pub mutation: Mutation,
}

pub struct Engine<R: Rng> {
    cfg: GaConfig,
    rng: R,
    fitness: Fitness,
    pop: Population,
}

pub enum StopReason {
    ThresholdReached(usize),
    MaxEpochsReached,
}

impl<R: Rng> Engine<R> {
    pub fn new(cfg: GaConfig, fitness: Fitness, mut rng: R) -> Self {
        let pop = Population::random(cfg.p, fitness.n(), &fitness, &mut rng);
        Self {
            cfg,
            rng,
            fitness,
            pop,
        }
    }
    pub fn pop(&self) -> &Population {
        &self.pop
    }
    pub fn cfg(&self) -> &GaConfig {
        &self.cfg
    }

    pub fn step(&mut self) -> f64 {
        let p = self.cfg.p;
        let mut pool: Vec<Individual> = Vec::with_capacity(2 * p);
        let pairs = p / 2;
        for _ in 0..pairs {
            let (i, j) = sample_pair(p, &mut self.rng);
            let (mut c1, mut c2) = self.cfg.crossover.apply(
                &self.pop.members[i].genome,
                &self.pop.members[j].genome,
                &mut self.rng,
            );
            self.cfg
                .mutation
                .apply(&mut c1, &mut self.rng, self.cfg.eps);
            self.cfg
                .mutation
                .apply(&mut c2, &mut self.rng, self.cfg.eps);
            pool.push(Individual::new(c1, &self.fitness));
            pool.push(Individual::new(c2, &self.fitness));
        }
        pool.extend(self.pop.members.drain(..));

        if pool.len() > p {
            pool.select_nth_unstable_by(p - 1, |a, b| {
                b.fitness
                    .partial_cmp(&a.fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            pool.truncate(p);
        }
        self.pop.members = pool;
        self.pop.best()
    }
    pub fn run<L: FnMut(usize, &Population)>(&mut self, mut logger: L) -> StopReason {
        logger(0, &self.pop);
        if self.pop.best() >= self.cfg.th {
            return StopReason::ThresholdReached(0);
        }
        for epoch in 1..self.cfg.max_epochs {
            let best = self.step();
            logger(epoch, &self.pop);
            if best >= self.cfg.th {
                return StopReason::ThresholdReached(epoch);
            }
        }
        StopReason::MaxEpochsReached
    }
}
pub fn sample_pair(p: usize, rng: &mut impl Rng) -> (usize, usize) {
    if p <= 1 {
        return (0, 0);
    }
    let i: usize = rng.random_range(0..p);
    let mut j: usize = rng.random_range(0..p - 1);
    if j >= i {
        j += 1;
    }
    (i, j)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitvec::BitVec;
    use rand::{SeedableRng, rngs::StdRng};

    fn base_cfg(p: usize) -> GaConfig {
        GaConfig {
            p,
            eps: 0.05,
            th: 0.95,
            max_epochs: 500,
            mutation: Mutation::SingleBit,
            crossover: Crossover::Random,
        }
    }

    // ── sample_pair ─────────────────────────────────────────────────────────

    #[test]
    fn sample_pair_never_equal_for_p_ge_2() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..1000 {
            let (i, j) = sample_pair(10, &mut rng);
            assert_ne!(i, j);
            assert!(i < 10 && j < 10);
        }
    }

    #[test]
    fn sample_pair_p1_gives_zero_zero() {
        let mut rng = StdRng::seed_from_u64(1);
        assert_eq!(sample_pair(1, &mut rng), (0, 0));
        assert_eq!(sample_pair(0, &mut rng), (0, 0));
    }

    #[test]
    fn sample_pair_p2_always_returns_distinct() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..100 {
            let (i, j) = sample_pair(2, &mut rng);
            assert!((i, j) == (0, 1) || (i, j) == (1, 0));
        }
    }

    #[test]
    fn sample_pair_distribution_covers_full_range() {
        // Грубая проверка: за 10_000 выборок из p=5 встретятся все 20 упорядоченных пар.
        let mut rng = StdRng::seed_from_u64(3);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..10_000 {
            seen.insert(sample_pair(5, &mut rng));
        }
        assert_eq!(seen.len(), 5 * 4, "должно быть p*(p-1) упорядоченных пар");
    }

    // ── Engine::new ─────────────────────────────────────────────────────────

    #[test]
    fn new_creates_population_of_size_p() {
        let mut rng = StdRng::seed_from_u64(10);
        let f = Fitness::new(3, 30, &mut rng);
        let eng = Engine::new(base_cfg(40), f, StdRng::seed_from_u64(11));
        assert_eq!(eng.pop().len(), 40);
    }

    #[test]
    fn new_is_deterministic_for_same_seed() {
        let mut rng = StdRng::seed_from_u64(100);
        let f = Fitness::new(3, 30, &mut rng);
        let a = Engine::new(base_cfg(40), f.clone(), StdRng::seed_from_u64(42));
        let b = Engine::new(base_cfg(40), f, StdRng::seed_from_u64(42));
        assert_eq!(a.pop().fitnesses(), b.pop().fitnesses());
    }

    // ── step ────────────────────────────────────────────────────────────────

    #[test]
    fn step_preserves_population_size() {
        let mut rng = StdRng::seed_from_u64(20);
        let f = Fitness::new(3, 30, &mut rng);
        let mut eng = Engine::new(base_cfg(40), f, StdRng::seed_from_u64(21));
        for _ in 0..10 {
            eng.step();
            assert_eq!(eng.pop().len(), 40);
        }
    }

    #[test]
    fn step_is_monotone_non_decreasing_in_best() {
        // (p+p)-селекция с родителями в пуле → лучший никогда не падает.
        let mut rng = StdRng::seed_from_u64(30);
        let f = Fitness::new(3, 40, &mut rng);
        let mut eng = Engine::new(base_cfg(60), f, StdRng::seed_from_u64(31));
        let mut prev = eng.pop().best();
        for _ in 0..25 {
            let curr = eng.step();
            assert!(curr >= prev - 1e-12, "best упал: {prev} → {curr}");
            prev = curr;
        }
    }

    #[test]
    fn step_fitness_values_are_valid_probabilities() {
        let mut rng = StdRng::seed_from_u64(40);
        let f = Fitness::new(3, 30, &mut rng);
        let mut eng = Engine::new(base_cfg(40), f, StdRng::seed_from_u64(41));
        for _ in 0..5 {
            eng.step();
            for v in eng.pop().fitnesses() {
                assert!((0.0..=1.0).contains(&v), "fitness вне [0,1]: {v}");
            }
        }
    }

    #[test]
    fn step_with_p1_does_not_panic() {
        // Вырожденный случай: pairs = 0, потомков нет, родитель остаётся.
        let mut rng = StdRng::seed_from_u64(50);
        let f = Fitness::new(3, 20, &mut rng);
        let mut eng = Engine::new(base_cfg(1), f, StdRng::seed_from_u64(51));
        let before = eng.pop().best();
        eng.step();
        assert_eq!(eng.pop().len(), 1);
        assert!((eng.pop().best() - before).abs() < 1e-12);
    }

    #[test]
    fn step_selects_top_p_by_fitness() {
        // После шага: нет особи с fitness < любой "выкинутой" из пула.
        // Проверяем через инвариант: min(pop) ≥ min(отброшенных) невозможно проверить
        // снаружи без повторного запуска, но можем проверить что max сохраняется.
        let mut rng = StdRng::seed_from_u64(60);
        let f = Fitness::new(3, 30, &mut rng);
        let mut eng = Engine::new(base_cfg(20), f, StdRng::seed_from_u64(61));
        for _ in 0..10 {
            let best_before = eng.pop().best();
            let after = eng.step();
            assert!(after >= best_before - 1e-12);
        }
    }

    // ── run ─────────────────────────────────────────────────────────────────

    #[test]
    fn run_stops_immediately_when_threshold_is_zero() {
        let mut rng = StdRng::seed_from_u64(70);
        let f = Fitness::new(3, 20, &mut rng);
        let mut cfg = base_cfg(30);
        cfg.th = 0.0;
        let mut eng = Engine::new(cfg, f, StdRng::seed_from_u64(71));
        match eng.run(|_, _| {}) {
            StopReason::ThresholdReached(0) => {}
            other => panic!(
                "ожидали ThresholdReached(0), получили {:?}",
                matches!(other, StopReason::ThresholdReached(_))
            ),
        }
    }

    #[test]
    fn run_hits_max_epochs_when_threshold_unreachable() {
        // th = 2.0 — недостижим (fitness ∈ [0,1]).
        let mut rng = StdRng::seed_from_u64(80);
        let f = Fitness::new(3, 30, &mut rng);
        let mut cfg = base_cfg(20);
        cfg.th = 2.0;
        cfg.max_epochs = 5;
        let mut eng = Engine::new(cfg, f, StdRng::seed_from_u64(81));
        assert!(matches!(eng.run(|_, _| {}), StopReason::MaxEpochsReached));
    }

    #[test]
    fn run_invokes_logger_each_epoch() {
        use std::cell::RefCell;
        let mut rng = StdRng::seed_from_u64(90);
        let f = Fitness::new(3, 20, &mut rng);
        let mut cfg = base_cfg(20);
        cfg.th = 2.0;
        cfg.max_epochs = 7;
        let mut eng = Engine::new(cfg, f, StdRng::seed_from_u64(91));
        let epochs = RefCell::new(Vec::new());
        eng.run(|e, _| epochs.borrow_mut().push(e));
        // Эпоха 0 (initial) + 1..max_epochs-1 → 0..=6.
        assert_eq!(*epochs.borrow(), (0..7).collect::<Vec<_>>());
    }

    #[test]
    fn run_converges_on_easy_target() {
        // Одна цель, n=20 — ГА должен сойтись за разумное число эпох.
        let target = BitVec::random(20, &mut StdRng::seed_from_u64(100));
        let f = Fitness::with_targets(vec![target]);
        let mut cfg = base_cfg(80);
        cfg.th = 1.0;
        cfg.max_epochs = 3000;
        let mut eng = Engine::new(cfg, f, StdRng::seed_from_u64(101));
        match eng.run(|_, _| {}) {
            StopReason::ThresholdReached(_) => {}
            StopReason::MaxEpochsReached => panic!("не сошёлся за 3000 эпох"),
        }
    }

    #[test]
    fn run_is_deterministic_for_same_seeds() {
        let mut rng = StdRng::seed_from_u64(110);
        let f = Fitness::new(3, 30, &mut rng);
        let mut cfg = base_cfg(30);
        cfg.max_epochs = 50;
        cfg.th = 2.0; // гарантированно дойдём до max_epochs
        let mut a = Engine::new(cfg.clone(), f.clone(), StdRng::seed_from_u64(111));
        let mut b = Engine::new(cfg, f, StdRng::seed_from_u64(111));
        a.run(|_, _| {});
        b.run(|_, _| {});
        assert_eq!(a.pop().fitnesses(), b.pop().fitnesses());
    }
}
