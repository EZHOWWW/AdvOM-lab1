use crate::bitvec::BitVec;
use crate::fitness::Fitness;
use rand::Rng;

#[derive(Clone, Debug)]
pub struct Individual {
    pub genome: BitVec,
    pub fitness: f64,
}

impl Individual {
    pub fn new(genome: BitVec, fitness: &Fitness) -> Self {
        let f = fitness.eval(&genome);
        Self {
            genome,
            fitness: f,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Population {
    pub members: Vec<Individual>,
}

impl Population {
    pub fn random(p: usize, n: usize, fitness: &Fitness, rng: &mut impl Rng) -> Self {
        assert!(p > 0, "Популяция должна быть непустой");
        let members = (0..p)
            .map(|_| Individual::new(BitVec::random(n, rng), fitness))
            .collect();
        Self { members }
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
    }

    pub fn best(&self) -> f64 {
        self.members
            .iter()
            .map(|i| i.fitness)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn fitnesses(&self) -> Vec<f64> {
        self.members.iter().map(|i| i.fitness).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{SeedableRng, rngs::StdRng};

    #[test]
    fn random_population_has_correct_size() {
        let mut rng = StdRng::seed_from_u64(1);
        let f = Fitness::new(3, 50, &mut rng);
        let pop = Population::random(100, 50, &f, &mut rng);
        assert_eq!(pop.len(), 100);
    }

    #[test]
    fn best_is_max_fitness() {
        let mut rng = StdRng::seed_from_u64(2);
        let f = Fitness::new(3, 20, &mut rng);
        let pop = Population::random(50, 20, &f, &mut rng);
        let best = pop.best();
        for m in &pop.members {
            assert!(m.fitness <= best + 1e-12);
        }
    }

    #[test]
    fn fitnesses_in_unit_interval() {
        let mut rng = StdRng::seed_from_u64(3);
        let f = Fitness::new(3, 20, &mut rng);
        let pop = Population::random(30, 20, &f, &mut rng);
        for v in pop.fitnesses() {
            assert!((0.0..=1.0).contains(&v));
        }
    }
}
