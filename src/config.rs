use clap::{Parser, ValueEnum};
use std::path::PathBuf;

use crate::crossover::Crossover;
use crate::mutation::Mutation;

#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum MutationKind {
    /// Замена одного случайного бита (по умолчанию).
    Single,
    /// Замена k случайных битов.
    Kbit,
    /// Замена подвектора длины t в случайной точке.
    Substring,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum CrossoverKind {
    /// Разрыв строго посередине.
    Deterministic,
    /// Разрыв в случайной точке 1..n-1.
    Random,
}

/// CLI для одиночного запуска ГА. Под ансамбли — bash-скрипты (п.39).
#[derive(Parser, Debug)]
#[command(
    name = "advom-lab1",
    about = "Генетический алгоритм (J3211 / ИТМО AdvOM lab1)"
)]
pub struct Cli {
    /// Длина битового вектора.
    #[arg(long, default_value_t = 50)]
    pub n: usize,

    /// Число эталонных векторов в функции потерь.
    #[arg(long, default_value_t = 3)]
    pub m: usize,

    /// Размер популяции.
    #[arg(long, default_value_t = 100)]
    pub p: usize,

    /// Вероятность мутации.
    #[arg(long, default_value_t = 0.05)]
    pub eps: f64,

    /// Порог остановки по fitness.
    #[arg(long, default_value_t = 0.95)]
    pub th: f64,

    /// Верхняя граница числа эпох.
    #[arg(long, default_value_t = 100_000)]
    pub max_epochs: usize,

    /// Seed для ГПСЧ (детерминирован через ChaCha12 / StdRng).
    #[arg(long, default_value_t = 42)]
    pub seed: u64,

    /// Отдельный seed для генерации эталонов функции потерь.
    /// По умолчанию совпадает с --seed.
    #[arg(long, default_value_t = 43)]
    pub fitness_seed: u64,

    /// Вид мутации.
    #[arg(long, value_enum, default_value_t = MutationKind::Single)]
    pub mutation: MutationKind,

    /// Параметр k для мутации Kbit.
    #[arg(long, default_value_t = 4)]
    pub k: usize,

    /// Параметр t для мутации Substring.
    #[arg(long, default_value_t = 4)]
    pub t: usize,

    /// Вид кроссинговера.
    #[arg(long, value_enum, default_value_t = CrossoverKind::Random)]
    pub crossover: CrossoverKind,

    /// Путь к JSONL-логу популяций (если указан — логгируем каждую эпоху).
    #[arg(long)]
    pub log: Option<PathBuf>,

    /// Тихий режим: не печатать сводку в stdout.
    #[arg(long, default_value_t = false)]
    pub quiet: bool,

    /// Машинно-читаемый JSON-вывод для Python-экспериментов (вместо форматированной сводки).
    #[arg(long, default_value_t = false)]
    pub stats_json: bool,
}

impl Cli {
    pub fn to_mutation(&self) -> Mutation {
        match self.mutation {
            MutationKind::Single => Mutation::SingleBit,
            MutationKind::Kbit => Mutation::KBit(self.k),
            MutationKind::Substring => Mutation::Substring(self.t),
        }
    }
    pub fn to_crossover(&self) -> Crossover {
        match self.crossover {
            CrossoverKind::Deterministic => Crossover::Deterministic,
            CrossoverKind::Random => Crossover::Random,
        }
    }
}
