use std::cell::RefCell;
use std::fmt;

/// Счётчики 7 категорий операций из условия задачи (пункт 8).
#[derive(Default, Clone, Copy)]
pub struct OpCounts {
    pub int_light: u64,   // (b) =, -, * для целых
    pub int_heavy: u64,   // (c) / для целых
    pub float_light: u64, // (d) =, -, * для вещественных
    pub float_heavy: u64, // (e) / для вещественных
    pub vec_writes: u64,  // (a) записывание в вектор
    pub index_reads: u64, // (f) чтений по индексу из массива
    pub dyn_vec_ops: u64, // (g) push/pop в динамический массив
}

impl OpCounts {
    pub fn total(&self) -> u64 {
        self.int_light
            + self.int_heavy
            + self.float_light
            + self.float_heavy
            + self.vec_writes
            + self.index_reads
            + self.dyn_vec_ops
    }
}

impl fmt::Display for OpCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "  (a) vec writes      : {}", self.vec_writes)?;
        writeln!(f, "  (b) int  light ops  : {}", self.int_light)?;
        writeln!(f, "  (c) int  heavy ops  : {}", self.int_heavy)?;
        writeln!(f, "  (d) float light ops : {}", self.float_light)?;
        writeln!(f, "  (e) float heavy ops : {}", self.float_heavy)?;
        writeln!(f, "  (f) index reads     : {}", self.index_reads)?;
        writeln!(f, "  (g) dyn vec ops     : {}", self.dyn_vec_ops)?;
        write!(f,   "      total           : {}", self.total())
    }
}
thread_local! {static COUNTER: RefCell<OpCounts> = RefCell::new(OpCounts::default())}

pub fn bump_int_light() {
    COUNTER.with_borrow_mut(|c| c.int_light += 1)
}

pub fn bump_int_heavy() {
    COUNTER.with_borrow_mut(|c| c.int_heavy += 1)
}

pub fn bump_float_light() {
    COUNTER.with_borrow_mut(|c| c.float_light += 1)
}

pub fn bump_float_heavy() {
    COUNTER.with_borrow_mut(|c| c.float_heavy += 1)
}

pub fn bump_vec_write(n: u64) {
    COUNTER.with_borrow_mut(|c| c.vec_writes += n)
}

pub fn bump_index_read(n: u64) {
    COUNTER.with_borrow_mut(|c| c.index_reads += n)
}

pub fn bump_dyn_vec(n: u64) {
    COUNTER.with_borrow_mut(|c| c.dyn_vec_ops += n)
}

pub fn snapshot() -> OpCounts {
    COUNTER.with_borrow(|c| *c)
}

pub fn reset() {
    COUNTER.with_borrow_mut(|c| *c = OpCounts::default())
}
