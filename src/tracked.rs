use crate::counter::{bump_float_heavy, bump_float_light, bump_int_heavy, bump_int_light};
use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};

// ── TInt ─────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TInt(i64);

impl TInt {
    #[inline(always)]
    pub fn new(v: i64) -> Self {
        bump_int_light();
        Self(v)
    }

    #[inline(always)]
    pub fn raw(v: i64) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub fn get(self) -> i64 {
        self.0
    }

    #[inline(always)]
    pub fn assign(&mut self, v: TInt) {
        bump_int_light();
        self.0 = v.0;
    }
}

impl From<i64> for TInt {
    #[inline(always)]
    fn from(v: i64) -> Self {
        Self::new(v)
    }
}

impl From<TInt> for i64 {
    #[inline(always)]
    fn from(v: TInt) -> Self {
        v.0
    }
}

impl fmt::Display for TInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

// Арифметика: +, -, * → лёгкие; / → тяжёлая; % → тяжёлая (аналог деления).

impl Add for TInt {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        bump_int_light();
        Self(self.0 + rhs.0)
    }
}

impl Sub for TInt {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        bump_int_light();
        Self(self.0 - rhs.0)
    }
}

impl Mul for TInt {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        bump_int_light();
        Self(self.0 * rhs.0)
    }
}

impl Div for TInt {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        bump_int_heavy();
        Self(self.0 / rhs.0)
    }
}

impl Rem for TInt {
    type Output = Self;
    #[inline(always)]
    fn rem(self, rhs: Self) -> Self {
        bump_int_heavy();
        Self(self.0 % rhs.0)
    }
}

impl Neg for TInt {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        bump_int_light();
        Self(-self.0)
    }
}

// Составные присваивания (+=, -=, ...) считают одну операцию, не две.

impl AddAssign for TInt {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        bump_int_light();
        self.0 += rhs.0;
    }
}

impl SubAssign for TInt {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        bump_int_light();
        self.0 -= rhs.0;
    }
}

impl MulAssign for TInt {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        bump_int_light();
        self.0 *= rhs.0;
    }
}

impl DivAssign for TInt {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        bump_int_heavy();
        self.0 /= rhs.0;
    }
}

impl RemAssign for TInt {
    #[inline(always)]
    fn rem_assign(&mut self, rhs: Self) {
        bump_int_heavy();
        self.0 %= rhs.0;
    }
}

// ── TFloat ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd)]
pub struct TFloat(f64);

impl TFloat {
    #[inline(always)]
    pub fn new(v: f64) -> Self {
        bump_float_light();
        Self(v)
    }

    #[inline(always)]
    pub fn raw(v: f64) -> Self {
        Self(v)
    }

    #[inline(always)]
    pub fn get(self) -> f64 {
        self.0
    }

    #[inline(always)]
    pub fn assign(&mut self, v: TFloat) {
        bump_float_light();
        self.0 = v.0;
    }
}

impl From<f64> for TFloat {
    #[inline(always)]
    fn from(v: f64) -> Self {
        Self::new(v)
    }
}

impl From<TFloat> for f64 {
    #[inline(always)]
    fn from(v: TFloat) -> Self {
        v.0
    }
}

impl fmt::Display for TFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl Add for TFloat {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        bump_float_light();
        Self(self.0 + rhs.0)
    }
}

impl Sub for TFloat {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        bump_float_light();
        Self(self.0 - rhs.0)
    }
}

impl Mul for TFloat {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        bump_float_light();
        Self(self.0 * rhs.0)
    }
}

impl Div for TFloat {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        bump_float_heavy();
        Self(self.0 / rhs.0)
    }
}

impl Rem for TFloat {
    type Output = Self;
    #[inline(always)]
    fn rem(self, rhs: Self) -> Self {
        bump_float_heavy();
        Self(self.0 % rhs.0)
    }
}

impl Neg for TFloat {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        bump_float_light();
        Self(-self.0)
    }
}

impl AddAssign for TFloat {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        bump_float_light();
        self.0 += rhs.0;
    }
}

impl SubAssign for TFloat {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        bump_float_light();
        self.0 -= rhs.0;
    }
}

impl MulAssign for TFloat {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        bump_float_light();
        self.0 *= rhs.0;
    }
}

impl DivAssign for TFloat {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        bump_float_heavy();
        self.0 /= rhs.0;
    }
}

impl RemAssign for TFloat {
    #[inline(always)]
    fn rem_assign(&mut self, rhs: Self) {
        bump_float_heavy();
        self.0 %= rhs.0;
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::counter::{reset, snapshot};

    // Вспомогательная функция: сбрасывает счётчик перед тестом и возвращает дельту.
    // Важно: thread_local счётчики изолированы по потокам, поэтому тесты не мешают
    // друг другу, если их не запускать в одном потоке с явным сбросом.
    macro_rules! count_ops {
        ($body:block) => {{
            reset();
            $body;
            snapshot()
        }};
    }

    // ── TInt ────────────────────────────────────────────────────────────────

    #[test]
    fn tint_new_counts_one_assignment() {
        let ops = count_ops!({
            let _ = TInt::new(42);
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_raw_does_not_count() {
        let ops = count_ops!({
            let _ = TInt::raw(42);
        });
        assert_eq!(ops.int_light, 0);
        assert_eq!(ops.int_heavy, 0);
    }

    #[test]
    fn tint_add_counts_one_light() {
        let ops = count_ops!({
            let a = TInt::raw(3);
            let b = TInt::raw(4);
            let _ = a + b;
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_sub_counts_one_light() {
        let ops = count_ops!({
            let _ = TInt::raw(10) - TInt::raw(3);
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_mul_counts_one_light() {
        let ops = count_ops!({
            let _ = TInt::raw(6) * TInt::raw(7);
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_div_counts_one_heavy() {
        let ops = count_ops!({
            let _ = TInt::raw(10) / TInt::raw(2);
        });
        assert_eq!(ops.int_light, 0);
        assert_eq!(ops.int_heavy, 1);
    }

    #[test]
    fn tint_rem_counts_one_heavy() {
        let ops = count_ops!({
            let _ = TInt::raw(10) % TInt::raw(3);
        });
        assert_eq!(ops.int_heavy, 1);
    }

    #[test]
    fn tint_neg_counts_one_light() {
        let ops = count_ops!({
            let _ = -TInt::raw(5);
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_add_assign_counts_once_not_twice() {
        // += должна считать ОДНУ операцию, а не делегировать в Add (которая тоже считает).
        let ops = count_ops!({
            let mut a = TInt::raw(1);
            a += TInt::raw(2);
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_div_assign_counts_once_heavy() {
        let ops = count_ops!({
            let mut a = TInt::raw(10);
            a /= TInt::raw(2);
        });
        assert_eq!(ops.int_heavy, 1);
        assert_eq!(ops.int_light, 0);
    }

    #[test]
    fn tint_compound_expression_accumulates() {
        // (a + b) * c: два вызова + и *
        let ops = count_ops!({
            let a = TInt::raw(1);
            let b = TInt::raw(2);
            let c = TInt::raw(3);
            let _ = (a + b) * c;
        });
        assert_eq!(ops.int_light, 2); // add + mul
    }

    #[test]
    fn tint_assign_method_counts() {
        let ops = count_ops!({
            let mut a = TInt::raw(0);
            a.assign(TInt::raw(7));
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_from_counts_assignment() {
        let ops = count_ops!({
            let _: TInt = 42i64.into();
        });
        assert_eq!(ops.int_light, 1);
    }

    #[test]
    fn tint_display() {
        assert_eq!(TInt::raw(42).to_string(), "42");
    }

    // ── TFloat ──────────────────────────────────────────────────────────────

    #[test]
    fn tfloat_new_counts_one_assignment() {
        let ops = count_ops!({
            let _ = TFloat::new(1.0);
        });
        assert_eq!(ops.float_light, 1);
    }

    #[test]
    fn tfloat_raw_does_not_count() {
        let ops = count_ops!({
            let _ = TFloat::raw(1.0);
        });
        assert_eq!(ops.float_light, 0);
        assert_eq!(ops.float_heavy, 0);
    }

    #[test]
    fn tfloat_add_counts_light() {
        let ops = count_ops!({
            let _ = TFloat::raw(1.0) + TFloat::raw(2.0);
        });
        assert_eq!(ops.float_light, 1);
        assert_eq!(ops.float_heavy, 0);
    }

    #[test]
    fn tfloat_div_counts_heavy() {
        let ops = count_ops!({
            let _ = TFloat::raw(6.0) / TFloat::raw(2.0);
        });
        assert_eq!(ops.float_heavy, 1);
        assert_eq!(ops.float_light, 0);
    }

    #[test]
    fn tfloat_div_assign_counts_once_heavy() {
        let ops = count_ops!({
            let mut a = TFloat::raw(10.0);
            a /= TFloat::raw(4.0);
        });
        assert_eq!(ops.float_heavy, 1);
        assert_eq!(ops.float_light, 0);
    }

    #[test]
    fn tfloat_add_assign_counts_once() {
        let ops = count_ops!({
            let mut a = TFloat::raw(1.0);
            a += TFloat::raw(0.5);
        });
        assert_eq!(ops.float_light, 1);
    }

    #[test]
    fn tfloat_neg_counts_light() {
        let ops = count_ops!({
            let _ = -TFloat::raw(3.14);
        });
        assert_eq!(ops.float_light, 1);
    }

    #[test]
    fn tfloat_int_counters_unaffected_by_float_ops() {
        let ops = count_ops!({
            let _ = TFloat::raw(2.0) * TFloat::raw(3.0);
        });
        assert_eq!(ops.int_light, 0);
        assert_eq!(ops.int_heavy, 0);
    }

    #[test]
    fn mixed_int_and_float_count_independently() {
        let ops = count_ops!({
            let _ = TInt::raw(2) + TInt::raw(3); // int_light += 1
            let _ = TFloat::raw(1.0) / TFloat::raw(2.0); // float_heavy += 1
        });
        assert_eq!(ops.int_light, 1);
        assert_eq!(ops.float_heavy, 1);
        assert_eq!(ops.int_heavy, 0);
        assert_eq!(ops.float_light, 0);
    }
}
