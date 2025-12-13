//! This module provides a 2-dimensional vector named `Vec2` and its helper structs `UnitVec2`
//! and `Transform2`

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 2-dimensional vector using single precision floating point numbers
#[derive(Debug)]
pub struct Vec2 {
    i: f64,
    j: f64,
}

/// A 2-dimensional _unit_ vector using single precision floating point numbers
///
/// # Invariants
///
/// This struct promises the magnitude of the vector would be _1 ± `f64::EPSILON`_, unless initialised
/// with `UnitVec2::new_unchecked()`
///
/// ```
/// # use crate::vec_n::scalar::vec2::UnitVec2;
/// let uv = UnitVec2::new(13.0, 20.0).unwrap();
/// let norm = (uv.i().powi(2) + uv.j().powi(2)).sqrt(); // √(i^2 + j^2)
/// assert!((norm - 1.0).abs() <= f64::EPSILON);
/// ```
#[derive(Debug)]
pub struct UnitVec2 {
    i: f64,
    j: f64,
}

/// A 2x2 transformation matrix consisting of a 4 single precision floating
/// point numbers
///
/// # Layout
///
/// (a1, a2)
///
/// (b1, b2)
#[derive(Debug)]
pub struct Transform2(((f64, f64), (f64, f64)));

impl Vec2 {
    /// Creates a new 2-dimensional vector
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(1.0, 2.0);
    /// assert_eq!(v.i(), 1.0);
    /// assert_eq!(v.j(), 2.0);
    /// ```
    pub const fn new(i: f64, j: f64) -> Self {
        Self { i, j }
    }

    /// Creates a new 2-dimensional vector of 0 magnitude
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::zero();
    /// assert_eq!(v.i(), 0.0);
    /// assert_eq!(v.j(), 0.0);
    /// assert_eq!(v.norm_sq(), 0.0);
    /// ```
    pub const fn zero() -> Self {
        Self { i: 0.0, j: 0.0 }
    }

    /// Creates a new 2-dimensional vector of which both components are of magnitude 1
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::one();
    /// assert_eq!(v.i(), 1.0);
    /// assert_eq!(v.j(), 1.0);
    /// assert_eq!(v.norm_sq(), 2.0);
    /// ```
    pub const fn one() -> Self {
        Self { i: 1.0, j: 1.0 }
    }

    /// Returns the _i_-component of the vector
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(10.0, 0.0);
    /// assert_eq!(v.i(), 10.0);
    /// ```
    pub const fn i(&self) -> f64 {
        self.i
    }

    /// Returns the _j_-component of the vector
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(0.0, 10.0);
    /// assert_eq!(v.j(), 10.0);
    /// ```
    pub const fn j(&self) -> f64 {
        self.j
    }

    /// Returns the magnitude of the vector
    /// 
    /// This value should always be greater or equal to 0
    /// 
    /// # Example
    /// 
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(1.0, 1.0)
    /// ```
    pub fn norm(&self) -> f64 {
        f64::sqrt(self.i.mul_add(self.i, self.j * self.j))
    }

    pub const fn norm_sq(&self) -> f64 {
        self.i * self.i + self.j * self.j
    }

    pub fn unit_v(&self) -> Option<UnitVec2> {
        UnitVec2::new(self.i, self.j)
    }

    pub const fn dot(&self, rhs: &Vec2) -> f64 {
        self.i * rhs.i + self.j * rhs.j
    }

    pub const fn cross(&self, rhs: &Vec2) -> f64 {
        self.i * rhs.j - self.j * rhs.i
    }

    pub fn angle(&self, rhs: &Vec2) -> Option<f64> {
        let denom_sq = self.norm_sq() * rhs.norm_sq();
        if denom_sq == 0.0 {
            None
        } else {
            Some(f64::acos(
                (self.dot(rhs) / denom_sq.sqrt()).clamp(-1.0, 1.0),
            ))
        }
    }

    pub fn scalar_proj(&self, rhs: &Vec2) -> Option<f64> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0.0 {
            None
        } else {
            Some(self.dot(rhs) / norm_sq.sqrt())
        }
    }

    pub const fn vector_proj(&self, rhs: &Vec2) -> Option<Vec2> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0.0 {
            None
        } else {
            Some((self.dot(rhs) / norm_sq) * rhs)
        }
    }

    pub const fn reject(&self, rhs: &Vec2) -> Option<Vec2> {
        if let Some(v_proj) = self.vector_proj(rhs) {
            Some(self - &v_proj)
        } else {
            None
        }
    }

    pub const fn lerp(&self, rhs: &Vec2, t: f64) -> Vec2 {
        (1.0 - t) * self + t * rhs
    }

    pub fn rot(&self, th: &f64) -> Vec2 {
        Transform2::rot(th) * self
    }

    pub fn rot30(&self) -> Vec2 {
        Transform2::rot30() * self
    }

    pub fn rot45(&self) -> Vec2 {
        Transform2::rot60() * self
    }

    pub fn rot60(&self) -> Vec2 {
        Transform2::rot60() * self
    }

    pub const fn rot90(&self) -> Vec2 {
        Transform2::rot90() * self
    }

    pub fn rot120(&self) -> Vec2 {
        Transform2::rot120() * self
    }

    pub fn rot135(&self) -> Vec2 {
        Transform2::rot135() * self
    }

    pub fn rot150(&self) -> Vec2 {
        Transform2::rot150() * self
    }

    pub const fn rot180(&self) -> Vec2 {
        Transform2::rot180() * self
    }

    pub fn rot210(&self) -> Vec2 {
        Transform2::rot210() * self
    }

    pub fn rot225(&self) -> Vec2 {
        Transform2::rot225() * self
    }

    pub fn rot240(&self) -> Vec2 {
        Transform2::rot240() * self
    }

    pub const fn rot270(&self) -> Vec2 {
        Transform2::rot270() * self
    }

    pub fn rot300(&self) -> Vec2 {
        Transform2::rot300() * self
    }

    pub fn rot315(&self) -> Vec2 {
        Transform2::rot315() * self
    }

    pub fn rot330(&self) -> Vec2 {
        Transform2::rot330() * self
    }

    pub fn reflect(&self, th: &f64) -> Vec2 {
        Transform2::reflect(th) * self
    }

    pub const fn reflect_x(&self) -> Vec2 {
        Transform2::reflect_x() * self
    }

    pub const fn reflect_y(&self) -> Vec2 {
        Transform2::reflect_y() * self
    }

    pub const fn reflect_y_x(&self) -> Vec2 {
        Transform2::reflect_y_x() * self
    }

    pub const fn reflect_y_neg_x(&self) -> Vec2 {
        Transform2::reflect_y_neg_x() * self
    }
}

impl UnitVec2 {
    pub fn new(i: f64, j: f64) -> Option<Self> {
        if i == 0.0 && j == 0.0 {
            None
        } else {
            let inv = 1.0 / f64::sqrt(i.mul_add(i, j * j));
            Some(Self {
                i: i * inv,
                j: j * inv,
            })
        }
    }

    pub const fn i(&self) -> f64 {
        self.i
    }

    pub const fn j(&self) -> f64 {
        self.j
    }

    pub const fn new_unchecked(i: f64, j: f64) -> Self {
        Self { i, j }
    }

    pub const fn unit_i() -> Self {
        Self::new_unchecked(1.0, 0.0)
    }

    pub const fn unit_j() -> Self {
        Self::new_unchecked(0.0, 1.0)
    }

    pub const fn as_vec2(&self) -> Vec2 {
        Vec2::new(self.i, self.j)
    }
}

impl Transform2 {
    pub const fn new(a1: f64, a2: f64, b1: f64, b2: f64) -> Self {
        Self {
            0: ((a1, a2), (b1, b2)),
        }
    }

    pub fn rot(th: &f64) -> Self {
        let cos_th = th.cos();
        let sin_th = th.sin();
        Self::new(cos_th, -sin_th, sin_th, cos_th)
    }

    pub fn rot30() -> Self {
        let cos_30 = 3.0_f64.sqrt() / 2.0;
        let sin_30 = 1.0_f64 / 2.0;
        Self::new(cos_30, -sin_30, sin_30, cos_30)
    }

    pub fn rot45() -> Self {
        let ang_45 = 2_f64.sqrt() / 2.0;
        Self::new(ang_45, -ang_45, ang_45, ang_45)
    }

    pub fn rot60() -> Self {
        let sin_60 = 3.0_f64.sqrt() / 2.0;
        let cos_60 = 1.0_f64 / 2.0;
        Self::new(cos_60, -sin_60, sin_60, cos_60)
    }

    pub const fn rot90() -> Self {
        Self::new(0.0, -1.0, 1.0, 0.0)
    }

    pub fn rot120() -> Self {
        let sin_120 = 3.0_f64.sqrt() / 2.0;
        let cos_120 = -(1.0_f64 / 2.0);
        Self::new(cos_120, -sin_120, sin_120, cos_120)
    }

    pub fn rot135() -> Self {
        let sin_135 = 2_f64.sqrt() / 2.0;
        let cos_135 = -(2_f64.sqrt() / 2.0);
        Self::new(cos_135, -sin_135, sin_135, cos_135)
    }

    pub fn rot150() -> Self {
        let cos_150 = -(3.0_f64.sqrt() / 2.0);
        let sin_150 = 1.0_f64 / 2.0;
        Self::new(cos_150, -sin_150, sin_150, cos_150)
    }

    pub const fn rot180() -> Self {
        Self::new(-1.0, 0.0, 0.0, -1.0)
    }

    pub fn rot210() -> Self {
        let cos_210 = -(3.0_f64.sqrt() / 2.0);
        let sin_210 = -(1.0_f64 / 2.0);
        Self::new(cos_210, -sin_210, sin_210, cos_210)
    }

    pub fn rot225() -> Self {
        let sin_225 = -(2_f64.sqrt() / 2.0);
        let cos_225 = -(2_f64.sqrt() / 2.0);
        Self::new(cos_225, -sin_225, sin_225, cos_225)
    }

    pub fn rot240() -> Self {
        let sin_240 = -(3.0_f64.sqrt() / 2.0);
        let cos_240 = -(1.0_f64 / 2.0);
        Self::new(cos_240, -sin_240, sin_240, cos_240)
    }

    pub const fn rot270() -> Self {
        Self::new(0.0, 1.0, -1.0, 0.0)
    }

    pub fn rot300() -> Self {
        let sin_300 = -(3.0_f64.sqrt() / 2.0);
        let cos_300 = 1.0_f64 / 2.0;
        Self::new(cos_300, -sin_300, sin_300, cos_300)
    }

    pub fn rot315() -> Self {
        let sin_315 = -(2_f64.sqrt() / 2.0);
        let cos_315 = 2_f64.sqrt() / 2.0;
        Self::new(cos_315, -sin_315, sin_315, cos_315)
    }

    pub fn rot330() -> Self {
        let cos_330 = 3.0_f64.sqrt() / 2.0;
        let sin_330 = -(1.0_f64 / 2.0);
        Self::new(cos_330, -sin_330, sin_330, cos_330)
    }

    pub fn reflect(th: &f64) -> Self {
        let cos_2th = (th * 2.0).cos();
        let sin_2th = (th * 2.0).sin();
        Self::new(cos_2th, sin_2th, sin_2th, -cos_2th)
    }

    pub const fn reflect_x() -> Self {
        Self::new(1.0, 0.0, 0.0, -1.0)
    }

    pub const fn reflect_y() -> Self {
        Self::new(-1.0, 0.0, 0.0, 1.0)
    }

    pub const fn reflect_y_x() -> Self {
        Self::new(0.0, 1.0, 1.0, 0.0)
    }

    pub const fn reflect_y_neg_x() -> Self {
        Self::new(0.0, -1.0, -1.0, 0.0)
    }

    pub const fn dilate(x: f64, y: f64) -> Self {
        Self::new(y, 0.0, 0.0, x)
    }

    pub const fn shear(x: f64, y: f64) -> Self {
        Self::new(1.0, x, y, 1.0)
    }
}

impl TryFrom<Vec2> for UnitVec2 {
    type Error = ();

    fn try_from(value: Vec2) -> Result<Self, Self::Error> {
        value.unit_v().ok_or(())
    }
}

impl From<UnitVec2> for Vec2 {
    fn from(value: UnitVec2) -> Self {
        Vec2::new(value.i, value.j)
    }
}

impl From<[f64; 2]> for Vec2 {
    fn from(value: [f64; 2]) -> Self {
        Self::new(value[0], value[1])
    }
}

impl const Add for Vec2 {
    type Output = Vec2;

    fn add(self, rhs: Self) -> Self::Output {
        Vec2::new(self.i + rhs.i, self.j + rhs.j)
    }
}

impl const Add for &Vec2 {
    type Output = Vec2;

    fn add(self, rhs: Self) -> Self::Output {
        Vec2::new(self.i + rhs.i, self.j + rhs.j)
    }
}

impl const Sub for Vec2 {
    type Output = Vec2;

    fn sub(self, rhs: Self) -> Self::Output {
        Vec2::new(self.i - rhs.i, self.j - rhs.j)
    }
}

impl const Sub for &Vec2 {
    type Output = Vec2;

    fn sub(self, rhs: Self) -> Self::Output {
        Vec2::new(self.i - rhs.i, self.j - rhs.j)
    }
}

impl const Neg for Vec2 {
    type Output = Vec2;

    fn neg(self) -> Self::Output {
        Vec2::new(-self.i, -self.j)
    }
}

impl const Neg for &Vec2 {
    type Output = Vec2;

    fn neg(self) -> Self::Output {
        Vec2::new(-self.i, -self.j)
    }
}

impl const Mul<f64> for Vec2 {
    type Output = Vec2;

    fn mul(self, rhs: f64) -> Self::Output {
        Vec2::new(self.i * rhs, self.j * rhs)
    }
}

impl const Mul<Vec2> for f64 {
    type Output = Vec2;

    fn mul(self, rhs: Vec2) -> Self::Output {
        Vec2::new(self * rhs.i, self * rhs.j)
    }
}

impl const Mul<&Vec2> for f64 {
    type Output = Vec2;

    fn mul(self, rhs: &Vec2) -> Self::Output {
        Vec2::new(self * rhs.i, self * rhs.j)
    }
}

impl const Mul<&Vec2> for Transform2 {
    type Output = Vec2;

    fn mul(self, rhs: &Vec2) -> Self::Output {
        Vec2::new(
            self.0.0.0 * rhs.i + self.0.0.1 * rhs.j,
            self.0.1.0 * rhs.i + self.0.1.1 * rhs.j,
        )
    }
}

impl const Mul for Transform2 {
    type Output = Transform2;

    fn mul(self, rhs: Self) -> Self::Output {
        Self::new(
            self[0] * rhs[0] + self[1] * rhs[2],
            self[0] * rhs[1] + self[1] * rhs[3],
            self[2] * rhs[0] + self[3] * rhs[2],
            self[2] + rhs[1] + self[3] * rhs[3]
        )
    }
}

impl const Div<f64> for Vec2 {
    type Output = Vec2;

    fn div(self, rhs: f64) -> Self::Output {
        let inv_rhs = 1.0 / rhs;
        Vec2::new(self.i * inv_rhs, self.j * inv_rhs)
    }
}

impl const AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::new(self.i + rhs.i, self.j + rhs.j);
    }
}

impl const SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::new(self.i - rhs.i, self.j - rhs.j);
    }
}

impl const MulAssign<f64> for Vec2 {
    fn mul_assign(&mut self, rhs: f64) {
        *self = Self::new(self.i * rhs, self.j * rhs)
    }
}

impl const DivAssign<f64> for Vec2 {
    fn div_assign(&mut self, rhs: f64) {
        *self = Self::new(self.i / rhs, self.j / rhs)
    }
}

impl const PartialEq for Vec2 {
    fn eq(&self, other: &Self) -> bool {
        self.i == other.i && self.j == other.j
    }
}

impl const Index<usize> for Transform2 {
    type Output = f64;

    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.0.0.0,
            1 => &self.0.0.1,
            2 => &self.0.1.0,
            3 => &self.0.1.1,
            _ => panic!("Index out of range")
        }
    }
}