use core::simd::f64x2;
use core::simd::Simd;
use std::ops::{Add, AddAssign, Div, DivAssign, Index, Mul, MulAssign, Neg, Sub, SubAssign};
use std::simd::prelude::SimdFloat;
use std::simd::simd_swizzle;

#[repr(transparent)]
#[derive(Debug, Copy, Clone)]
pub struct Vec2(f64x2);

#[repr(transparent)]
#[derive(Debug, Copy, Clone)]
pub struct UnitVec2(f64x2);

#[repr(transparent)]
#[derive(Debug, Copy, Clone)]
pub struct Transform2((f64x2, f64x2));

impl Vec2 {
    #[inline]
    pub const fn new(i: f64, j: f64) -> Self {
        Self(Simd::from_array([i, j]))
    }
    
    #[inline]
    pub const fn zero() -> Self {
        Self(Simd::from_array([0.0, 0.0]))
    }

    #[inline]
    pub const fn one() -> Self {
        Self(Simd::from_array([1.0, 1.0]))
    }
    
    #[inline]
    pub fn i(&self) -> f64 {
        self.0[0]
    }

    #[inline]
    pub fn j(&self) -> f64 {
        self.0[1]
    }

    #[inline]
    pub fn data(&self) -> f64x2 {
        self.0
    }
    
    #[inline]
    pub fn norm(&self) -> f64 {
        (self.0 * self.0).reduce_sum().sqrt()
    }
    
    #[inline]
    pub fn norm_sq(&self) -> f64 {
        (self.0 * self.0).reduce_sum()
    }
    
    #[inline]
    pub fn unit_v(&self) -> Option<UnitVec2> {
        UnitVec2::new(self.0)
    }
    
    #[inline]
    pub fn unit_v_unchecked(&self) -> UnitVec2 {
        UnitVec2(self.0)
    }
    
    #[inline]
    pub fn dot(&self, rhs: &Vec2) -> f64 {
        (self.0 * rhs.0).reduce_sum()
    }

    #[inline]
    pub fn cross(&self, rhs: &Vec2) -> f64 {
        let prod = self.0 * rhs.0.reverse();
        let diff = prod - prod.reverse();
        diff[0]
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

    pub fn vector_proj(&self, rhs: &Vec2) -> Option<Vec2> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0.0 {
            None
        } else {
            let a_dot_b_div_n_sq = self.dot(rhs) / norm_sq;
            let [r_i, r_j] = rhs.0.as_array();
            Some(Vec2::new(a_dot_b_div_n_sq * r_i, a_dot_b_div_n_sq * r_j))
        }
    }

    pub fn reject(&self, rhs: &Vec2) -> Option<Vec2> {
        if let Some(v_proj) = self.vector_proj(rhs) {
            Some(self - &v_proj)
        } else {
            None
        }
    }
    
    pub fn lerp(&self, rhs: &Vec2, t: f64) -> Vec2 {
        Vec2(Simd::splat(1.0 - t) * self.0 + Simd::splat(t) * rhs.0)
    }

    /// Rotates the vector around the origin by `th` (in radians) counterclockwise.
    ///
    /// This function applies a rotation transformation matrix onto the vector as such:
    ///
    /// $$\begin{bmatrix} x' \\\ y'\end{bmatrix} = \begin{bmatrix} cos(\theta) & -sin(\theta) \\\ sin(\theta) & cos(\theta)\end{bmatrix} \begin{bmatrix} x \\\ y\end{bmatrix} $$
    ///
    /// If you are rotating by special angles
    /// (i.e. $\frac{\pi}{6}, \frac{\pi}{4}, \frac{\pi}{3}, \frac{\pi}{2},$ etc.), consider using
    /// the given functions below of `Vec2::rot30`, `Vec2::rot45`, `Vec2::rot60`, etc. for faster
    /// speeds, better accuracy and precision, since it only uses square roots, rather than
    /// trigonometric functions.
    ///
    /// # Examples
    ///
    /// ```
    /// # use crate::vec_n::simd::vec2::Vec2;
    /// # use std::f64::consts::PI;
    /// let v = Vec2::new(1.0, 0.0);
    /// let v_rotated = v.rot(PI / 2.0);
    /// let v_rotated_control = Vec2::new(0.0, 1.0);
    /// assert!((v_rotated.i() - v_rotated_control.i()).abs() <= f64::EPSILON);
    /// assert!((v_rotated.j() - v_rotated_control.j()).abs() <= f64::EPSILON);
    /// ```
    #[inline]
    pub fn rot(&self, th: f64) -> Vec2 {
        Transform2::rot(th) * self
    }

    /// Rotates the vector around the origin by 30 degrees ($\frac{\pi}{6}$).
    #[inline]
    pub fn rot30(&self) -> Vec2 {
        Transform2::rot30() * self
    }

    /// Rotates the vector around the origin by 45 degrees ($\frac{\pi}{4}$).
    #[inline]
    pub fn rot45(&self) -> Vec2 {
        Transform2::rot60() * self
    }

    /// Rotates the vector around the origin by 60 degrees ($\frac{\pi}{3}$).
    #[inline]
    pub fn rot60(&self) -> Vec2 {
        Transform2::rot60() * self
    }

    /// Rotates the vector around the origin by 90 degrees ($\frac{\pi}{2}$).
    #[inline]
    pub fn rot90(&self) -> Vec2 {
        Transform2::rot90() * self
    }

    /// Rotates the vector around the origin by 120 degrees ($\frac{2 \pi}{3}$).
    #[inline]
    pub fn rot120(&self) -> Vec2 {
        Transform2::rot120() * self
    }

    /// Rotates the vector around the origin by 135 degrees ($\frac{3 \pi}{4}$).
    #[inline]
    pub fn rot135(&self) -> Vec2 {
        Transform2::rot135() * self
    }

    /// Rotates the vector around the origin by 150 degrees ($\frac{5 \pi}{6}$).
    #[inline]
    pub fn rot150(&self) -> Vec2 {
        Transform2::rot150() * self
    }

    /// Rotates the vector around the origin by 180 degrees ($\pi$).
    #[inline]
    pub fn rot180(&self) -> Vec2 {
        Transform2::rot180() * self
    }

    /// Rotates the vector around the origin by 210 degrees ($\frac{7 \pi}{6}$).
    #[inline]
    pub fn rot210(&self) -> Vec2 {
        Transform2::rot210() * self
    }

    /// Rotates the vector around the origin by 225 degrees ($\frac{5 \pi}{4}$).
    #[inline]
    pub fn rot225(&self) -> Vec2 {
        Transform2::rot225() * self
    }

    /// Rotates the vector around the origin by 240 degrees ($\frac{4 \pi}{3}$).
    #[inline]
    pub fn rot240(&self) -> Vec2 {
        Transform2::rot240() * self
    }

    /// Rotates the vector around the origin by 270 degrees ($\frac{3 \pi}{2}$).
    #[inline]
    pub fn rot270(&self) -> Vec2 {
        Transform2::rot270() * self
    }

    /// Rotates the vector around the origin by 300 degrees ($\frac{5 \pi}{3}$).
    #[inline]
    pub fn rot300(&self) -> Vec2 {
        Transform2::rot300() * self
    }

    /// Rotates the vector around the origin by 315 degrees ($\frac{7 \pi}{4}$).
    #[inline]
    pub fn rot315(&self) -> Vec2 {
        Transform2::rot315() * self
    }

    /// Rotates the vector around the origin by 330 degrees ($\frac{11 \pi}{6}$).
    #[inline]
    pub fn rot330(&self) -> Vec2 {
        Transform2::rot330() * self
    }

    /// Reflects the vector by a line that makes `th` (radians) with the x-axis.
    ///
    /// This function applies a reflection transformation matrix onto the vector as such:
    ///
    /// $$\begin{bmatrix} x' \\\ y'\end{bmatrix} = \begin{bmatrix} cos(2 \theta) & sin(2 \theta) \\\ sin(2 \theta) & -cos(2 \theta)\end{bmatrix} \begin{bmatrix} x \\\ y\end{bmatrix} $$
    ///
    /// If you are reflecting by the x-axis, y-axis, $y = x $, or $y = -x $, consider using the
    /// given functions below, as they are more accurate and precise due to not needing to use
    /// trigonometric functions, which has an undetermined precision. It could also be evaluated
    /// at compile-time, making it faster too.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::simd::vec2::Vec2;
    /// let v = Vec2::one();
    /// let v_reflected_x = v.reflect(0.0);
    /// let v_reflected_x_control = Vec2::new(1.0, -1.0);
    /// assert!((v_reflected_x.i() - v_reflected_x_control.i()).abs() <= f64::EPSILON);
    /// assert!((v_reflected_x.j() - v_reflected_x_control.j()).abs() <= f64::EPSILON);
    /// ```
    #[inline]
    pub fn reflect(&self, th: f64) -> Vec2 {
        Transform2::reflect(th) * self
    }

    /// Reflects the vector across the x-axis
    #[inline]
    pub fn reflect_x(&self) -> Vec2 {
        Transform2::reflect_x() * self
    }

    /// Reflects the vector across the y-axis
    #[inline]
    pub fn reflect_y(&self) -> Vec2 {
        Transform2::reflect_y() * self
    }

    /// Reflects the vector across the line $y = x$
    #[inline]
    pub fn reflect_y_x(&self) -> Vec2 {
        Transform2::reflect_y_x() * self
    }

    /// Reflects the vector across the line $y = -x$
    #[inline]
    pub fn reflect_y_neg_x(&self) -> Vec2 {
        Transform2::reflect_y_neg_x() * self
    }

    /// Dilates the vector from the x-axis by factor `a` and from the y-axis by factor `b`.
    ///
    /// The formula is:
    ///
    /// $$\begin{bmatrix}x' \\\ y'\end{bmatrix} = \begin{bmatrix} b & 0 \\\ 0 & a\end{bmatrix} \begin{bmatrix} x \\\ y\end{bmatrix} $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::simd::vec2::Vec2;
    /// let v = Vec2::one();
    ///
    /// assert_eq!(v.dilate(1.0, 2.0), Vec2::new(2.0, 1.0));
    /// assert_eq!(v.dilate(2.0, 1.0), Vec2::new(1.0, 2.0));
    /// assert_eq!(v.dilate(2.0, 2.0), Vec2::new(2.0, 2.0));
    /// ```
    #[inline]
    pub fn dilate(&self, a: f64, b: f64) -> Vec2 {
        Transform2::dilate(a, b) * self
    }

    /// Shears the vector parallel the x-axis by factor `c` and parallel the y-axis by factor `d`.
    ///
    /// The formula is:
    ///
    /// $$\begin{bmatrix}x' \\\ y'\end{bmatrix} = \begin{bmatrix} 1 & c \\\ d & 1\end{bmatrix} \begin{bmatrix} x \\\ y\end{bmatrix} $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::simd::vec2::Vec2;
    /// let v = Vec2::one();
    ///
    /// assert_eq!(v.shear(1.0, 0.0), Vec2::new(2.0, 1.0));
    /// assert_eq!(v.shear(0.0, 1.0), Vec2::new(1.0, 2.0));
    /// assert_eq!(v.shear(1.0, 1.0), Vec2::new(2.0, 2.0));
    /// ```
    #[inline]
    pub fn shear(&self, c: f64, d: f64) -> Vec2 {
        Transform2::shear(c, d) * self
    }
}

impl UnitVec2 {
    pub fn new(v: f64x2) -> Option<Self> {
        let [i, j] = v.to_array();
        if i == 0.0 && j == 0.0 {
            None
        } else {
            let inv = 1.0 / f64::sqrt(i.mul_add(i, j * j));
            Some(Self(Simd::from_array([i * inv, j * inv])))
        }
    }
    
    #[inline]
    pub const fn new_unchecked(v: f64x2) -> Self {
        Self(v)
    }

    #[inline]
    pub fn i(&self) -> f64 {
        self.0[0]
    }

    #[inline]
    pub fn j(&self) -> f64 {
        self.0[1]
    }

    #[inline]
    pub const fn unit_i() -> Self {
        Self(Simd::from_array([1.0, 0.0]))
    }

    #[inline]
    pub const fn unit_j() -> Self {
        Self(Simd::from_array([0.0, 1.0]))
    }

    #[inline]
    pub fn as_vec2(&self) -> Vec2 {
        Vec2(self.0)
    }
}

impl Transform2 {
    #[inline]
    pub const fn new(a1: f64, a2: f64, b1: f64, b2: f64) -> Self {
        Self((Simd::from_array([a1, a2]), Simd::from_array([b1, b2])))
    }

    #[inline]
    pub const fn data(&self) -> (f64x2, f64x2) {
        self.0
    }

    /// Returns a rotation matrix determined by the angle `th` makes with the x-axis (in radians).
    ///
    /// If you are rotating by a special degree, consider using the functions `Transform2::rot30`,
    /// `Transform2::rot45`, `Transform2::rot60`, etc. Since they are more precise and accurate,
    /// due to not using trigonometric functions.
    #[inline]
    pub fn rot(th: f64) -> Self {
        let cos_th = th.cos();
        let sin_th = th.sin();
        Self::new(cos_th, -sin_th, sin_th, cos_th)
    }

    /// Returns a rotation matrix which rotates the vector by 30 degrees ($\frac{\pi}{6}$)
    /// around the origin.
    #[inline]
    pub fn rot30() -> Self {
        let cos_30 = 3.0_f64.sqrt() / 2.0;
        let sin_30 = 1.0_f64 / 2.0;
        Self::new(cos_30, -sin_30, sin_30, cos_30)
    }

    /// Returns a rotation matrix which rotates the vector by 45 degrees ($\frac{\pi}{4}$)
    /// around the origin.
    #[inline]
    pub fn rot45() -> Self {
        let ang_45 = 2_f64.sqrt() / 2.0;
        Self::new(ang_45, -ang_45, ang_45, ang_45)
    }

    /// Returns a rotation matrix which rotates the vector by 60 degrees ($\frac{\pi}{3}$)
    /// around the origin.
    #[inline]
    pub fn rot60() -> Self {
        let sin_60 = 3.0_f64.sqrt() / 2.0;
        let cos_60 = 1.0_f64 / 2.0;
        Self::new(cos_60, -sin_60, sin_60, cos_60)
    }

    /// Returns a rotation matrix which rotates the vector by 90 degrees ($\frac{\pi}{2}$)
    /// around the origin.
    #[inline]
    pub const fn rot90() -> Self {
        Self::new(0.0, -1.0, 1.0, 0.0)
    }

    /// Returns a rotation matrix which rotates the vector by 120 degrees ($\frac{2 \pi}{3}$)
    /// around the origin.
    #[inline]
    pub fn rot120() -> Self {
        let sin_120 = 3.0_f64.sqrt() / 2.0;
        let cos_120 = -(1.0_f64 / 2.0);
        Self::new(cos_120, -sin_120, sin_120, cos_120)
    }

    /// Returns a rotation matrix which rotates the vector by 135 degrees ($\frac{3 \pi}{4}$)
    /// around the origin.
    #[inline]
    pub fn rot135() -> Self {
        let sin_135 = 2_f64.sqrt() / 2.0;
        let cos_135 = -(2_f64.sqrt() / 2.0);
        Self::new(cos_135, -sin_135, sin_135, cos_135)
    }

    /// Returns a rotation matrix which rotates the vector by 150 degrees ($\frac{5 \pi}{6}$)
    /// around the origin.
    #[inline]
    pub fn rot150() -> Self {
        let cos_150 = -(3.0_f64.sqrt() / 2.0);
        let sin_150 = 1.0_f64 / 2.0;
        Self::new(cos_150, -sin_150, sin_150, cos_150)
    }

    /// Returns a rotation matrix which rotates the vector by 180 degrees ($\pi$)
    /// around the origin.
    #[inline]
    pub const fn rot180() -> Self {
        Self::new(-1.0, 0.0, 0.0, -1.0)
    }

    /// Returns a rotation matrix which rotates the vector by 210 degrees ($\frac{7 \pi}{6}$)
    /// around the origin.
    #[inline]
    pub fn rot210() -> Self {
        let cos_210 = -(3.0_f64.sqrt() / 2.0);
        let sin_210 = -(1.0_f64 / 2.0);
        Self::new(cos_210, -sin_210, sin_210, cos_210)
    }

    /// Returns a rotation matrix which rotates the vector by 225 degrees ($\frac{5 \pi}{4}$)
    /// around the origin.
    #[inline]
    pub fn rot225() -> Self {
        let sin_225 = -(2_f64.sqrt() / 2.0);
        let cos_225 = -(2_f64.sqrt() / 2.0);
        Self::new(cos_225, -sin_225, sin_225, cos_225)
    }

    /// Returns a rotation matrix which rotates the vector by 240 degrees ($\frac{4 \pi}{3}$)
    /// around the origin.
    #[inline]
    pub fn rot240() -> Self {
        let sin_240 = -(3.0_f64.sqrt() / 2.0);
        let cos_240 = -(1.0_f64 / 2.0);
        Self::new(cos_240, -sin_240, sin_240, cos_240)
    }

    /// Returns a rotation matrix which rotates the vector by 270 degrees ($\frac{3 \pi}{2}$)
    /// around the origin.
    #[inline]
    pub const fn rot270() -> Self {
        Self::new(0.0, 1.0, -1.0, 0.0)
    }

    /// Returns a rotation matrix which rotates the vector by 300 degrees ($\frac{5 \pi}{3}$)
    /// around the origin.
    #[inline]
    pub fn rot300() -> Self {
        let sin_300 = -(3.0_f64.sqrt() / 2.0);
        let cos_300 = 1.0_f64 / 2.0;
        Self::new(cos_300, -sin_300, sin_300, cos_300)
    }

    /// Returns a rotation matrix which rotates the vector by 315 degrees ($\frac{7 \pi}{4}$)
    /// around the origin.
    #[inline]
    pub fn rot315() -> Self {
        let sin_315 = -(2_f64.sqrt() / 2.0);
        let cos_315 = 2_f64.sqrt() / 2.0;
        Self::new(cos_315, -sin_315, sin_315, cos_315)
    }

    /// Returns a rotation matrix which rotates the vector by 330 degrees ($\frac{11 \pi}{6}$)
    /// around the origin.
    #[inline]
    pub fn rot330() -> Self {
        let cos_330 = 3.0_f64.sqrt() / 2.0;
        let sin_330 = -(1.0_f64 / 2.0);
        Self::new(cos_330, -sin_330, sin_330, cos_330)
    }
    /// Returns a reflection matrix which reflects the vector by `th` (in radians), that is the angle
    /// that the reflection axis makes with the x-axis.
    ///
    /// If you are reflecting across the x-axis, y-axis, $y = x $, or $y = -x $, use the templated
    /// functions below, as they are compile-time evaluated.
    #[inline]
    pub fn reflect(th: f64) -> Self {
        let cos_2th = (th * 2.0).cos();
        let sin_2th = (th * 2.0).sin();
        Self::new(cos_2th, sin_2th, sin_2th, -cos_2th)
    }

    /// Returns a reflection matrix which reflects the vector across the x-axis.
    #[inline]
    pub const fn reflect_x() -> Self {
        Self::new(1.0, 0.0, 0.0, -1.0)
    }

    /// Returns a reflection matrix which reflects the vector across the y-axis.
    #[inline]
    pub const fn reflect_y() -> Self {
        Self::new(-1.0, 0.0, 0.0, 1.0)
    }

    /// Returns a reflection matrix which reflects the vector across $y = x $.
    #[inline]
    pub const fn reflect_y_x() -> Self {
        Self::new(0.0, 1.0, 1.0, 0.0)
    }

    /// Returns a reflection matrix which reflects the vector across $y = -x $.
    #[inline]
    pub const fn reflect_y_neg_x() -> Self {
        Self::new(0.0, -1.0, -1.0, 0.0)
    }

    /// Returns a dilation matrix dilating factor 'x' from the x-axis and 'y' from the y-axis.
    #[inline]
    pub const fn dilate(x: f64, y: f64) -> Self {
        Self::new(y, 0.0, 0.0, x)
    }

    /// Returns a shear matrix shearing factor 'x' from the x-axis and 'y' from the y-axis.
    #[inline]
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
        Vec2::new(value.0[0], value.0[1])
    }
}

impl From<[f64; 2]> for Vec2 {
    fn from(value: [f64; 2]) -> Self {
        Self::new(value[0], value[1])
    }
}

impl Add for Vec2 {
    type Output = Vec2;
    
    fn add(self, rhs: Self) -> Self::Output {
        Vec2::new(self.0[0] + rhs.0[0], self.0[1] + rhs.0[1])
    }
}

impl Add for &Vec2 {
    type Output = Vec2;

    fn add(self, rhs: Self) -> Self::Output {
        Vec2::new(self.0[0] + rhs.0[0], self.0[1] + rhs.0[1])
    }
}

impl Sub for Vec2 {
    type Output = Vec2;

    fn sub(self, rhs: Self) -> Self::Output {
        Vec2::new(self.0[0] - rhs.0[0], self.0[1] - rhs.0[1])
    }
}

impl Sub for &Vec2 {
    type Output = Vec2;

    fn sub(self, rhs: Self) -> Self::Output {
        Vec2::new(self.0[0] - rhs.0[0], self.0[1] - rhs.0[1])
    }
}

impl Neg for Vec2 {
    type Output = Vec2;

    fn neg(self) -> Self::Output {
        Vec2::new(-self.0[0], -self.0[1])
    }
}

impl Neg for &Vec2 {
    type Output = Vec2;

    fn neg(self) -> Self::Output {
        Vec2::new(-self.0[0], -self.0[1])
    }
}

impl Mul<Vec2> for Transform2 {
    type Output = Vec2;

    fn mul(self, rhs: Vec2) -> Self::Output {
        Vec2(Simd::from_array([
            (self.0.0 * rhs.0).reduce_sum(),
            (self.0.1 * rhs.0).reduce_sum(),
        ]))
    }
}

impl Mul<&Vec2> for Transform2 {
    type Output = Vec2;

    fn mul(self, rhs: &Vec2) -> Self::Output {
        Vec2(Simd::from_array([
            (self.0.0 * rhs.0).reduce_sum(),
            (self.0.1 * rhs.0).reduce_sum(),
        ]))
    }
}

impl Mul<&Vec2> for &Transform2 {
    type Output = Vec2;

    fn mul(self, rhs: &Vec2) -> Self::Output {
        Vec2(Simd::from_array([
            (self.0.0 * rhs.0).reduce_sum(),
            (self.0.1 * rhs.0).reduce_sum(),
        ]))
    }
}

impl Mul<f64> for Vec2 {
    type Output = Vec2;

    fn mul(self, rhs: f64) -> Self::Output {
        Vec2(Simd::splat(rhs) * self.0)
    }
}

impl Mul<f64> for &Vec2 {
    type Output = Vec2;

    fn mul(self, rhs: f64) -> Self::Output {
        Vec2(Simd::splat(rhs) * self.0)
    }
}

impl Mul<Vec2> for f64 {
    type Output = Vec2;

    fn mul(self, rhs: Vec2) -> Self::Output {
        Vec2(Simd::splat(self) * rhs.0)
    }
}

impl Mul<&Vec2> for f64 {
    type Output = Vec2;

    fn mul(self, rhs: &Vec2) -> Self::Output {
        Vec2(Simd::splat(self) * rhs.0)
    }
}

impl Mul for Transform2 {
    type Output = Transform2;

    fn mul(self, rhs: Self) -> Self::Output {
        let b0x = simd_swizzle!(rhs.0.0, [0, 0]);
        let b0y = simd_swizzle!(rhs.0.0, [1, 1]);

        let c0 = self.0.0 * b0x + self.0.1 * b0y;

        let b1x = simd_swizzle!(rhs.0.0, [0,0]);
        let b1y = simd_swizzle!(rhs.0.1, [1, 1]);

        let c1 = self.0.0 * b1x + self.0.1 * b1y;

        Transform2((c0, c1))
    }
}

impl Mul for &Transform2 {
    type Output = Transform2;

    fn mul(self, rhs: Self) -> Self::Output {
        let b0x = simd_swizzle!(rhs.0.0, [0, 0]);
        let b0y = simd_swizzle!(rhs.0.0, [1, 1]);

        let c0 = self.0.0 * b0x + self.0.1 * b0y;

        let b1x = simd_swizzle!(rhs.0.0, [0,0]);
        let b1y = simd_swizzle!(rhs.0.1, [1, 1]);

        let c1 = self.0.0 * b1x + self.0.1 * b1y;

        Transform2((c0, c1))
    }
}

impl Div<f64> for Vec2 {
    type Output = Vec2;

    fn div(self, rhs: f64) -> Self::Output {
        let inv_rhs = 1.0 / rhs;
        Vec2::new(self.0[0] * inv_rhs, self.0[1] * inv_rhs)
    }
}

impl Div<f64> for &Vec2 {
    type Output = Vec2;

    fn div(self, rhs: f64) -> Self::Output {
        let inv_rhs = 1.0 / rhs;
        Vec2::new(self.0[0] * inv_rhs, self.0[1] * inv_rhs)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        *self = Self::new(self.0[0] + rhs.0[0], self.0[1] + rhs.0[1]);
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = Self::new(self.0[0] - rhs.0[0], self.0[1] - rhs.0[1]);
    }
}

impl MulAssign<f64> for Vec2 {
    fn mul_assign(&mut self, rhs: f64) {
        *self = Self::new(self.0[0] * rhs, self.0[1] * rhs)
    }
}

impl DivAssign<f64> for Vec2 {
    fn div_assign(&mut self, rhs: f64) {
        *self = Self::new(self.0[0] / rhs, self.0[1] / rhs)
    }
}

impl PartialEq for Vec2 {
    fn eq(&self, other: &Self) -> bool {
        self.0[0] == other.0[0] && self.0[1] == other.0[1]
    }
}

impl PartialEq for UnitVec2 {
    fn eq(&self, other: &Self) -> bool {
        self.0[0] == other.0[0] && self.0[1] == other.0[1]
    }
}

impl PartialEq<Vec2> for UnitVec2 {
    fn eq(&self, other: &Vec2) -> bool {
        self.0[0] == other.0[0] && self.0[1] == other.0[1]
    }
}

impl PartialEq<UnitVec2> for Vec2 {
    fn eq(&self, other: &UnitVec2) -> bool {
        self.0[0] == other.0[0] && self.0[1] == other.0[1]
    }
}

impl Index<usize> for Transform2 {
    type Output = f64;

    fn index(&self, index: usize) -> &Self::Output {
        match index {
            0 => &self.0.0[0],
            1 => &self.0.0[1],
            2 => &self.0.1[0],
            3 => &self.0.1[1],
            _ => panic!("index out of bounds")
        }
    }
}