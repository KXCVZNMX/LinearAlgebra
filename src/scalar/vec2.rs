//! This module provides a 2-dimensional vector named `Vec2` and its helper structs `UnitVec2`
//! and `Transform2`.

use std::ops::{Add, AddAssign, Div, DivAssign, Index, Mul, MulAssign, Neg, Sub, SubAssign};

/// A 2-dimensional vector using double precision floating point numbers.
#[derive(Debug, Copy, Clone)]
pub struct Vec2 {
    i: f64,
    j: f64,
}

/// A 2-dimensional _unit_ vector using double precision floating point numbers.
///
/// # Invariants
///
/// This struct promises the magnitude of the vector would be $1 \pm 10^{-12}$, unless initialised
/// with `UnitVec2::new_unchecked()`.
///
/// ```
/// # use crate::vec_n::scalar::vec2::UnitVec2;
/// let uv = UnitVec2::new(13.0, 20.0).unwrap();
/// let norm = (uv.i().powi(2) + uv.j().powi(2)).sqrt(); // √(i^2 + j^2)
/// assert!((norm - 1.0).abs() <= f64::EPSILON);
/// ```
#[derive(Debug, Copy, Clone)]
pub struct UnitVec2 {
    i: f64,
    j: f64,
}

/// A 2x2 transformation matrix consisting of a 4 double precision floating
/// point numbers.
/// This is an example of a 2x2 matrix:
///
/// $$\begin{bmatrix} a & b \\\ c & d\end{bmatrix} $$

#[derive(Debug, Copy, Clone)]
pub struct Transform2(((f64, f64), (f64, f64)));

impl Vec2 {
    /// Creates a new 2-dimensional vector.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(1.0, 2.0);
    /// assert_eq!(v.i(), 1.0);
    /// assert_eq!(v.j(), 2.0);
    /// ```
    #[inline]
    pub const fn new(i: f64, j: f64) -> Self {
        Self { i, j }
    }

    /// Creates a new 2-dimensional vector of 0 magnitude.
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
    #[inline]
    pub const fn zero() -> Self {
        Self { i: 0.0, j: 0.0 }
    }

    /// Creates a new 2-dimensional vector of which both components are of magnitude 1.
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
    #[inline]
    pub const fn one() -> Self {
        Self { i: 1.0, j: 1.0 }
    }

    /// Returns the _i_-component of the vector.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(10.0, 0.0);
    /// assert_eq!(v.i(), 10.0);
    /// ```
    #[inline]
    pub const fn i(&self) -> f64 {
        self.i
    }

    /// Returns the _j_-component of the vector.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(0.0, 10.0);
    /// assert_eq!(v.j(), 10.0);
    /// ```
    #[inline]
    pub const fn j(&self) -> f64 {
        self.j
    }

    /// Returns the magnitude of the vector.
    ///
    /// The magnitude is found with:
    ///
    /// $$\|\| \vec a \|\| = \sqrt{a_i^2 + a_j^2} $$
    /// 
    /// # Example
    /// 
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(1.0, 1.0);
    /// let norm = v.norm();
    /// assert!((norm - 2.0_f64.sqrt()).abs() <= f64::EPSILON)
    /// ```
    #[inline]
    pub fn norm(&self) -> f64 {
        f64::sqrt(self.i.mul_add(self.i, self.j * self.j))
    }

    /// Returns the magnitude of the vector squared.
    ///
    /// This function should be used when comparing two vectors or other operations that does not
    /// require the actual magnitude of the vector. This is because this function can be evaluated
    /// cheaply since it does not require the square root function.
    /// function.
    ///
    /// $$\|\| \vec a \|\|^2 = a_i^2 + a_j^2 $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::new(1.0, 1.0);
    /// let norm_sq = v.norm_sq();
    /// assert!((norm_sq - 2.0_f64).abs() <= f64::EPSILON)
    /// ```
    #[inline]
    pub const fn norm_sq(&self) -> f64 {
        self.i * self.i + self.j * self.j
    }

    /// Returns an `Option<UnitVec2>` that is the unit-vector of the input vector,
    ///
    /// This function would return a `None` _if and only if_ the input vector is a _zero-vector_
    /// (where both _i_ and _j_ components are 0).
    ///
    /// The errors in the function stems from the division, as the unit vector is found by:
    ///
    /// $$\hat a = \frac{\vec a}{\|\| \vec a \|\|} $$
    ///
    /// A unit vector is a vector which has a magnitude of 1, and is in the direction of the
    /// original vector. Precision is kept with in an epsilon.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::{Vec2, UnitVec2};
    /// let v = Vec2::new(10.0, 14.0);
    /// let norm_v = v.norm();
    /// let uv = v.unit_v().unwrap();
    /// let (i, j) = (v.i() / norm_v, v.j() / norm_v); // normalised i and j magnitudes
    ///
    /// assert!((uv.i() - i).abs() <= f64::EPSILON);
    /// assert!((uv.j() - j).abs() <= f64::EPSILON);
    ///
    /// let zv = Vec2::zero();
    /// let u_zv = zv.unit_v();
    ///
    /// assert!(u_zv.is_none());
    /// ```
    #[inline]
    pub fn unit_v(&self) -> Option<UnitVec2> {
        UnitVec2::new(self.i, self.j)
    }

    /// Returns an `UnitVec2` that is the unit-vector of the input vector,
    ///
    /// A unit vector is a vector which has a magnitude of 1, and is in the direction of the
    /// original vector. Precision is kept with in an epsilon.
    ///
    /// This function, unlike `Vec::unit_v()`, does not check your inputs and enforce the rules for
    /// a standard unit vector. Use this _if and only if_ you are certain that the input values would
    /// result in a vector of unit length.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::{Vec2, UnitVec2};
    /// let v = Vec2::new(1.0, 0.0);
    /// let uv = v.unit_v_unchecked();
    /// assert_eq!(v.i(), uv.i());
    /// assert_eq!(v.j(), uv.j());
    /// ```
    #[inline]
    pub fn unit_v_unchecked(&self) -> UnitVec2 {
        UnitVec2::new_unchecked(self.i, self.j)
    }

    /// Returns the dot-product of two vectors,
    ///
    /// A dot-product is a scalar quantity, which represents how aligned two vectors are. When the
    /// two vectors are perpendicular, the dot-product of them would be 0, since it is completely
    /// unaligned; when it is pointing in the same direction, it would be positive and vice versa.
    /// The order of which dot product is applied does not matter:
    ///
    /// $$a \cdot b = b \cdot a $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v1 = Vec2::new(0.0, 1.0);
    /// let v2 = Vec2::new(1.0, 0.0);
    /// assert_eq!(v1.dot(&v2), 0.0);
    ///
    /// let v3 = Vec2::one();
    /// assert_eq!(v3.dot(&v1), 1.0);
    /// ```
    #[inline]
    pub const fn dot(&self, rhs: &Vec2) -> f64 {
        self.i * rhs.i + self.j * rhs.j
    }

    /// Returns the cross-product of two vectors.
    ///
    /// A cross product for 2D-vectors are not the same as usual ones. It is done by assuming the
    /// vectors to be a 3D-vector with a k-component of 0.
    ///
    /// The absolute value of this cross product represents the area of the parallelogram spanning
    /// the two vectors.
    ///
    /// The order of application matters, as:
    ///
    /// $$\vec a \times \vec b = -(\vec b \times \vec a) $$
    #[inline]
    pub const fn cross(&self, rhs: &Vec2) -> f64 {
        self.i * rhs.j - self.j * rhs.i
    }

    /// Returns the angle between two vectors in radians, in the range of [0, π].
    ///
    /// The function would return `None` _if and only if_ either one of the vector is a zero-vector,
    /// as it would be undefined by the formula:
    ///
    /// $$arccos(\frac{\vec a \cdot \vec b}{\|\| \vec a \|\| \ \|\| \vec b \|\|}) $$
    ///
    /// This function is derived from the property that:
    ///
    /// $$\vec a \cdot \vec b = \|\| \vec a \|\| \  \|\| \vec b \|\| \  cos(\theta) $$
    ///
    /// We can rearrange to obtain the formula above.
    ///
    /// # Example
    ///
    /// ```
    /// # use std::f64::consts::PI;
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v1 = Vec2::new(1.0, 0.0);
    /// let v2 = Vec2::one();
    /// let angle = v1.angle(&v2).unwrap();
    /// assert!((angle - PI / 4.0).abs() <= f64::EPSILON);
    ///
    /// let zv = Vec2::zero();
    /// let undefined_angle = v1.angle(&zv);
    /// assert!(undefined_angle.is_none())
    /// ```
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

    /// Returns the scalar projection of the vector onto another vector.
    ///
    /// The function would return a `None` _if and only if_ the rhs vector is a zero-vector, since
    /// it would be undefined due to the formula been:
    ///
    /// $$comp_b(\vec a) = \frac{\vec a \cdot \vec b}{\|\| \vec b \|\|} $$
    ///
    /// The scalar projection is the magnitude of which vector $\vec a $ projects onto vector
    /// $\vec b$.
    ///
    /// If the function returns zero, it means the two vectors are perpendicular; if the function
    /// returns a positive value, it means vector $\vec a $ is pointing somewhat in the direction
    /// of $\vec b $, and vice versa.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v1 = Vec2::one();
    /// let v2 = Vec2::new(2.0, 0.0);
    /// let s_proj = v1.scalar_proj(&v2).unwrap();
    /// assert!((s_proj - 1.0).abs() <= f64::EPSILON);
    ///
    /// let zv = Vec2::zero();
    /// let undefined_s_proj = v1.scalar_proj(&zv);
    /// assert!(undefined_s_proj.is_none());
    /// ```
    pub fn scalar_proj(&self, rhs: &Vec2) -> Option<f64> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0.0 {
            None
        } else {
            Some(self.dot(rhs) / norm_sq.sqrt())
        }
    }

    /// Returns the vector projection of the vector onto another vector
    ///
    /// This function would return `None` _if and only if_ the rhs vector is a zero-vector, as it
    /// would be undefined due to the formula been:
    ///
    /// $$proj_b(\vec a) = (\frac{\vec a \cdot \vec b}{\ \|\| \vec b \|\|^2}) \cdot \vec b $$
    ///
    /// The vector projection returns a vector $\vec a $ with the direction of vector $\vec b $, with
    /// the magnitude of which vector $\vec a $ projects onto vector $\vec b $
    ///
    /// A vector projection results in a new vector which is a factor of the vector it projected
    /// onto, i.e.:
    ///
    /// $$k \cdot proj_b(\vec a) = \vec b $$
    ///
    /// The vector projection could be visualised as such. Imagine component $\vec a $ as a
    /// combination of its horizontal component $\underset{\sim}{u} $ and vertical component
    /// $\underset{\sim}{w} $, where $\vec b $ is viewed as horizontal. This makes
    /// $\vec a = \underset{\sim}{u} + \underset{\sim}{w} $. Since $\underset{\sim}{u} $
    /// is parallel with $\vec b $, it means it is exactly the vector resolute (projection) of
    /// $\vec a $ onto $\vec b $.
    ///
    /// $$\vec a = \underset{\sim}{u} + \underset{\sim}{w} \.\ \  \text{where} \  \underset{\sim}{u} \cdot \underset{\sim}{w} = 0 $$
    ///
    /// $$\because \underset{\sim}{u} = proj_b(\vec a) $$
    ///
    /// $$\therefore \vec a = proj_b(\vec a) + \underset{\sim}{w} $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v1 = Vec2::one();
    /// let v2 = Vec2::new(2.0, 0.0);
    /// let v3 = Vec2::new(1.0, 0.0);
    /// let v_v1_proj_v2 = v1.vector_proj(&v2).unwrap();
    /// assert!((v_v1_proj_v2.i() - 1.0).abs() <= f64::EPSILON);
    /// assert!(v_v1_proj_v2.j().abs() <= f64::EPSILON);
    ///
    /// let zv = Vec2::zero();
    /// let undefined_v_proj = v1.vector_proj(&zv);
    /// assert!(undefined_v_proj.is_none());
    /// ```
    pub const fn vector_proj(&self, rhs: &Vec2) -> Option<Vec2> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0.0 {
            None
        } else {
            let a_dot_b_div_n_sq = self.dot(rhs) / norm_sq;
            Some(Vec2::new(a_dot_b_div_n_sq * rhs.i, a_dot_b_div_n_sq * rhs.j))
        }
    }

    /// Returns the vector rejection of the vector onto another vector.
    ///
    /// This function returns `None` _if and only if_ either two vectors are a zero-vector, as it
    /// is given by function:
    ///
    /// $$rej_b(\vec a) = \vec a - proj_b(\vec a), \  \text{where} \  proj_b(\vec a) \  \text{equals}: $$
    ///
    /// $$proj_b(\vec a) = (\frac{\vec a \cdot \vec b}{\ \|\| \vec b \|\|^2}) \cdot \vec b $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// # fn foo() {
    /// let v1 = Vec2::one();
    /// let v2 = Vec2::new(2.0, 1.0);
    /// let v_rej = v1.reject(&v2).unwrap();
    /// assert_eq!(v_rej, &v1 - &v1.vector_proj(&v2).unwrap());
    /// # }
    /// ```
    pub const fn reject(&self, rhs: &Vec2) -> Option<Vec2> {
        if let Some(v_proj) = self.vector_proj(rhs) {
            Some(self - &v_proj)
        } else {
            None
        }
    }

    /// Returns the linearly interpolated vector between `self` and another `Vec2` by a factor `t`.
    ///
    /// This function performs a linear _interpolation_ on the vector by factor `t` when
    /// $t \in [0, 1] $, and performs a linear _extrapolation_ on the vector by factor `t` when
    /// $t \notin [0, 1] $
    ///
    /// if `t` is positive, it is going in the direction of the `rhs` vector and vice versa. Other
    /// properties include:
    ///
    /// $$lerp(\vec a, \vec b, 0) = \vec a $$
    ///
    /// $$lerp(\vec a, \vec b, 1) = \vec b $$
    ///
    /// $$lerp(\vec a, \vec b, -1) = - \vec b $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let a = Vec2::zero();
    /// let b = Vec2::new(2.0, 0.0);
    /// assert_eq!(a.lerp(&b, 0.5), Vec2::new(1.0, 0.0));
    /// assert_eq!(a.lerp(&b, 0.0), a);
    /// assert_eq!(a.lerp(&b, 1.0), b);
    /// assert_eq!(a.lerp(&b, -1.0), -b);
    /// ```
    #[inline]
    pub const fn lerp(&self, rhs: &Vec2, t: f64) -> Vec2 {
        (1.0 - t) * self + t * rhs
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
    /// # use crate::vec_n::scalar::vec2::Vec2;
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
    pub const fn rot90(&self) -> Vec2 {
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
    pub const fn rot180(&self) -> Vec2 {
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
    pub const fn rot270(&self) -> Vec2 {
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
    /// # use crate::vec_n::scalar::vec2::Vec2;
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
    pub const fn reflect_x(&self) -> Vec2 {
        Transform2::reflect_x() * self
    }

    /// Reflects the vector across the y-axis
    #[inline]
    pub const fn reflect_y(&self) -> Vec2 {
        Transform2::reflect_y() * self
    }

    /// Reflects the vector across the line $y = x$
    #[inline]
    pub const fn reflect_y_x(&self) -> Vec2 {
        Transform2::reflect_y_x() * self
    }

    /// Reflects the vector across the line $y = -x$
    #[inline]
    pub const fn reflect_y_neg_x(&self) -> Vec2 {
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
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::one();
    ///
    /// assert_eq!(v.dilate(1.0, 2.0), Vec2::new(2.0, 1.0));
    /// assert_eq!(v.dilate(2.0, 1.0), Vec2::new(1.0, 2.0));
    /// assert_eq!(v.dilate(2.0, 2.0), Vec2::new(2.0, 2.0));
    /// ```
    #[inline]
    pub const fn dilate(&self, a: f64, b: f64) -> Vec2 {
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
    /// # use crate::vec_n::scalar::vec2::Vec2;
    /// let v = Vec2::one();
    ///
    /// assert_eq!(v.shear(1.0, 0.0), Vec2::new(2.0, 1.0));
    /// assert_eq!(v.shear(0.0, 1.0), Vec2::new(1.0, 2.0));
    /// assert_eq!(v.shear(1.0, 1.0), Vec2::new(2.0, 2.0));
    /// ```
    #[inline]
    pub const fn shear(&self, c: f64, d: f64) -> Vec2 {
        Transform2::shear(c, d) * self
    }
}

impl UnitVec2 {
    /// Creates a new 2-dimensional unit vector.
    ///
    /// This function returns a `None` _if and only if_ the given values are both 0, since a
    /// zero-vector does not have a unit vector.
    ///
    /// This function clamps the values of $i$ and $j$ down to form a unit vector by the formula:
    ///
    /// $$ \hat a = \frac{\vec a}{\|\| \vec a \|\|} $$
    ///
    /// If you know for certain that your values should produce a unit vector, consider using the
    /// `UnitVec2::new_unchecked()` function for possible compile time evaluations.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::{UnitVec2, Vec2};
    /// let uv = UnitVec2::new(2.0, 0.0).unwrap();
    /// assert_eq!(uv, Vec2::new(1.0, 0.0));
    /// ```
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

    /// Creates a new _unchecked_ 2-dimensional unit vector.
    ///
    /// Use this function at your own risks, as it does not check for the validity of the unit
    /// vector, and might break other functions.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::UnitVec2;
    /// let uv = UnitVec2::new_unchecked(1.0, 0.0);
    /// assert_eq!(uv.i(), 1.0);
    /// assert_eq!(uv.j(), 0.0);
    /// ```
    #[inline]
    pub const fn new_unchecked(i: f64, j: f64) -> Self {
        Self { i, j }
    }

    /// Returns the _i_-component of the vector.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::UnitVec2;
    /// let v = UnitVec2::new(10.0, 0.0).unwrap();
    /// assert_eq!(v.i(), 1.0);
    /// ```
    #[inline]
    pub const fn i(&self) -> f64 {
        self.i
    }

    /// Returns the _i_-component of the vector.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::UnitVec2;
    /// let v = UnitVec2::new(0.0, 10.0).unwrap();
    /// assert_eq!(v.j(), 1.0);
    /// ```
    #[inline]
    pub const fn j(&self) -> f64 {
        self.j
    }

    /// Creates a new unit vector $\begin{bmatrix}1 & 0\end{bmatrix}$.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::UnitVec2;
    /// let v = UnitVec2::unit_i();
    /// assert_eq!(v.i(), 1.0);
    /// ```
    #[inline]
    pub const fn unit_i() -> Self {
        Self::new_unchecked(1.0, 0.0)
    }

    /// Creates a new unit vector $\begin{bmatrix}0 & 1\end{bmatrix}$.
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::UnitVec2;
    /// let v = UnitVec2::unit_j();
    /// assert_eq!(v.j(), 1.0);
    /// ```
    #[inline]
    pub const fn unit_j() -> Self {
        Self::new_unchecked(0.0, 1.0)
    }

    /// Returns a `Vec2` that is the current `UnitVec2`.
    #[inline]
    pub const fn as_vec2(&self) -> Vec2 {
        Vec2::new(self.i, self.j)
    }
}

impl Transform2 {
    /// Creates a new 2x2 transformation matrix that looks like:
    ///
    /// $$ \begin{bmatrix} a_1 & a_2 \\\ b_1 & b_2\end{bmatrix} $$
    ///
    /// # Example
    ///
    /// ```
    /// # use crate::vec_n::scalar::vec2::Transform2;
    /// let t = Transform2::new(1.0, 0.0, 0.0, 1.0);
    /// assert_eq!(t[0], 1.0);
    /// assert_eq!(t[1], 0.0);
    /// assert_eq!(t[2], 0.0);
    /// assert_eq!(t[3], 1.0);
    /// ```
    #[inline]
    pub const fn new(a1: f64, a2: f64, b1: f64, b2: f64) -> Self {
        Self {
            0: ((a1, a2), (b1, b2)),
        }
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

impl const Mul<&Vec2> for &Transform2 {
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

impl const Mul for &Transform2 {
    type Output = Transform2;

    fn mul(self, rhs: Self) -> Self::Output {
        Transform2::new(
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

impl const Div<f64> for &Vec2 {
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

impl const PartialEq for UnitVec2 {
    fn eq(&self, other: &Self) -> bool {
        self.i == other.i && self.j == other.j
    }
}

impl const PartialEq<Vec2> for UnitVec2 {
    fn eq(&self, other: &Vec2) -> bool {
        self.i == other.i && self.j == other.j
    }
}

impl const PartialEq<UnitVec2> for Vec2 {
    fn eq(&self, other: &UnitVec2) -> bool {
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