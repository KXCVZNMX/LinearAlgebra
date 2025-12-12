use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

pub struct Vec2 {
    i: f32,
    j: f32,
}

pub struct UnitVec2 {
    i: f32,
    j: f32,
}

pub struct Transform2(((f32, f32), (f32, f32)));

impl Vec2 {
    pub const fn new(i: f32, j: f32) -> Self {
        Self { i, j }
    }

    pub const fn zero() -> Self {
        Self { i: 0f32, j: 0f32 }
    }

    pub const fn one() -> Self {
        Self { i: 1f32, j: 1f32 }
    }

    pub const fn i(&self) -> f32 {
        self.i
    }

    pub const fn j(&self) -> f32 {
        self.j
    }

    pub fn norm(&self) -> f32 {
        f32::sqrt(self.i.mul_add(self.i, self.j * self.j))
    }

    pub const fn norm_sq(&self) -> f32 {
        self.i * self.i + self.j * self.j
    }

    pub fn unit_v(&self) -> Option<UnitVec2> {
        UnitVec2::new(self.i, self.j)
    }

    pub const fn dot(&self, rhs: &Vec2) -> f32 {
        self.i * rhs.i + self.j * rhs.j
    }

    pub const fn cross(&self, rhs: &Vec2) -> f32 {
        self.i * rhs.j - self.j * rhs.i
    }

    pub fn angle(&self, rhs: &Vec2) -> Option<f32> {
        let denom_sq = self.norm_sq() * rhs.norm_sq();
        if denom_sq == 0f32 {
            None
        } else {
            Some(f32::acos(
                (self.dot(rhs) / denom_sq.sqrt()).clamp(-1f32, 1f32),
            ))
        }
    }

    pub fn scalar_proj(&self, rhs: &Vec2) -> Option<f32> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0f32 {
            None
        } else {
            Some(self.dot(rhs) / norm_sq.sqrt())
        }
    }

    pub const fn vector_proj(&self, rhs: &Vec2) -> Option<Vec2> {
        let norm_sq = rhs.norm_sq();
        if norm_sq == 0f32 {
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

    pub const fn lerp(&self, rhs: &Vec2, t: f32) -> Vec2 {
        (1f32 - t) * self + t * rhs
    }

    pub fn rot(&self, th: &f32) -> Vec2 {
        Transform2::rot(th) * self
    }

    pub fn reflect(&self, th: &f32) -> Vec2 {
        Transform2::reflect(th) * self
    }

    pub fn reflect_x(&self) -> Vec2 {
        Transform2::reflect_x() * self
    }

    pub fn reflect_y(&self) -> Vec2 {
        Transform2::reflect_y() * self
    }

    pub fn reflect_y_x(&self) -> Vec2 {
        Transform2::reflect_y_x() * self
    }

    pub fn reflect_y_neg_x(&self) -> Vec2 {
        Transform2::reflect_y_neg_x() * self
    }
}

impl UnitVec2 {
    pub fn new(i: f32, j: f32) -> Option<Self> {
        let norm = f32::sqrt(i.mul_add(i, j * j));
        if (i == 0f32 && j == 0f32) || norm < 1f32 {
            None
        } else {
            let inv = 1f32 / norm;
            Some(Self {
                i: i * inv,
                j: j * inv,
            })
        }
    }

    pub const fn i(&self) -> f32 {
        self.i
    }

    pub const fn j(&self) -> f32 {
        self.j
    }

    pub const fn new_unchecked(i: f32, j: f32) -> Self {
        Self { i, j }
    }

    pub const fn unit_i() -> Self {
        Self::new_unchecked(1f32, 0f32)
    }

    pub const fn unit_j() -> Self {
        Self::new_unchecked(0f32, 1f32)
    }

    pub const fn as_vec2(&self) -> Vec2 {
        Vec2::new(self.i, self.j)
    }
}

impl Transform2 {
    pub const fn new(a1: f32, a2: f32, b1: f32, b2: f32) -> Self {
        Self {
            0: ((a1, a2), (b1, b2)),
        }
    }

    pub fn rot(th: &f32) -> Self {
        let cos_th = th.cos();
        let sin_th = th.sin();
        Self::new(cos_th, -sin_th, sin_th, cos_th)
    }

    pub fn reflect(th: &f32) -> Self {
        let cos_2th = (th * 2f32).cos();
        let sin_2th = (th * 2f32).sin();
        Self::new(cos_2th, sin_2th, sin_2th, -cos_2th)
    }

    pub const fn reflect_x() -> Self {
        Self::new(1f32, 0f32, 0f32, -1f32)
    }

    pub const fn reflect_y() -> Self {
        Self::new(-1f32, 0f32, 0f32, 1f32)
    }

    pub const fn reflect_y_x() -> Self {
        Self::new(0f32, 1f32, 1f32, 0f32)
    }

    pub const fn reflect_y_neg_x() -> Self {
        Self::new(0f32, -1f32, -1f32, 0f32)
    }

    pub const fn dilate(x: f32, y: f32) -> Self {
        Self::new(y, 0f32, 0f32, x)
    }

    pub const fn shear(x: f32, y: f32) -> Self {
        Self::new(1f32, x, y, 1f32)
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

impl From<[f32; 2]> for Vec2 {
    fn from(value: [f32; 2]) -> Self {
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

impl const Mul<f32> for Vec2 {
    type Output = Vec2;

    fn mul(self, rhs: f32) -> Self::Output {
        Vec2::new(self.i * rhs, self.j * rhs)
    }
}

impl const Mul<Vec2> for f32 {
    type Output = Vec2;

    fn mul(self, rhs: Vec2) -> Self::Output {
        Vec2::new(self * rhs.i, self * rhs.j)
    }
}

impl const Mul<&Vec2> for f32 {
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

impl const Div<f32> for Vec2 {
    type Output = Vec2;

    fn div(self, rhs: f32) -> Self::Output {
        let inv_rhs = 1f32 / rhs;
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

impl const MulAssign<f32> for Vec2 {
    fn mul_assign(&mut self, rhs: f32) {
        *self = Self::new(self.i * rhs, self.j * rhs)
    }
}

impl const DivAssign<f32> for Vec2 {
    fn div_assign(&mut self, rhs: f32) {
        *self = Self::new(self.i / rhs, self.j / rhs)
    }
}
