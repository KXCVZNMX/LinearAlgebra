#[cfg(test)]
mod tests {
    use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
    use std::simd::Simd;
    use crate::simd::vec2::*;

    const EPS: f64 = f64::EPSILON;

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() <= EPS
    }

    fn vec_approx(a: &Vec2, b: &Vec2) -> bool {
        approx(a.i(), b.i()) && approx(a.j(), b.j())
    }

    // --- Constructors and accessors ---

    #[test]
    fn new_zero_one_accessors() {
        let v = Vec2::new(3.0, -4.0);
        assert!(approx(v.i(), 3.0));
        assert!(approx(v.j(), -4.0));

        let z = Vec2::zero();
        assert!(approx(z.i(), 0.0));
        assert!(approx(z.j(), 0.0));
        assert!(approx(z.norm_sq(), 0.0));

        let o = Vec2::one();
        assert!(approx(o.i(), 1.0));
        assert!(approx(o.j(), 1.0));
        assert!(approx(o.norm_sq(), 2.0));
    }

    #[test]
    fn unit_vec2_new_and_accessors() {
        // Non-zero -> Some
        let uv = UnitVec2::new(Simd::from_array([3.0, 4.0])).unwrap();
        // Length ≈ 1
        let n2 = uv.as_vec2().norm_sq();
        assert!(approx(n2, 1.0));

        // Zero -> None
        assert!(UnitVec2::new(Simd::from_array([0.0, 0.0])).is_none());

        // unit_i / unit_j
        let ui = UnitVec2::unit_i();
        assert!(approx(ui.i(), 1.0));
        assert!(approx(ui.j(), 0.0));

        let uj = UnitVec2::unit_j();
        assert!(approx(uj.i(), 0.0));
        assert!(approx(uj.j(), 1.0));
    }

    #[test]
    fn unit_vec2_unchecked() {
        let uv = UnitVec2::new_unchecked(Simd::from_array([10.0, -2.0]));
        assert!(approx(uv.i(), 10.0));
        assert!(approx(uv.j(), -2.0));

        let v: Vec2 = uv.as_vec2();
        assert!(approx(v.i(), 10.0));
        assert!(approx(v.j(), -2.0));
    }

    // --- Norms ---

    #[test]
    fn norm_and_norm_sq_basic() {
        let v = Vec2::new(3.0, 4.0);
        assert!(approx(v.norm(), 5.0));
        assert!(approx(v.norm_sq(), 25.0));

        // Consistency: norm^2 ≈ norm_sq
        let n = v.norm();
        assert!(approx(n * n, v.norm_sq()));
    }

    #[test]
    fn norm_zero_vector() {
        let z = Vec2::zero();
        assert!(approx(z.norm(), 0.0));
        assert!(approx(z.norm_sq(), 0.0));
    }

    // --- Unit vector operations ---

    #[test]
    fn unit_v_from_non_zero() {
        let v = Vec2::new(10.0, 14.0);
        let uv = v.unit_v().unwrap();
        let n = v.norm();
        let expected = Vec2::new(v.i() / n, v.j() / n);

        assert!(vec_approx(&uv.as_vec2(), &expected));

        // Norm of uv ≈ 1
        let n2 = uv.as_vec2().norm_sq();
        assert!(approx(n2, 1.0));
    }

    #[test]
    fn unit_v_from_zero_is_none() {
        let z = Vec2::zero();
        assert!(z.unit_v().is_none());
    }

    #[test]
    fn try_from_vec2_for_unit_vec2() {
        let v = Vec2::new(5.0, 0.0);
        let uv = UnitVec2::try_from(v).unwrap();
        assert!(approx(uv.as_vec2().norm(), 1.0));

        let zv = Vec2::zero();
        assert!(UnitVec2::try_from(zv).is_err());
    }

    // --- Dot and cross ---

    #[test]
    fn dot_properties() {
        let v1 = Vec2::new(1.0, 0.0);
        let v2 = Vec2::new(0.0, 1.0);
        let v3 = Vec2::one();

        // Perpendicular
        assert!(approx(v1.dot(&v2), 0.0));

        // Symmetry
        assert!(approx(v3.dot(&v1), v1.dot(&v3)));

        // v · v = ||v||^2
        assert!(approx(v3.dot(&v3), v3.norm_sq()));
    }

    #[test]
    fn cross_properties() {
        let v1 = Vec2::new(1.0, 0.0);
        let v2 = Vec2::new(0.0, 1.0);

        // Right-hand orientation
        assert!(approx(v1.cross(&v2), 1.0));
        assert!(approx(v2.cross(&v1), -1.0));

        // v × v = 0
        assert!(approx(v1.cross(&v1), 0.0));
    }

    // --- Angle ---

    #[test]
    fn angle_basic_cases() {
        let v = Vec2::new(1.0, 0.0);

        // Angle with itself ≈ 0
        let a = v.angle(&v).unwrap();
        assert!(approx(a, 0.0));

        // Opposite direction ≈ π
        let minus_v = Vec2::new(-1.0, 0.0);
        let a_opposite = v.angle(&minus_v).unwrap();
        assert!(approx(a_opposite, PI));

        // 45 degrees with (1,1)
        let d = Vec2::one();
        let a_45 = v.angle(&d).unwrap();
        assert!(approx(a_45, FRAC_PI_4));
    }

    #[test]
    fn angle_with_zero_vector_is_none() {
        let v = Vec2::new(1.0, 0.0);
        let z = Vec2::zero();

        assert!(v.angle(&z).is_none());
        assert!(z.angle(&v).is_none());
        assert!(z.angle(&z).is_none());
    }

    // --- Scalar and vector projection, rejection ---

    #[test]
    fn scalar_projection_basic() {
        let v1 = Vec2::one();
        let v2 = Vec2::new(2.0, 0.0);

        let s = v1.scalar_proj(&v2).unwrap();
        assert!(approx(s, 1.0)); // projects to (1,0), length 1
    }

    #[test]
    fn scalar_projection_zero_rhs_is_none() {
        let v = Vec2::one();
        let z = Vec2::zero();
        assert!(v.scalar_proj(&z).is_none());
    }

    #[test]
    fn vector_projection_basic() {
        let v1 = Vec2::one();
        let v2 = Vec2::new(2.0, 0.0);

        let proj = v1.vector_proj(&v2).unwrap();
        assert!(approx(proj.i(), 1.0));
        assert!(approx(proj.j(), 0.0));
    }

    #[test]
    fn vector_projection_zero_rhs_is_none() {
        let v = Vec2::one();
        let z = Vec2::zero();
        assert!(v.vector_proj(&z).is_none());
    }

    #[test]
    fn rejection_relationship() {
        let v1 = Vec2::one();
        let v2 = Vec2::new(2.0, 1.0);

        let rej = v1.reject(&v2).unwrap();
        let proj = v1.vector_proj(&v2).unwrap();
        assert_eq!(rej, &v1 - &proj);

        // Rejection is orthogonal to the projection
        assert!(approx(rej.dot(&proj), 0.0));
    }

    #[test]
    fn rejection_zero_rhs_is_none() {
        let v = Vec2::one();
        let z = Vec2::zero();
        assert!(v.reject(&z).is_none());
    }

    // --- Lerp ---

    #[test]
    fn lerp_interpolation_and_extrapolation() {
        let a = Vec2::zero();
        let b = Vec2::new(2.0, 0.0);

        assert_eq!(a.lerp(&b, 0.0), a);
        assert_eq!(a.lerp(&b, 1.0), b);
        assert_eq!(a.lerp(&b, 0.5), Vec2::new(1.0, 0.0));
        assert_eq!(a.lerp(&b, -1.0), -b);
    }

    // --- Rotation ---

    #[test]
    fn rotation_basic() {
        let v = Vec2::new(1.0, 0.0);

        let r90 = v.rot(FRAC_PI_2);
        assert!(approx(r90.i(), 0.0));
        assert!(approx(r90.j(), 1.0));

        let r180 = v.rot(PI);
        assert!(approx(r180.i(), -1.0));
        assert!(approx(r180.j(), 0.0));
    }

    #[test]
    fn rotation_special_angles() {
        let v = Vec2::new(1.0, 0.0);

        // 90, 180, 270 via special helpers
        let v90 = v.rot90();
        assert!(approx(v90.i(), 0.0));
        assert!(approx(v90.j(), 1.0));

        let v180 = v.rot180();
        assert!(approx(v180.i(), -1.0));
        assert!(approx(v180.j(), 0.0));

        let v270 = v.rot270();
        assert!(approx(v270.i(), 0.0));
        assert!(approx(v270.j(), -1.0));
    }

    // --- Reflection ---

    #[test]
    fn reflect_across_axes_and_lines() {
        let v = Vec2::new(1.0, 2.0);

        let rx = v.reflect_x();
        assert!(approx(rx.i(), 1.0));
        assert!(approx(rx.j(), -2.0));

        let ry = v.reflect_y();
        assert!(approx(ry.i(), -1.0));
        assert!(approx(ry.j(), 2.0));

        let r_yx = v.reflect_y_x();
        assert!(approx(r_yx.i(), 2.0));
        assert!(approx(r_yx.j(), 1.0));

        let r_y_neg_x = v.reflect_y_neg_x();
        assert!(approx(r_y_neg_x.i(), -2.0));
        assert!(approx(r_y_neg_x.j(), -1.0));
    }

    #[test]
    fn reflect_general_angle_zero_equivalent_to_reflect_x() {
        let v = Vec2::one();
        let r0 = v.reflect(0.0);
        let rx = v.reflect_x();

        assert!(approx(r0.i(), rx.i()));
        assert!(approx(r0.j(), rx.j()));
    }

    // --- Dilate and shear ---

    #[test]
    fn dilate_from_axes() {
        let v = Vec2::one();

        // From docs: dilate(a,b) -> [b 0; 0 a] * [1;1]
        assert_eq!(v.dilate(1.0, 2.0), Vec2::new(2.0, 1.0));
        assert_eq!(v.dilate(2.0, 1.0), Vec2::new(1.0, 2.0));
        assert_eq!(v.dilate(2.0, 2.0), Vec2::new(2.0, 2.0));
    }

    #[test]
    fn shear_from_axes() {
        let v = Vec2::one();

        // From docs: [1 c; d 1] * [1;1]
        assert_eq!(v.shear(1.0, 0.0), Vec2::new(2.0, 1.0));
        assert_eq!(v.shear(0.0, 1.0), Vec2::new(1.0, 2.0));
        assert_eq!(v.shear(1.0, 1.0), Vec2::new(2.0, 2.0));
    }

    // --- Operators and assignments ---

    #[test]
    fn add_sub_neg_mul_div() {
        let v1 = Vec2::new(1.0, 2.0);
        let v2 = Vec2::new(3.0, -4.0);

        assert_eq!(v1 + v2, Vec2::new(4.0, -2.0));
        assert_eq!(v1 - v2, Vec2::new(-2.0, 6.0));
        assert_eq!(-v1, Vec2::new(-1.0, -2.0));

        let m = v1 * 2.0;
        assert_eq!(m, Vec2::new(2.0, 4.0));

        let m2 = 2.0 * v1;
        assert_eq!(m2, Vec2::new(2.0, 4.0));

        let d = v1 / 2.0;
        assert!(vec_approx(&d, &Vec2::new(0.5, 1.0)));
    }

    #[test]
    fn add_sub_mul_div_assign() {
        let mut v = Vec2::new(1.0, 2.0);

        v += Vec2::new(3.0, 4.0);
        assert_eq!(v, Vec2::new(4.0, 6.0));

        v -= Vec2::new(1.0, 1.0);
        assert_eq!(v, Vec2::new(3.0, 5.0));

        v *= 2.0;
        assert_eq!(v, Vec2::new(6.0, 10.0));

        v /= 2.0;
        assert!(vec_approx(&v, &Vec2::new(3.0, 5.0)));
    }

    #[test]
    fn partial_eq_exact_components() {
        let v1 = Vec2::new(1.0, 2.0);
        let v2 = Vec2::new(1.0, 2.0);
        let v3 = Vec2::new(1.0, 2.0000001);

        assert_eq!(v1, v2);
        assert_ne!(v1, v3);

        let u1 = UnitVec2::new_unchecked(Simd::from_array([1.0, 0.0]));
        let u2 = UnitVec2::new_unchecked(Simd::from_array([1.0, 0.0]));
        let u3 = UnitVec2::new_unchecked(Simd::from_array([0.0, 1.0]));

        assert_eq!(u1, u2);
        assert_ne!(u1, u3);

        // Cross-type equality
        assert_eq!(u1, Vec2::new(1.0, 0.0));
        assert_eq!(Vec2::new(1.0, 0.0), u1);
    }

    // --- Transform2 basic sanity ---

    #[test]
    fn transform2_identity_behaves_like_identity() {
        let t = Transform2::new(1.0, 0.0, 0.0, 1.0);
        let v = Vec2::new(3.0, -2.0);

        let tv = t * &v;
        assert_eq!(tv, v);

        // Indexing
        assert!(approx(t[0], 1.0));
        assert!(approx(t[1], 0.0));
        assert!(approx(t[2], 0.0));
        assert!(approx(t[3], 1.0));
    }

    #[test]
    #[should_panic]
    fn transform2_index_out_of_range_panics() {
        let t = Transform2::new(1.0, 0.0, 0.0, 1.0);
        let _ = t[5]; // should panic
    }
}