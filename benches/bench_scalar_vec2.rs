use criterion::{criterion_group, criterion_main, Criterion};
use std::hint::black_box;
use rand::Rng;
use vec_n::scalar::vec2::*;

fn bench_vec2_construction(c: &mut Criterion) {
    let mut rng = rand::rng();

    c.bench_function("Vec2::new", |b| {
        b.iter(|| Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0)))
    });

    c.bench_function("Vec2::zero", |b| {
        b.iter(|| Vec2::zero())
    });

    c.bench_function("Vec2::one", |b| {
        b.iter(|| Vec2::one())
    });
}

fn bench_vec2_properties(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v1 = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));
    let v2 = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));

    c.bench_function("Vec2::norm", |b| {
        b.iter(|| black_box(&v1).norm())
    });

    c.bench_function("Vec2::norm_sq", |b| {
        b.iter(|| black_box(&v1).norm_sq())
    });

    c.bench_function("Vec2::dot", |b| {
        b.iter(|| black_box(&v1).dot(black_box(&v2)))
    });

    c.bench_function("Vec2::cross", |b| {
        b.iter(|| black_box(&v1).cross(black_box(&v2)))
    });

    c.bench_function("Vec2::angle", |b| {
        b.iter(|| black_box(&v1).angle(black_box(&v2)))
    });
}

fn bench_vec2_unit_conversion(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));

    c.bench_function("Vec2::unit_v (success)", |b| {
        b.iter(|| black_box(&v).unit_v())
    });

    c.bench_function("Vec2::unit_v_unchecked", |b| {
        b.iter(|| black_box(&v).unit_v_unchecked())
    });

    let zero_vec = Vec2::zero();
    c.bench_function("Vec2::unit_v (zero vector)", |b| {
        b.iter(|| black_box(&zero_vec).unit_v())
    });
}

fn bench_vec2_projections(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v1 = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));
    let v2 = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));

    c.bench_function("Vec2::scalar_proj", |b| {
        b.iter(|| black_box(&v1).scalar_proj(black_box(&v2)))
    });

    c.bench_function("Vec2::vector_proj", |b| {
        b.iter(|| black_box(&v1).vector_proj(black_box(&v2)))
    });

    c.bench_function("Vec2::reject", |b| {
        b.iter(|| black_box(&v1).reject(black_box(&v2)))
    });
}

fn bench_vec2_operations(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v1 = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));
    let v2 = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));
    let scalar = rng.random_range(-10.0..10.0);
    let t = rng.random_range(0.0..1.0);

    c.bench_function("Vec2 addition", |b| {
        b.iter(|| black_box(&v1) + black_box(&v2))
    });

    c.bench_function("Vec2 subtraction", |b| {
        b.iter(|| black_box(&v1) - black_box(&v2))
    });

    c.bench_function("Vec2 scalar multiplication", |b| {
        b.iter(|| black_box(scalar) * black_box(&v1))
    });

    c.bench_function("Vec2 scalar division", |b| {
        b.iter(|| black_box(&v1) / black_box(scalar.max(0.1)))
    });

    c.bench_function("Vec2 negation", |b| {
        b.iter(|| -black_box(&v1))
    });

    c.bench_function("Vec2::lerp", |b| {
        b.iter(|| black_box(&v1).lerp(black_box(&v2), black_box(t)))
    });
}

fn bench_vec2_transformations(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));
    let angle = rng.random_range(0.0..std::f64::consts::PI * 2.0);

    c.bench_function("Vec2::rot (generic)", |b| {
        b.iter(|| black_box(&v).rot(black_box(angle)))
    });

    c.bench_function("Vec2::rot90", |b| {
        b.iter(|| black_box(&v).rot90())
    });

    c.bench_function("Vec2::rot180", |b| {
        b.iter(|| black_box(&v).rot180())
    });

    c.bench_function("Vec2::rot270", |b| {
        b.iter(|| black_box(&v).rot270())
    });

    c.bench_function("Vec2::rot45", |b| {
        b.iter(|| black_box(&v).rot45())
    });

    c.bench_function("Vec2::reflect (generic)", |b| {
        b.iter(|| black_box(&v).reflect(black_box(angle)))
    });

    c.bench_function("Vec2::reflect_x", |b| {
        b.iter(|| black_box(&v).reflect_x())
    });

    c.bench_function("Vec2::reflect_y", |b| {
        b.iter(|| black_box(&v).reflect_y())
    });

    c.bench_function("Vec2::dilate", |b| {
        b.iter(|| black_box(&v).dilate(black_box(2.0), black_box(3.0)))
    });

    c.bench_function("Vec2::shear", |b| {
        b.iter(|| black_box(&v).shear(black_box(0.5), black_box(0.3)))
    });
}

fn bench_unit_vec2_operations(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));

    c.bench_function("UnitVec2::new", |b| {
        b.iter(|| UnitVec2::new(v.i(), v.j()))
    });

    let unit_v = v.unit_v().unwrap();

    c.bench_function("UnitVec2::as_vec2", |b| {
        b.iter(|| black_box(&unit_v).as_vec2())
    });

    c.bench_function("UnitVec2::unit_i", |b| {
        b.iter(|| UnitVec2::unit_i())
    });

    c.bench_function("UnitVec2::unit_j", |b| {
        b.iter(|| UnitVec2::unit_j())
    });
}

fn bench_transform2_operations(c: &mut Criterion) {
    let mut rng = rand::rng();
    let v = Vec2::new(rng.random_range(-100.0..100.0), rng.random_range(-100.0..100.0));

    c.bench_function("Transform2::new", |b| {
        b.iter(|| Transform2::new(1.0, 2.0, 3.0, 4.0))
    });

    let angle = rng.random_range(0.0..std::f64::consts::PI * 2.0);

    c.bench_function("Transform2::rot (generic)", |b| {
        b.iter(|| Transform2::rot(black_box(angle)))
    });

    c.bench_function("Transform2::rot45", |b| {
        b.iter(|| Transform2::rot45())
    });

    c.bench_function("Transform2::rot90", |b| {
        b.iter(|| Transform2::rot90())
    });

    let t1 = Transform2::new(1.0, 2.0, 3.0, 4.0);
    let t2 = Transform2::new(5.0, 6.0, 7.0, 8.0);

    c.bench_function("Transform2 * Transform2", |b| {
        b.iter(|| black_box(&t1) * black_box(&t2))
    });

    c.bench_function("Transform2 * Vec2", |b| {
        b.iter(|| black_box(&t1) * black_box(&v))
    });

    c.bench_function("Transform2::reflect_x", |b| {
        b.iter(|| Transform2::reflect_x())
    });

    c.bench_function("Transform2::dilate", |b| {
        b.iter(|| Transform2::dilate(2.0, 3.0))
    });

    c.bench_function("Transform2::shear", |b| {
        b.iter(|| Transform2::shear(0.5, 0.3))
    });
}

fn bench_comprehensive_scenario(c: &mut Criterion) {
    let mut rng = rand::rng();

    c.bench_function("Complete transformation chain", |b| {
        b.iter(|| {
            // Create a random vector
            let v = Vec2::new(
                rng.random_range(-100.0..100.0),
                rng.random_range(-100.0..100.0),
            );

            // Normalize it
            let unit_v = v.unit_v().unwrap_or_else(|| UnitVec2::unit_i());

            // Convert back to Vec2
            let v2 = unit_v.as_vec2();

            // Apply several transformations
            let rotated = v2.rot45();
            let reflected = rotated.reflect_y_x();
            let dilated = reflected.dilate(2.0, 0.5);
            let sheared = dilated.shear(0.2, 0.1);

            // Project onto another vector
            let proj = sheared.vector_proj(&Vec2::new(1.0, 2.0));

            // Calculate final magnitude
            let result = proj.map(|p| p.norm()).unwrap_or(0.0);
            black_box(result)
        })
    });
}

criterion_group!(
    name = bench_scalar_vec2;
    config = Criterion::default()
        .sample_size(1000)
        .warm_up_time(std::time::Duration::from_millis(500))
        .measurement_time(std::time::Duration::from_secs(2));
    targets = 
        bench_vec2_construction,
        bench_vec2_properties,
        bench_vec2_unit_conversion,
        bench_vec2_projections,
        bench_vec2_operations,
        bench_vec2_transformations,
        bench_unit_vec2_operations,
        bench_transform2_operations,
        bench_comprehensive_scenario
);

criterion_main!(bench_scalar_vec2);