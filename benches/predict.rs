//! Benchmarks for the flagship pure-Rust LightGBM path.
//!
//! Run with `cargo bench --no-default-features` — nothing here touches the
//! native onnx/catboost backends, so it needs no C toolchain. The model under
//! test is the `tiny_binary.lgb` parity fixture (8 trees, 5 features), embedded
//! at compile time so the benchmark has no filesystem dependency.

use bosk::{LgbModel, Model};
use criterion::{
    black_box, criterion_group, criterion_main, BenchmarkId,
    Criterion, Throughput,
};

const MODEL: &str = include_str!("../tests/fixtures/tiny_binary.lgb");
const ROW: [f64; 5] = [0.5, -0.2, 0.7, 1.1, -0.9];

/// Cold parse of the model text — the one-time `load` cost.
fn bench_parse(c: &mut Criterion) {
    c.bench_function("parse/tiny_binary", |b| {
        b.iter(|| {
            LgbModel::parse(black_box(MODEL)).expect("parse fixture")
        });
    });
}

/// Single-row inference: the checked `Model::predict` (validates the feature
/// count) vs the infallible `predict_unchecked`, so the difference is the
/// cost of the guard.
fn bench_predict(c: &mut Criterion) {
    let model = LgbModel::parse(MODEL).expect("parse fixture");
    let mut g = c.benchmark_group("predict");
    g.bench_function("checked", |b| {
        b.iter(|| model.predict(black_box(&ROW)).expect("predict"));
    });
    g.bench_function("unchecked", |b| {
        b.iter(|| model.predict_unchecked(black_box(&ROW)));
    });
    g.finish();
}

/// Batch throughput (predictions/sec) over a flat row-major slice, across a few
/// batch sizes.
fn bench_batch(c: &mut Criterion) {
    let model = LgbModel::parse(MODEL).expect("parse fixture");
    let mut g = c.benchmark_group("predict_batch");
    for &rows in &[100_usize, 1_000, 10_000] {
        // Deterministic pseudo-varied rows (no rng dependency).
        let flat: Vec<f64> = (0..rows)
            .flat_map(|i| {
                let s = f64::from((i % 7) as u32) * 0.1;
                [ROW[0] + s, ROW[1] - s, ROW[2], ROW[3], ROW[4]]
            })
            .collect();
        g.throughput(Throughput::Elements(rows as u64));
        g.bench_with_input(
            BenchmarkId::from_parameter(rows),
            &flat,
            |b, flat| {
                b.iter(|| {
                    model
                        .predict_batch(black_box(flat), 5)
                        .expect("batch")
                });
            },
        );
    }
    g.finish();
}

criterion_group!(benches, bench_parse, bench_predict, bench_batch);
criterion_main!(benches);
