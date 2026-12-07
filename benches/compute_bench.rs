use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use curust_sdk::{
    is_cuda_available, ComputeBackend, CpuBackend, CudaBackend, CudaContext, LaunchConfig,
};

const BENCH_SIZES: &[usize] = &[1_024, 65_536, 1_048_576];

fn bench_cpu(c: &mut Criterion) {
    let cpu = CpuBackend::new();
    let mut group = c.benchmark_group("cpu_compute");

    for &n in BENCH_SIZES {
        let x = vec![1.25_f32; n];
        let mut y = vec![2.5_f32; n];
        group.bench_with_input(BenchmarkId::new("axpy", n), &n, |b, _| {
            b.iter(|| {
                cpu.axpy(black_box(1.5), black_box(&x), black_box(&mut y))
                    .unwrap();
            });
        });

        let mut out = vec![0.0_f32; n];
        group.bench_with_input(BenchmarkId::new("vector_add", n), &n, |b, _| {
            b.iter(|| {
                cpu.vector_add(black_box(&x), black_box(&y), black_box(&mut out))
                    .unwrap();
            });
        });
    }
    group.finish();
}

fn bench_cuda_phases(c: &mut Criterion) {
    if !is_cuda_available() {
        return;
    }

    let mut init_group = c.benchmark_group("cuda_initialization");
    init_group.bench_function("context_create_destroy", |b| {
        b.iter(|| {
            let ctx = CudaContext::new(0).unwrap();
            black_box(ctx);
        });
    });
    init_group.finish();

    let cuda = CudaBackend::new(0).expect("CUDA device 0 should initialize");
    let cfg = LaunchConfig::default();

    let mut phase_group = c.benchmark_group("cuda_separated_phases");
    for &n in BENCH_SIZES {
        let host_x = vec![1.25_f32; n];
        let mut host_y = vec![2.5_f32; n];

        cuda.with_context(|ctx| {
            let mut d_x = ctx.alloc_buffer(n)?;
            let mut d_y = ctx.alloc_buffer(n)?;

            phase_group.bench_with_input(BenchmarkId::new("h2d_transfer", n), &n, |b, _| {
                b.iter(|| {
                    ctx.copy_from_host(&mut d_x, black_box(&host_x)).unwrap();
                    ctx.synchronize().unwrap();
                });
            });

            ctx.copy_from_host(&mut d_x, &host_x)?;
            ctx.copy_from_host(&mut d_y, &host_y)?;
            ctx.synchronize()?;

            phase_group.bench_with_input(BenchmarkId::new("kernel_axpy_launch", n), &n, |b, _| {
                b.iter(|| {
                    ctx.launch_axpy(black_box(1.5), &d_x, &mut d_y, cfg)
                        .unwrap();
                });
            });

            phase_group.bench_with_input(
                BenchmarkId::new("kernel_axpy_plus_sync", n),
                &n,
                |b, _| {
                    b.iter(|| {
                        ctx.launch_axpy(black_box(1.5), &d_x, &mut d_y, cfg)
                            .unwrap();
                        ctx.synchronize().unwrap();
                    });
                },
            );

            phase_group.bench_with_input(BenchmarkId::new("d2h_transfer", n), &n, |b, _| {
                b.iter(|| {
                    ctx.copy_to_host(&d_y, black_box(&mut host_y)).unwrap();
                });
            });

            Ok(())
        })
        .unwrap();

        phase_group.bench_with_input(BenchmarkId::new("e2e_axpy", n), &n, |b, _| {
            b.iter(|| {
                cuda.axpy(black_box(1.5), black_box(&host_x), black_box(&mut host_y))
                    .unwrap();
            });
        });
    }
    phase_group.finish();
}

criterion_group!(benches, bench_cpu, bench_cuda_phases);
criterion_main!(benches);
