use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};
use curust_sdk::{
    is_cuda_available, ComputeBackend, CpuBackend, CudaBackend, CudaContext, CudaStream,
    HostTensor, LaunchConfig, PinnedBuffer,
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

fn bench_cpu_typed_and_strided(c: &mut Criterion) {
    let cpu = CpuBackend::new();
    let mut typed_group = c.benchmark_group("cpu_typed_compute");

    for &n in &[1_024usize, 65_536] {
        let x_f64 = vec![1.25_f64; n];
        let mut y_f64 = vec![2.5_f64; n];
        typed_group.bench_with_input(BenchmarkId::new("axpy_f64", n), &n, |b, _| {
            b.iter(|| {
                cpu.axpy_typed(black_box(1.5_f64), black_box(&x_f64), black_box(&mut y_f64))
                    .unwrap();
            });
        });

        let x_i32 = vec![3_i32; n];
        let mut y_i32 = vec![7_i32; n];
        typed_group.bench_with_input(BenchmarkId::new("axpy_i32", n), &n, |b, _| {
            b.iter(|| {
                cpu.axpy_typed(black_box(5_i32), black_box(&x_i32), black_box(&mut y_i32))
                    .unwrap();
            });
        });

        let x_i64 = vec![3_i64; n];
        let mut y_i64 = vec![7_i64; n];
        typed_group.bench_with_input(BenchmarkId::new("axpy_i64", n), &n, |b, _| {
            b.iter(|| {
                cpu.axpy_typed(black_box(5_i64), black_box(&x_i64), black_box(&mut y_i64))
                    .unwrap();
            });
        });
    }
    typed_group.finish();

    let mut strided_group = c.benchmark_group("cpu_strided_tensor");
    let a = HostTensor::from_vec(
        (0..256 * 256).map(|i| (i % 97) as f32).collect(),
        vec![256, 256],
    )
    .unwrap();
    let b_t = HostTensor::from_vec(
        (0..256 * 256).map(|i| (i % 53) as f32).collect(),
        vec![256, 256],
    )
    .unwrap();
    let mut out = HostTensor::<f32>::zeros(vec![256, 256]).unwrap();
    let a_t = a.view().transpose(0, 1).unwrap();
    strided_group.bench_function("tensor_add_transposed_256x256_f32", |b| {
        b.iter(|| {
            cpu.tensor_add(
                black_box(&a_t),
                black_box(&b_t.view()),
                black_box(&mut out.view_mut()),
            )
            .unwrap();
        });
    });
    strided_group.finish();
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

    let mut async_group = c.benchmark_group("cuda_async_pinned");
    for &n in BENCH_SIZES {
        let host_data = vec![1.25_f32; n];
        let mut host_out = vec![0.0_f32; n];
        let mut stream = CudaStream::new(0).expect("CUDA stream");
        let pin_x = PinnedBuffer::from_slice(&host_data).expect("pinned x");
        let mut pin_y_slot = Some(PinnedBuffer::from_slice(&host_data).expect("pinned y"));
        let mut d_x_slot = Some(curust_sdk::DeviceBuffer::<f32>::new_on_device(0, n).expect("d_x"));
        let mut d_y_slot = Some(curust_sdk::DeviceBuffer::<f32>::new_on_device(0, n).expect("d_y"));

        // Upload x once via async pinned transfer.
        let (pin_x_back, d_x) = stream
            .copy_h2d_async(pin_x, d_x_slot.take().unwrap())
            .unwrap()
            .wait()
            .unwrap();
        let _ = pin_x_back;
        d_x_slot = Some(d_x);
        let d_x_ref = d_x_slot.as_ref().unwrap();

        async_group.bench_with_input(
            BenchmarkId::new("pinned_h2d_axpy_d2h_synced", n),
            &n,
            |b, _| {
                b.iter(|| {
                    let py = pin_y_slot.take().unwrap();
                    let dy = d_y_slot.take().unwrap();
                    let (py, mut dy) = stream.copy_h2d_async(py, dy).unwrap().wait().unwrap();
                    stream
                        .launch_axpy_typed(black_box(1.5_f32), d_x_ref, &mut dy, n, cfg)
                        .unwrap();
                    let (py, dy) = stream.copy_d2h_async(dy, py).unwrap().wait().unwrap();
                    pin_y_slot = Some(py);
                    d_y_slot = Some(dy);
                });
            },
        );

        async_group.bench_with_input(BenchmarkId::new("pooled_e2e_axpy", n), &n, |b, _| {
            b.iter(|| {
                cuda.axpy(
                    black_box(1.5),
                    black_box(&host_data),
                    black_box(&mut host_out),
                )
                .unwrap();
            });
        });
    }
    async_group.finish();
}

criterion_group!(
    benches,
    bench_cpu,
    bench_cpu_typed_and_strided,
    bench_cuda_phases
);
criterion_main!(benches);
