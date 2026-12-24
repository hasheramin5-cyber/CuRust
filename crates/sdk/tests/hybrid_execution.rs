use curust_core::{check_cuda_test_requirement, is_env_flag_truthy, CudaTestRequirement};
use curust_sdk::{
    device_count, is_cuda_available, BackendKind, BackendPreference, CuRustError, CudaBackend,
    CudaContext, Executor, ExecutorConfig, LaunchConfig,
};

fn require_or_skip_cuda(test_name: &str) -> bool {
    let require_cuda = std::env::var("CURUST_REQUIRE_CUDA")
        .map(|v| is_env_flag_truthy(&v))
        .unwrap_or(false);
    match check_cuda_test_requirement(is_cuda_available(), require_cuda, test_name) {
        Ok(CudaTestRequirement::Run) => true,
        Ok(CudaTestRequirement::Skip) => {
            eprintln!(
                "SKIPPED [{test_name}]: no CUDA device available (set CURUST_REQUIRE_CUDA=1 to fail instead of skip)"
            );
            false
        }
        Err(err) => panic!("{err}"),
    }
}

#[test]
fn hybrid_auto_dispatch_executes_axpy_and_vector_add() {
    let exec =
        Executor::new(BackendPreference::Auto).expect("Auto executor should always initialize");
    let expected_kind = if is_cuda_available() {
        BackendKind::Cuda
    } else {
        BackendKind::Cpu
    };
    assert_eq!(exec.active_backend(), expected_kind);

    let a = vec![1.5_f32; 1024];
    let b = vec![2.5_f32; 1024];
    let mut out = vec![0.0_f32; 1024];
    exec.vector_add(&a, &b, &mut out).unwrap();
    assert!(out.iter().all(|&v| (v - 4.0).abs() < 1e-6));

    let mut y = vec![1.0_f32; 1024];
    exec.axpy(3.0, &a, &mut y).unwrap();
    assert!(y.iter().all(|&v| (v - 5.5).abs() < 1e-6));
}

#[test]
fn validation_rejects_mismatched_lengths_and_bad_launch_config() {
    let exec = Executor::new(BackendPreference::Cpu).unwrap();
    let mut y = [0.0_f32; 2];
    assert_eq!(
        exec.axpy(1.0, &[1.0, 2.0, 3.0], &mut y),
        Err(CuRustError::LengthMismatch {
            expected: 3,
            actual: 2
        })
    );

    let bad_cfg = ExecutorConfig {
        preference: BackendPreference::Cuda,
        device_id: 0,
        launch_config: LaunchConfig {
            block_size: 4096,
            grid_size: 0,
        },
    };
    let res = Executor::with_config(bad_cfg);
    assert!(res.is_err());

    let bad_grid_cfg = ExecutorConfig {
        preference: BackendPreference::Cuda,
        device_id: 0,
        launch_config: LaunchConfig {
            block_size: 256,
            grid_size: u32::MAX,
        },
    };
    assert!(Executor::with_config(bad_grid_cfg).is_err());
}

#[test]
fn repeated_resource_lifecycle_completes_cleanly() {
    for _ in 0..8 {
        let exec = Executor::new(BackendPreference::Auto).unwrap();
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let mut y = [5.0_f32, 6.0, 7.0, 8.0];
        exec.axpy(0.5, &x, &mut y).unwrap();
        assert_eq!(y, [5.5, 7.0, 8.5, 10.0]);
    }

    if !require_or_skip_cuda("repeated_resource_lifecycle_completes_cleanly") {
        return;
    }

    for _ in 0..4 {
        let cuda = CudaBackend::new(0).expect("CUDA device 0 should initialize");
        cuda.with_context(|ctx| {
            let mut buf = ctx.alloc_buffer(512)?;
            let host_in = vec![3.0_f32; 512];
            let mut host_out = vec![0.0_f32; 512];
            ctx.copy_from_host(&mut buf, &host_in)?;
            ctx.copy_to_host(&buf, &mut host_out)?;
            assert_eq!(host_in, host_out);
            Ok(())
        })
        .unwrap();
    }
}

#[test]
fn copy_from_host_is_safe_with_immediate_mutation_and_drop() {
    if !require_or_skip_cuda("copy_from_host_is_safe_with_immediate_mutation_and_drop") {
        return;
    }

    let cuda = CudaBackend::new(0).expect("CUDA device 0 should initialize");
    cuda.with_context(|ctx| {
        let n = 1024;
        let mut buf = ctx.alloc_buffer(n)?;
        let expected: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
        {
            let mut temp = expected.clone();
            ctx.copy_from_host(&mut buf, &temp)?;
            temp.fill(-999.0);
        }
        let mut out = vec![0.0_f32; n];
        ctx.copy_to_host(&buf, &mut out)?;
        assert_eq!(out, expected);
        Ok(())
    })
    .unwrap();
}

#[test]
fn cross_device_buffer_mismatch_is_rejected() {
    if !require_or_skip_cuda("cross_device_buffer_mismatch_is_rejected") {
        return;
    }
    let count = device_count().unwrap_or(0);
    if count < 2 {
        eprintln!(
            "SKIPPED [cross_device_buffer_mismatch_is_rejected]: requires at least 2 CUDA devices (found {count})"
        );
        return;
    }

    let mut ctx0 = CudaContext::new(0).expect("device 0 context");
    let mut ctx1 = CudaContext::new(1).expect("device 1 context");
    let mut buf1 = ctx1.alloc_buffer(64).expect("device 1 buffer");
    let host = vec![1.0_f32; 64];
    assert!(matches!(
        ctx0.copy_from_host(&mut buf1, &host),
        Err(CuRustError::InvalidInput(_))
    ));
}

#[test]
fn dtype_and_custom_pod_layout_validation_works() {
    use curust_sdk::{
        as_device_bytes, as_device_bytes_mut, assert_device_layout, validate_kernel_dtype,
        validate_type_layout_ffi, DType, FieldLayout, TypeLayout,
    };

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Particle {
        x: f32,
        y: f32,
        mass: f64,
        id: i64,
    }

    assert_device_layout!(
        Particle,
        size = 24,
        align = 8,
        fields = [
            x: f32 => 0,
            y: f32 => 4,
            mass: f64 => 8,
            id: i64 => 16,
        ]
    );

    let layout = TypeLayout::for_custom_with_fields::<Particle>(vec![
        FieldLayout {
            dtype: DType::F32.as_raw(),
            offset: 0,
            size: 4,
            align: 4,
        },
        FieldLayout {
            dtype: DType::F32.as_raw(),
            offset: 4,
            size: 4,
            align: 4,
        },
        FieldLayout {
            dtype: DType::F64.as_raw(),
            offset: 8,
            size: 8,
            align: 8,
        },
        FieldLayout {
            dtype: DType::I64.as_raw(),
            offset: 16,
            size: 8,
            align: 8,
        },
    ])
    .unwrap();

    assert!(validate_type_layout_ffi(&layout).is_ok());
    assert!(matches!(
        validate_kernel_dtype(layout.dtype),
        Err(CuRustError::Unsupported(_))
    ));

    let src = [Particle {
        x: 1.0,
        y: -2.0,
        mass: 3.5,
        id: 42,
    }];
    let mut dst = [Particle {
        x: 0.0,
        y: 0.0,
        mass: 0.0,
        id: 0,
    }];
    as_device_bytes_mut(&mut dst).copy_from_slice(as_device_bytes(&src));
    assert_eq!(dst, src);
}

#[test]
fn typed_buffers_pinned_streams_and_events_lifecycle() {
    use curust_sdk::{CudaEvent, CudaStream, DType, PinnedBuffer};

    if !require_or_skip_cuda("typed_buffers_pinned_streams_and_events_lifecycle") {
        return;
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    struct Pair {
        a: i32,
        b: i32,
    }

    let mut ctx = CudaContext::new(0).expect("device 0 context");

    // Typed f64 round-trip
    let mut d_f64 = ctx.alloc_typed::<f64>(16).unwrap();
    assert_eq!(d_f64.dtype(), DType::F64);
    assert_eq!(d_f64.byte_len(), 16 * 8);
    let src_f64: Vec<f64> = (0..16).map(|i| i as f64 * 1.25).collect();
    let mut dst_f64 = vec![0.0_f64; 16];
    ctx.copy_from_host_typed(&mut d_f64, &src_f64).unwrap();
    ctx.copy_to_host_typed(&d_f64, &mut dst_f64).unwrap();
    assert_eq!(dst_f64, src_f64);

    // Typed custom Pod struct round-trip
    let mut d_pair = ctx.alloc_typed::<Pair>(4).unwrap();
    assert_eq!(d_pair.dtype(), DType::Custom);
    let src_pair = [Pair { a: 1, b: -2 }; 4];
    let mut dst_pair = [Pair { a: 0, b: 0 }; 4];
    ctx.copy_from_host_typed(&mut d_pair, &src_pair).unwrap();
    ctx.copy_to_host_typed(&d_pair, &mut dst_pair).unwrap();
    assert_eq!(dst_pair, src_pair);

    // Zero-initialized pinned buffer
    let mut pin = PinnedBuffer::<f32>::new(32).unwrap();
    assert!(pin.as_slice().iter().all(|&v| v == 0.0));
    pin.as_mut_slice()[0] = 42.5;
    assert_eq!(pin.as_slice()[0], 42.5);

    // Stream and event ordering + timing
    let mut s1 = CudaStream::new(0).unwrap();
    let mut s2 = CudaStream::new(0).unwrap();
    let mut start = CudaEvent::new(0, true).unwrap();
    let mut end = CudaEvent::new(0, true).unwrap();
    start.record(&mut s1).unwrap();
    s2.wait_event(&start).unwrap();
    end.record(&mut s1).unwrap();
    end.synchronize().unwrap();
    s2.synchronize().unwrap();
    assert!(end.is_ready().unwrap());
    assert!(s1.is_ready().unwrap());
    assert!(start.elapsed_ms(&end).unwrap() >= 0.0);
}

#[test]
fn async_pinned_ownership_transfer_roundtrip() {
    use curust_sdk::{CudaStream, PinnedBuffer, TransferDirection};

    if !require_or_skip_cuda("async_pinned_ownership_transfer_roundtrip") {
        return;
    }

    let mut ctx = CudaContext::new(0).expect("device 0 context");
    let mut stream = CudaStream::new(0).expect("stream");

    // f32 H2D -> D2H round-trip via PendingTransfer::wait()
    let data: Vec<f32> = (0..128).map(|i| i as f32 * 0.5 - 3.0).collect();
    let host_in = PinnedBuffer::from_slice(&data).unwrap();
    let dev = ctx.alloc_typed::<f32>(data.len()).unwrap();
    let p_h2d = stream.copy_h2d_async(host_in, dev).unwrap();
    assert_eq!(p_h2d.direction(), TransferDirection::HostToDevice);
    let (mut host_buf, dev_buf) = p_h2d.wait().unwrap();
    host_buf.fill(0.0);

    let p_d2h = stream.copy_d2h_async(dev_buf, host_buf).unwrap();
    assert_eq!(p_d2h.direction(), TransferDirection::DeviceToHost);
    let (host_out, dev_out) = p_d2h.wait().unwrap();
    assert_eq!(host_out.as_slice(), data.as_slice());

    // Early Drop path must synchronize cleanly without error/crash.
    let p_drop = stream.copy_h2d_async(host_out, dev_out).unwrap();
    drop(p_drop);

    // Mismatched length returns TransferError with intact buffers.
    let short_host = PinnedBuffer::<f32>::new(4).unwrap();
    let long_dev = ctx.alloc_typed::<f32>(8).unwrap();
    let err = match stream.copy_h2d_async(short_host, long_dev) {
        Ok(_) => panic!("expected length mismatch TransferError"),
        Err(e) => e,
    };
    let (cu_err, recovered_h, recovered_d) = err.into_parts();
    assert!(matches!(cu_err, CuRustError::LengthMismatch { .. }));
    assert_eq!(recovered_h.len(), 4);
    assert_eq!(recovered_d.len(), 8);
}

#[test]
fn concurrent_stream_pool_and_event_handoff() {
    use curust_sdk::{ComputeBackend, StreamPoolConfig};
    use std::sync::Arc;
    use std::thread;
    use std::time::Instant;

    if !require_or_skip_cuda("concurrent_stream_pool_and_event_handoff") {
        return;
    }

    let backend = Arc::new(
        CudaBackend::with_pool_config(
            0,
            LaunchConfig::default(),
            StreamPoolConfig {
                pool_size: 4,
                max_cached_buffers_per_bucket: 8,
            },
        )
        .expect("CUDA backend with stream pool"),
    );

    // 4 threads execute concurrently without global serialization; buffers are reused.
    let t_start = Instant::now();
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let b = Arc::clone(&backend);
            thread::spawn(move || {
                let x = vec![tid as f32 + 1.0; 1024];
                for _ in 0..8 {
                    let mut y = vec![2.0_f32; 1024];
                    b.axpy(3.0, &x, &mut y).unwrap();
                    let expected = 3.0 * (tid as f32 + 1.0) + 2.0;
                    assert!(y.iter().all(|&v| (v - expected).abs() < 1e-5));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let multi_elapsed = t_start.elapsed();
    let pool_stats = backend.buffer_pool().stats();
    eprintln!(
        "Stream pool 4-thread run elapsed={multi_elapsed:?}, buffer_pool_hits={}, misses={}, cached={}",
        pool_stats.hits, pool_stats.misses, pool_stats.cached_buffers
    );
    assert!(
        pool_stats.hits > 0,
        "expected buffer pool reuse across iterations"
    );

    // Cross-stream EventGuardedBuffer handoff: stream A writes d_x, stream B waits and reads d_x.
    let mut s_a = backend.lease_stream().unwrap();
    let mut s_b = backend.lease_stream().unwrap();
    let n = 256;
    let host_x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let host_y_init = vec![10.0_f32; n];
    let mut d_x = curust_sdk::DeviceBuffer::<f32>::new_on_device(0, n).unwrap();
    let mut d_y = curust_sdk::DeviceBuffer::<f32>::new_on_device(0, n).unwrap();

    s_a.copy_from_host_typed(&mut d_x, &host_x).unwrap();
    let guarded_x = s_a.handoff(d_x).unwrap();

    s_b.copy_from_host_typed(&mut d_y, &host_y_init).unwrap();
    let d_x_on_b = s_b.receive(guarded_x).unwrap();
    s_b.launch_axpy_typed(2.0_f32, &d_x_on_b, &mut d_y, n, LaunchConfig::default())
        .unwrap();
    let mut host_out = vec![0.0_f32; n];
    s_b.copy_to_host_typed(&d_y, &mut host_out).unwrap();
    for (i, &val) in host_out.iter().enumerate() {
        assert!((val - (2.0 * i as f32 + 10.0)).abs() < 1e-5);
    }
}

#[test]
fn multithreaded_executor_stress_all_dtypes_and_strided_tensors() {
    use curust_sdk::HostTensor;
    use std::sync::Arc;
    use std::thread;

    let exec = Arc::new(Executor::new(BackendPreference::Auto).unwrap());
    let handles: Vec<_> = (0..8)
        .map(|tid| {
            let e = Arc::clone(&exec);
            thread::spawn(move || {
                for iter in 0..40 {
                    let n = 64 + ((tid + iter) % 3) * 33;

                    // f32
                    let x32 = vec![(tid + 1) as f32; n];
                    let mut y32 = vec![(iter % 7) as f32; n];
                    e.axpy_typed(2.0_f32, &x32, &mut y32).unwrap();
                    let exp32 = 2.0_f32 * (tid + 1) as f32 + (iter % 7) as f32;
                    assert!(y32.iter().all(|&v| (v - exp32).abs() < 1e-5));

                    // f64
                    let x64 = vec![(tid as f64) * 0.5 + 1.0; n];
                    let y64 = vec![3.25_f64; n];
                    let mut out64 = vec![0.0_f64; n];
                    e.vector_add_typed(&x64, &y64, &mut out64).unwrap();
                    let exp64 = (tid as f64) * 0.5 + 4.25;
                    assert!(out64.iter().all(|&v| (v - exp64).abs() < 1e-12));

                    // i32
                    let xi32 = vec![(tid as i32) + 2; n];
                    let mut yi32 = vec![iter as i32; n];
                    e.axpy_typed(-3_i32, &xi32, &mut yi32).unwrap();
                    let expi32 = (-3_i32)
                        .wrapping_mul((tid as i32) + 2)
                        .wrapping_add(iter as i32);
                    assert!(yi32.iter().all(|&v| v == expi32));

                    // i64
                    let xi64 = vec![i64::MAX - (tid as i64); n];
                    let yi64 = vec![(iter as i64) + 1; n];
                    let mut outi64 = vec![0_i64; n];
                    e.vector_add_typed(&xi64, &yi64, &mut outi64).unwrap();
                    let expi64 = (i64::MAX - (tid as i64)).wrapping_add((iter as i64) + 1);
                    assert!(outi64.iter().all(|&v| v == expi64));

                    // Strided transposed tensor
                    let a = HostTensor::from_vec((0..12).map(|i| i as f32).collect(), vec![3, 4])
                        .unwrap();
                    let b =
                        HostTensor::from_vec((0..12).map(|i| (i * 2) as f32).collect(), vec![4, 3])
                            .unwrap();
                    let mut out = HostTensor::zeros(vec![4, 3]).unwrap();
                    let a_t = a.view().transpose(0, 1).unwrap();
                    e.tensor_add(&a_t, &b.view(), &mut out.view_mut()).unwrap();
                    assert_eq!(out.as_slice().len(), 12);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap();
    }
}

#[test]
fn cuda_alloc_teardown_and_pinned_roundtrip_stress() {
    use curust_sdk::{CudaStream, PinnedBuffer};

    if !require_or_skip_cuda("cuda_alloc_teardown_and_pinned_roundtrip_stress") {
        return;
    }

    // 64 repeated allocate/use/teardown cycles.
    for iter in 0..64 {
        let cuda = CudaBackend::new(0).expect("CUDA device 0 should initialize");
        cuda.with_context(|ctx| {
            let n = 128 + (iter % 4) * 64;
            let mut buf = ctx.alloc_typed::<i32>(n)?;
            let src: Vec<i32> = (0..n).map(|i| (i as i32) ^ (iter as i32)).collect();
            let mut dst = vec![0_i32; n];
            ctx.copy_from_host_typed(&mut buf, &src)?;
            ctx.copy_to_host_typed(&buf, &mut dst)?;
            assert_eq!(src, dst);
            Ok(())
        })
        .unwrap();
    }

    // Async pinned H2D/D2H round-trips across boundary sizes.
    let mut ctx = CudaContext::new(0).unwrap();
    let mut stream = CudaStream::new(0).unwrap();
    for &n in &[0usize, 1, 255, 256, 257, 65_536] {
        let data: Vec<f32> = (0..n).map(|i| (i % 131) as f32 * 0.25).collect();
        let pin = PinnedBuffer::from_slice(&data).unwrap();
        let dev = ctx.alloc_typed::<f32>(n).unwrap();
        let (pin, dev) = stream.copy_h2d_async(pin, dev).unwrap().wait().unwrap();
        let (mut pin_out, _dev) = stream.copy_d2h_async(dev, pin).unwrap().wait().unwrap();
        assert_eq!(pin_out.as_slice(), data.as_slice());
        if n > 0 {
            pin_out.as_mut_slice()[0] = -1.0;
        }
    }
}
