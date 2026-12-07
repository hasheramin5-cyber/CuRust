use curust_sdk::{
    is_cuda_available, BackendKind, BackendPreference, CuRustError, CudaBackend, Executor,
    ExecutorConfig, LaunchConfig,
};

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

    if is_cuda_available() {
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
}
