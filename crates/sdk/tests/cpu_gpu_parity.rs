use curust_core::{check_cuda_test_requirement, is_env_flag_truthy, CudaTestRequirement};
use curust_sdk::{is_cuda_available, BackendPreference, ComputeBackend, CpuBackend, Executor};

const TEST_SIZES: &[usize] = &[0, 1, 7, 255, 256, 257, 4096, 65_537, 262_144];

/// Deterministic xorshift64 PRNG so property tests are fully reproducible with zero extra deps.
struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range(&mut self, upper_exclusive: usize) -> usize {
        (self.next_u64() as usize) % upper_exclusive
    }
}

fn assert_f32_close_or_special(cpu: f32, gpu: f32, tol: f32, ctx: &str) {
    if cpu.is_nan() {
        assert!(gpu.is_nan(), "{ctx}: expected NaN, got gpu={gpu}");
    } else if cpu.is_infinite() {
        assert!(
            gpu.is_infinite() && gpu.is_sign_positive() == cpu.is_sign_positive(),
            "{ctx}: expected {cpu}, got gpu={gpu}"
        );
    } else {
        let diff = (cpu - gpu).abs();
        let bound = tol.max(tol * cpu.abs().max(gpu.abs()));
        assert!(
            diff <= bound,
            "{ctx}: cpu={cpu}, gpu={gpu}, diff={diff}, bound={bound}"
        );
    }
}

fn assert_f64_close_or_special(cpu: f64, gpu: f64, tol: f64, ctx: &str) {
    if cpu.is_nan() {
        assert!(gpu.is_nan(), "{ctx}: expected NaN, got gpu={gpu}");
    } else if cpu.is_infinite() {
        assert!(
            gpu.is_infinite() && gpu.is_sign_positive() == cpu.is_sign_positive(),
            "{ctx}: expected {cpu}, got gpu={gpu}"
        );
    } else {
        let diff = (cpu - gpu).abs();
        let bound = tol.max(tol * cpu.abs().max(gpu.abs()));
        assert!(
            diff <= bound,
            "{ctx}: cpu={cpu}, gpu={gpu}, diff={diff}, bound={bound}"
        );
    }
}

fn generate_inputs(n: usize) -> (Vec<f32>, Vec<f32>) {
    let a: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.25 - 12.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 53) as f32) * 0.5 + 3.0).collect();
    (a, b)
}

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
fn cpu_and_cuda_axpy_outputs_match() {
    let cpu = CpuBackend::new();
    let run_gpu = require_or_skip_cuda("cpu_and_cuda_axpy_outputs_match");
    let cuda_exec = if run_gpu {
        Some(Executor::new(BackendPreference::Cuda).expect("CUDA backend should initialize"))
    } else {
        None
    };

    let alpha = 1.75_f32;
    for &n in TEST_SIZES {
        let (x, y_init) = generate_inputs(n);
        let mut y_cpu = y_init.clone();
        cpu.axpy(alpha, &x, &mut y_cpu).unwrap();

        if let Some(ref gpu) = cuda_exec {
            let mut y_gpu = y_init.clone();
            gpu.axpy(alpha, &x, &mut y_gpu).unwrap();
            for (idx, (&c, &g)) in y_cpu.iter().zip(y_gpu.iter()).enumerate() {
                assert!(
                    (c - g).abs() <= 1e-4,
                    "AXPY mismatch at n={n}, idx={idx}: cpu={c}, gpu={g}"
                );
            }
        }
    }
}

#[test]
fn cpu_and_cuda_vector_add_outputs_match() {
    let cpu = CpuBackend::new();
    let run_gpu = require_or_skip_cuda("cpu_and_cuda_vector_add_outputs_match");
    let cuda_exec = if run_gpu {
        Some(Executor::new(BackendPreference::Cuda).expect("CUDA backend should initialize"))
    } else {
        None
    };

    for &n in TEST_SIZES {
        let (a, b) = generate_inputs(n);
        let mut out_cpu = vec![0.0_f32; n];
        cpu.vector_add(&a, &b, &mut out_cpu).unwrap();

        if let Some(ref gpu) = cuda_exec {
            let mut out_gpu = vec![0.0_f32; n];
            gpu.vector_add(&a, &b, &mut out_gpu).unwrap();
            for (idx, (&c, &g)) in out_cpu.iter().zip(out_gpu.iter()).enumerate() {
                assert!(
                    (c - g).abs() <= 1e-5,
                    "vector_add mismatch at n={n}, idx={idx}: cpu={c}, gpu={g}"
                );
            }
        }
    }
}

#[test]
fn multi_dtype_and_strided_tensor_parity_and_edge_cases() {
    use curust_sdk::HostTensor;

    let cpu = CpuBackend::new();

    // Verify CPU edge cases unconditionally: wrapping integer overflow, NaN/Inf, strided tensors.
    let mut y_i32 = [i32::MAX, i32::MIN, 5];
    cpu.axpy_typed(3_i32, &[i32::MAX, -1, 2], &mut y_i32)
        .unwrap();
    assert_eq!(
        y_i32,
        [
            3_i32.wrapping_mul(i32::MAX).wrapping_add(i32::MAX),
            3_i32.wrapping_mul(-1).wrapping_add(i32::MIN),
            11
        ]
    );

    let mut out_i64 = [0_i64; 2];
    cpu.vector_add_typed(&[i64::MAX, i64::MIN], &[1, -1], &mut out_i64)
        .unwrap();
    assert_eq!(out_i64, [i64::MIN, i64::MAX]);

    let mut out_f64 = [0.0_f64; 3];
    cpu.vector_add_typed(
        &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        &[1.0, 2.0, -3.0],
        &mut out_f64,
    )
    .unwrap();
    assert!(out_f64[0].is_nan());
    assert!(out_f64[1].is_infinite() && out_f64[1].is_sign_positive());
    assert!(out_f64[2].is_infinite() && out_f64[2].is_sign_negative());

    // Strided tensor parity on GPU (gated explicitly).
    if !require_or_skip_cuda("multi_dtype_and_strided_tensor_parity_and_edge_cases") {
        return;
    }

    let gpu = Executor::new(BackendPreference::Cuda).expect("CUDA backend should initialize");

    // f64 typed parity
    let x_d: Vec<f64> = (0..257).map(|i| (i as f64) * 0.125 - 10.0).collect();
    let y_init_d: Vec<f64> = (0..257).map(|i| (i as f64) * 0.25 + 1.0).collect();
    let mut y_cpu_d = y_init_d.clone();
    let mut y_gpu_d = y_init_d;
    cpu.axpy_typed(1.5_f64, &x_d, &mut y_cpu_d).unwrap();
    gpu.axpy_typed(1.5_f64, &x_d, &mut y_gpu_d).unwrap();
    for (c, g) in y_cpu_d.iter().zip(y_gpu_d.iter()) {
        assert!((c - g).abs() <= 1e-12);
    }

    // i32 & i64 exact wrapping parity
    let a_i32 = [i32::MAX, i32::MIN, 0, -42, 123456];
    let b_i32 = [1, -1, i32::MAX, i32::MIN, 789012];
    let mut c_i32 = [0_i32; 5];
    let mut g_i32 = [0_i32; 5];
    cpu.vector_add_typed(&a_i32, &b_i32, &mut c_i32).unwrap();
    gpu.vector_add_typed(&a_i32, &b_i32, &mut g_i32).unwrap();
    assert_eq!(c_i32, g_i32);

    let x_i64 = [i64::MAX, i64::MIN, 17, -99];
    let y_init_i64 = [7_i64, -5, 100, i64::MAX];
    let mut y_cpu_i64 = y_init_i64;
    let mut y_gpu_i64 = y_init_i64;
    cpu.axpy_typed(3_i64, &x_i64, &mut y_cpu_i64).unwrap();
    gpu.axpy_typed(3_i64, &x_i64, &mut y_gpu_i64).unwrap();
    assert_eq!(y_cpu_i64, y_gpu_i64);

    // Transposed strided tensor parity
    let a = HostTensor::from_vec((0..12).map(|i| i as f32).collect(), vec![3, 4]).unwrap();
    let b = HostTensor::from_vec((0..12).map(|i| (i * 2) as f32).collect(), vec![4, 3]).unwrap();
    let mut out_cpu = HostTensor::zeros(vec![4, 3]).unwrap();
    let mut out_gpu = HostTensor::zeros(vec![4, 3]).unwrap();
    let a_t = a.view().transpose(0, 1).unwrap();
    cpu.tensor_add(&a_t, &b.view(), &mut out_cpu.view_mut())
        .unwrap();
    gpu.tensor_add(&a_t, &b.view(), &mut out_gpu.view_mut())
        .unwrap();
    assert_eq!(out_cpu.as_slice(), out_gpu.as_slice());
}

#[test]
fn exhaustive_all_dtypes_and_ops_sizes_and_special_values() {
    use curust_sdk::HostTensor;

    let cpu = CpuBackend::new();
    let run_gpu = require_or_skip_cuda("exhaustive_all_dtypes_and_ops_sizes_and_special_values");
    let gpu = if run_gpu {
        Some(Executor::new(BackendPreference::Cuda).expect("CUDA backend should initialize"))
    } else {
        None
    };

    for &n in TEST_SIZES {
        // f32 typed
        let x_f32: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.25 - 12.0).collect();
        let y0_f32: Vec<f32> = (0..n).map(|i| ((i % 53) as f32) * 0.5 + 3.0).collect();
        let mut y_cpu_f32 = y0_f32.clone();
        let mut out_cpu_f32 = vec![0.0_f32; n];
        cpu.axpy_typed(1.75_f32, &x_f32, &mut y_cpu_f32).unwrap();
        cpu.vector_add_typed(&x_f32, &y0_f32, &mut out_cpu_f32)
            .unwrap();
        assert_eq!(y_cpu_f32.len(), n);
        if let Some(ref g) = gpu {
            let mut y_gpu_f32 = y0_f32.clone();
            let mut out_gpu_f32 = vec![0.0_f32; n];
            g.axpy_typed(1.75_f32, &x_f32, &mut y_gpu_f32).unwrap();
            g.vector_add_typed(&x_f32, &y0_f32, &mut out_gpu_f32)
                .unwrap();
            for i in 0..n {
                assert_f32_close_or_special(
                    y_cpu_f32[i],
                    y_gpu_f32[i],
                    1e-4,
                    &format!("f32 axpy n={n} i={i}"),
                );
                assert_f32_close_or_special(
                    out_cpu_f32[i],
                    out_gpu_f32[i],
                    1e-5,
                    &format!("f32 add n={n} i={i}"),
                );
            }
        }

        // f64 typed
        let x_f64: Vec<f64> = (0..n).map(|i| ((i % 89) as f64) * 0.125 - 5.5).collect();
        let y0_f64: Vec<f64> = (0..n).map(|i| ((i % 61) as f64) * 0.375 + 1.25).collect();
        let mut y_cpu_f64 = y0_f64.clone();
        let mut out_cpu_f64 = vec![0.0_f64; n];
        cpu.axpy_typed(-2.25_f64, &x_f64, &mut y_cpu_f64).unwrap();
        cpu.vector_add_typed(&x_f64, &y0_f64, &mut out_cpu_f64)
            .unwrap();
        if let Some(ref g) = gpu {
            let mut y_gpu_f64 = y0_f64.clone();
            let mut out_gpu_f64 = vec![0.0_f64; n];
            g.axpy_typed(-2.25_f64, &x_f64, &mut y_gpu_f64).unwrap();
            g.vector_add_typed(&x_f64, &y0_f64, &mut out_gpu_f64)
                .unwrap();
            for i in 0..n {
                assert_f64_close_or_special(
                    y_cpu_f64[i],
                    y_gpu_f64[i],
                    1e-12,
                    &format!("f64 axpy n={n} i={i}"),
                );
                assert_f64_close_or_special(
                    out_cpu_f64[i],
                    out_gpu_f64[i],
                    1e-12,
                    &format!("f64 add n={n} i={i}"),
                );
            }
        }

        // i32 typed (including MIN/MAX wrapping)
        let x_i32: Vec<i32> = (0..n)
            .map(|i| match i % 5 {
                0 => i32::MAX,
                1 => i32::MIN,
                2 => -((i % 1000) as i32),
                _ => (i % 1000) as i32,
            })
            .collect();
        let y0_i32: Vec<i32> = (0..n)
            .map(|i| match i % 4 {
                0 => i32::MIN,
                1 => i32::MAX,
                _ => (i % 777) as i32 - 300,
            })
            .collect();
        let mut y_cpu_i32 = y0_i32.clone();
        let mut out_cpu_i32 = vec![0_i32; n];
        cpu.axpy_typed(5_i32, &x_i32, &mut y_cpu_i32).unwrap();
        cpu.vector_add_typed(&x_i32, &y0_i32, &mut out_cpu_i32)
            .unwrap();
        for i in 0..n {
            assert_eq!(
                y_cpu_i32[i],
                5_i32.wrapping_mul(x_i32[i]).wrapping_add(y0_i32[i])
            );
            assert_eq!(out_cpu_i32[i], x_i32[i].wrapping_add(y0_i32[i]));
        }
        if let Some(ref g) = gpu {
            let mut y_gpu_i32 = y0_i32.clone();
            let mut out_gpu_i32 = vec![0_i32; n];
            g.axpy_typed(5_i32, &x_i32, &mut y_gpu_i32).unwrap();
            g.vector_add_typed(&x_i32, &y0_i32, &mut out_gpu_i32)
                .unwrap();
            assert_eq!(y_cpu_i32, y_gpu_i32, "i32 axpy mismatch at n={n}");
            assert_eq!(out_cpu_i32, out_gpu_i32, "i32 add mismatch at n={n}");
        }

        // i64 typed (including MIN/MAX wrapping)
        let x_i64: Vec<i64> = (0..n)
            .map(|i| match i % 5 {
                0 => i64::MAX,
                1 => i64::MIN,
                2 => -((i as i64) * 10_003),
                _ => (i as i64) * 9_973,
            })
            .collect();
        let y0_i64: Vec<i64> = (0..n)
            .map(|i| match i % 4 {
                0 => i64::MIN,
                1 => i64::MAX,
                _ => (i as i64) - 500,
            })
            .collect();
        let mut y_cpu_i64 = y0_i64.clone();
        let mut out_cpu_i64 = vec![0_i64; n];
        cpu.axpy_typed(-7_i64, &x_i64, &mut y_cpu_i64).unwrap();
        cpu.vector_add_typed(&x_i64, &y0_i64, &mut out_cpu_i64)
            .unwrap();
        for i in 0..n {
            assert_eq!(
                y_cpu_i64[i],
                (-7_i64).wrapping_mul(x_i64[i]).wrapping_add(y0_i64[i])
            );
            assert_eq!(out_cpu_i64[i], x_i64[i].wrapping_add(y0_i64[i]));
        }
        if let Some(ref g) = gpu {
            let mut y_gpu_i64 = y0_i64.clone();
            let mut out_gpu_i64 = vec![0_i64; n];
            g.axpy_typed(-7_i64, &x_i64, &mut y_gpu_i64).unwrap();
            g.vector_add_typed(&x_i64, &y0_i64, &mut out_gpu_i64)
                .unwrap();
            assert_eq!(y_cpu_i64, y_gpu_i64, "i64 axpy mismatch at n={n}");
            assert_eq!(out_cpu_i64, out_gpu_i64, "i64 add mismatch at n={n}");
        }
    }

    // Special IEEE-754 values: NaN, +Inf, -Inf, -0.0, subnormals for f32 and f64.
    let sub_f32 = f32::from_bits(1);
    let special_a_f32 = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0_f32,
        sub_f32,
        -sub_f32,
    ];
    let special_b_f32 = [1.0_f32, -1.0_f32, 2.0_f32, -0.0_f32, sub_f32, 0.0_f32];
    let mut y_cpu_sp32 = special_b_f32;
    let mut out_cpu_sp32 = [0.0_f32; 6];
    cpu.axpy_typed(1.5_f32, &special_a_f32, &mut y_cpu_sp32)
        .unwrap();
    cpu.vector_add_typed(&special_a_f32, &special_b_f32, &mut out_cpu_sp32)
        .unwrap();
    assert!(y_cpu_sp32[0].is_nan());
    assert!(y_cpu_sp32[1].is_infinite() && y_cpu_sp32[1].is_sign_positive());
    assert!(y_cpu_sp32[2].is_infinite() && y_cpu_sp32[2].is_sign_negative());
    assert_eq!(y_cpu_sp32[3].to_bits(), (-0.0_f32).to_bits());
    assert!(out_cpu_sp32[4] > 0.0 && out_cpu_sp32[4].is_subnormal());

    if let Some(ref g) = gpu {
        let mut y_gpu_sp32 = special_b_f32;
        let mut out_gpu_sp32 = [0.0_f32; 6];
        g.axpy_typed(1.5_f32, &special_a_f32, &mut y_gpu_sp32)
            .unwrap();
        g.vector_add_typed(&special_a_f32, &special_b_f32, &mut out_gpu_sp32)
            .unwrap();
        for i in 0..6 {
            assert_f32_close_or_special(
                y_cpu_sp32[i],
                y_gpu_sp32[i],
                1e-6,
                &format!("special f32 axpy i={i}"),
            );
            assert_f32_close_or_special(
                out_cpu_sp32[i],
                out_gpu_sp32[i],
                1e-6,
                &format!("special f32 add i={i}"),
            );
        }
    }

    let sub_f64 = f64::from_bits(1);
    let special_a_f64 = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        -0.0_f64,
        sub_f64,
        -sub_f64,
    ];
    let special_b_f64 = [1.0_f64, -1.0_f64, 2.0_f64, -0.0_f64, sub_f64, 0.0_f64];
    let mut y_cpu_sp64 = special_b_f64;
    let mut out_cpu_sp64 = [0.0_f64; 6];
    cpu.axpy_typed(1.5_f64, &special_a_f64, &mut y_cpu_sp64)
        .unwrap();
    cpu.vector_add_typed(&special_a_f64, &special_b_f64, &mut out_cpu_sp64)
        .unwrap();
    assert!(y_cpu_sp64[0].is_nan());
    assert!(y_cpu_sp64[1].is_infinite() && y_cpu_sp64[1].is_sign_positive());
    assert!(y_cpu_sp64[2].is_infinite() && y_cpu_sp64[2].is_sign_negative());
    assert_eq!(y_cpu_sp64[3].to_bits(), (-0.0_f64).to_bits());
    assert!(out_cpu_sp64[4] > 0.0 && out_cpu_sp64[4].is_subnormal());

    if let Some(ref g) = gpu {
        let mut y_gpu_sp64 = special_b_f64;
        let mut out_gpu_sp64 = [0.0_f64; 6];
        g.axpy_typed(1.5_f64, &special_a_f64, &mut y_gpu_sp64)
            .unwrap();
        g.vector_add_typed(&special_a_f64, &special_b_f64, &mut out_gpu_sp64)
            .unwrap();
        for i in 0..6 {
            assert_f64_close_or_special(
                y_cpu_sp64[i],
                y_gpu_sp64[i],
                1e-12,
                &format!("special f64 axpy i={i}"),
            );
            assert_f64_close_or_special(
                out_cpu_sp64[i],
                out_gpu_sp64[i],
                1e-12,
                &format!("special f64 add i={i}"),
            );
        }
    }

    // Strided tensor parity across all 4 dtypes (f32, f64, i32, i64), tensor_axpy + tensor_add.
    let shape = vec![3, 4];
    let t_f32_a =
        HostTensor::from_vec((0..12).map(|i| i as f32 + 0.5).collect(), shape.clone()).unwrap();
    let t_f32_b =
        HostTensor::from_vec((0..12).map(|i| (i * 3) as f32).collect(), vec![4, 3]).unwrap();
    let mut t_f32_y_cpu = t_f32_b.clone();
    let mut t_f32_out_cpu = HostTensor::<f32>::zeros(vec![4, 3]).unwrap();
    let t_f32_a_t = t_f32_a.view().transpose(0, 1).unwrap();
    cpu.tensor_axpy(2.0_f32, &t_f32_a_t, &mut t_f32_y_cpu.view_mut())
        .unwrap();
    cpu.tensor_add(&t_f32_a_t, &t_f32_b.view(), &mut t_f32_out_cpu.view_mut())
        .unwrap();

    let t_f64_a =
        HostTensor::from_vec((0..12).map(|i| i as f64 * 0.25).collect(), shape.clone()).unwrap();
    let t_f64_b =
        HostTensor::from_vec((0..12).map(|i| (i * 2) as f64 + 1.0).collect(), vec![4, 3]).unwrap();
    let mut t_f64_y_cpu = t_f64_b.clone();
    let mut t_f64_out_cpu = HostTensor::<f64>::zeros(vec![4, 3]).unwrap();
    let t_f64_a_t = t_f64_a.view().transpose(0, 1).unwrap();
    cpu.tensor_axpy(-1.5_f64, &t_f64_a_t, &mut t_f64_y_cpu.view_mut())
        .unwrap();
    cpu.tensor_add(&t_f64_a_t, &t_f64_b.view(), &mut t_f64_out_cpu.view_mut())
        .unwrap();

    let t_i32_a = HostTensor::from_vec(
        (0..12).map(|i| if i == 0 { i32::MAX } else { i }).collect(),
        shape.clone(),
    )
    .unwrap();
    let t_i32_b = HostTensor::from_vec((0..12).map(|i| i * 5 - 10).collect(), vec![4, 3]).unwrap();
    let mut t_i32_y_cpu = t_i32_b.clone();
    let mut t_i32_out_cpu = HostTensor::<i32>::zeros(vec![4, 3]).unwrap();
    let t_i32_a_t = t_i32_a.view().transpose(0, 1).unwrap();
    cpu.tensor_axpy(3_i32, &t_i32_a_t, &mut t_i32_y_cpu.view_mut())
        .unwrap();
    cpu.tensor_add(&t_i32_a_t, &t_i32_b.view(), &mut t_i32_out_cpu.view_mut())
        .unwrap();

    let t_i64_a = HostTensor::from_vec(
        (0..12)
            .map(|i| if i == 0 { i64::MIN } else { i as i64 })
            .collect(),
        shape,
    )
    .unwrap();
    let t_i64_b =
        HostTensor::from_vec((0..12).map(|i| (i as i64) * -3 + 7).collect(), vec![4, 3]).unwrap();
    let mut t_i64_y_cpu = t_i64_b.clone();
    let mut t_i64_out_cpu = HostTensor::<i64>::zeros(vec![4, 3]).unwrap();
    let t_i64_a_t = t_i64_a.view().transpose(0, 1).unwrap();
    cpu.tensor_axpy(-2_i64, &t_i64_a_t, &mut t_i64_y_cpu.view_mut())
        .unwrap();
    cpu.tensor_add(&t_i64_a_t, &t_i64_b.view(), &mut t_i64_out_cpu.view_mut())
        .unwrap();

    if let Some(ref g) = gpu {
        let mut t_f32_y_gpu = t_f32_b.clone();
        let mut t_f32_out_gpu = HostTensor::<f32>::zeros(vec![4, 3]).unwrap();
        g.tensor_axpy(2.0_f32, &t_f32_a_t, &mut t_f32_y_gpu.view_mut())
            .unwrap();
        g.tensor_add(&t_f32_a_t, &t_f32_b.view(), &mut t_f32_out_gpu.view_mut())
            .unwrap();
        assert_eq!(t_f32_y_cpu.as_slice(), t_f32_y_gpu.as_slice());
        assert_eq!(t_f32_out_cpu.as_slice(), t_f32_out_gpu.as_slice());

        let mut t_f64_y_gpu = t_f64_b.clone();
        let mut t_f64_out_gpu = HostTensor::<f64>::zeros(vec![4, 3]).unwrap();
        g.tensor_axpy(-1.5_f64, &t_f64_a_t, &mut t_f64_y_gpu.view_mut())
            .unwrap();
        g.tensor_add(&t_f64_a_t, &t_f64_b.view(), &mut t_f64_out_gpu.view_mut())
            .unwrap();
        assert_eq!(t_f64_y_cpu.as_slice(), t_f64_y_gpu.as_slice());
        assert_eq!(t_f64_out_cpu.as_slice(), t_f64_out_gpu.as_slice());

        let mut t_i32_y_gpu = t_i32_b.clone();
        let mut t_i32_out_gpu = HostTensor::<i32>::zeros(vec![4, 3]).unwrap();
        g.tensor_axpy(3_i32, &t_i32_a_t, &mut t_i32_y_gpu.view_mut())
            .unwrap();
        g.tensor_add(&t_i32_a_t, &t_i32_b.view(), &mut t_i32_out_gpu.view_mut())
            .unwrap();
        assert_eq!(t_i32_y_cpu.as_slice(), t_i32_y_gpu.as_slice());
        assert_eq!(t_i32_out_cpu.as_slice(), t_i32_out_gpu.as_slice());

        let mut t_i64_y_gpu = t_i64_b.clone();
        let mut t_i64_out_gpu = HostTensor::<i64>::zeros(vec![4, 3]).unwrap();
        g.tensor_axpy(-2_i64, &t_i64_a_t, &mut t_i64_y_gpu.view_mut())
            .unwrap();
        g.tensor_add(&t_i64_a_t, &t_i64_b.view(), &mut t_i64_out_gpu.view_mut())
            .unwrap();
        assert_eq!(t_i64_y_cpu.as_slice(), t_i64_y_gpu.as_slice());
        assert_eq!(t_i64_out_cpu.as_slice(), t_i64_out_gpu.as_slice());
    }
}

#[test]
fn invalid_shapes_strides_offsets_and_aliasing_are_rejected() {
    use curust_sdk::{MemoryOrder, TensorLayout, TensorView, TensorViewMut, MAX_TENSOR_RANK};

    let cpu = CpuBackend::new();

    // Rank > MAX_TENSOR_RANK
    assert!(TensorLayout::row_major(vec![1; MAX_TENSOR_RANK + 1]).is_err());

    // Shape / strides rank mismatch
    assert!(TensorLayout::with_strides(vec![2, 3], vec![1], 0, 16).is_err());

    // Out-of-bounds offset and negative addressable offset
    assert!(TensorLayout::with_strides(vec![4], vec![1], 5, 8).is_err());
    assert!(TensorLayout::with_strides(vec![4], vec![-1], 2, 8).is_err());
    assert!(TensorLayout::with_strides(vec![0], vec![1], 9, 8).is_err());

    // Aliasing mutable view (zero stride and overlapping non-zero strides)
    assert!(TensorLayout::with_strides_mut(vec![3], vec![0], 0, 10).is_err());
    assert!(TensorLayout::with_strides_mut(vec![3, 3], vec![2, 1], 0, 10).is_err());

    // Broadcasting / shape mismatch rejected on tensor ops
    let a_layout = TensorLayout::contiguous(vec![2, 3], MemoryOrder::RowMajor).unwrap();
    let b_layout = TensorLayout::contiguous(vec![1, 3], MemoryOrder::RowMajor).unwrap();
    let data_a = vec![1.0_f32; 6];
    let data_b = vec![2.0_f32; 3];
    let mut out_data = vec![0.0_f32; 6];
    let a_view = TensorView::new(
        &data_a,
        a_layout.shape().to_vec(),
        a_layout.strides().to_vec(),
        a_layout.offset(),
    )
    .unwrap();
    let b_view = TensorView::new(
        &data_b,
        b_layout.shape().to_vec(),
        b_layout.strides().to_vec(),
        b_layout.offset(),
    )
    .unwrap();
    let mut out_view = TensorViewMut::new(
        &mut out_data,
        a_layout.shape().to_vec(),
        a_layout.strides().to_vec(),
        a_layout.offset(),
    )
    .unwrap();
    assert!(cpu.tensor_axpy(1.0, &b_view, &mut out_view).is_err());
    assert!(cpu.tensor_add(&a_view, &b_view, &mut out_view).is_err());
}

#[test]
fn deterministic_property_test_randomized_strided_layouts() {
    use curust_sdk::{MemoryOrder, TensorLayout, TensorView, TensorViewMut};
    use std::collections::HashSet;

    let cpu = CpuBackend::new();
    let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);

    let mut checked_cases = 0usize;
    for case in 0..320usize {
        let rank = rng.gen_range(6); // 0..=5
        let mut shape = Vec::with_capacity(rank);
        let mut numel = 1usize;
        for _ in 0..rank {
            // Keep total size compact so brute-force verification stays fast.
            let max_dim = if rank <= 2 {
                5
            } else if rank == 3 {
                4
            } else {
                3
            };
            let d = if case % 29 == 0 {
                0
            } else {
                1 + rng.gen_range(max_dim)
            };
            shape.push(d);
            numel = numel.saturating_mul(d);
        }

        let order = if rng.next_u64() & 1 == 0 {
            MemoryOrder::RowMajor
        } else {
            MemoryOrder::ColMajor
        };
        let mut layout = TensorLayout::contiguous(shape.clone(), order).unwrap();

        // Randomly transpose two axes
        if rank >= 2 && !rng.next_u64().is_multiple_of(3) {
            let d0 = rng.gen_range(rank);
            let d1 = rng.gen_range(rank);
            layout = layout.transpose(d0, d1).unwrap();
        }

        // Build a synthetic buffer with optional leading/trailing padding and negative strides.
        let shape = layout.shape().to_vec();
        let mut strides = layout.strides().to_vec();
        let mut extra_offset = rng.gen_range(4);
        for d in 0..rank {
            if rng.gen_range(4) == 0 && shape[d] > 1 {
                strides[d] = -strides[d];
            }
        }
        // Compute minimum required base offset so no index is negative.
        let mut min_rel: isize = 0;
        let mut max_rel: isize = 0;
        for d in 0..rank {
            if shape[d] > 1 {
                let span = (shape[d] as isize - 1) * strides[d];
                if span < 0 {
                    min_rel += span;
                } else {
                    max_rel += span;
                }
            }
        }
        if min_rel < 0 {
            extra_offset += (-min_rel) as usize;
        }
        let buffer_len = (extra_offset as isize + max_rel + 1 + rng.gen_range(4) as isize) as usize;

        let strided = TensorLayout::with_strides(shape.clone(), strides, extra_offset, buffer_len)
            .expect("constructed strided layout must be valid");
        assert!(!strided.has_internal_overlap());
        assert_eq!(strided.numel(), numel);

        // Verify index_offset(&coords) == linear_to_offset(linear_idx), bounds, and injectivity.
        let mut seen = HashSet::with_capacity(numel);
        let mut coords = vec![0usize; rank];
        for linear_idx in 0..numel {
            let mut rem = linear_idx;
            for d in (0..rank).rev() {
                coords[d] = rem % shape[d];
                rem /= shape[d];
            }
            let by_coords = strided.index_offset(&coords).unwrap();
            let by_linear = strided.linear_to_offset(linear_idx).unwrap();
            assert_eq!(by_coords, by_linear, "case={case} linear={linear_idx}");
            assert!(by_linear < buffer_len, "case={case} oob offset {by_linear}");
            assert!(
                seen.insert(by_linear),
                "case={case} duplicate offset {by_linear}"
            );
        }

        // Verify tensor_axpy and tensor_add parity against a naive scalar reference.
        let x_data: Vec<i32> = (0..buffer_len).map(|i| ((i as i32) * 37) - 50).collect();
        let y0_data: Vec<i32> = (0..buffer_len).map(|i| ((i as i32) * -19) + 23).collect();
        let out_layout = TensorLayout::contiguous(shape, MemoryOrder::RowMajor).unwrap();

        let alpha = (rng.gen_range(9) as i32) - 4;
        let mut y_ref = y0_data.clone();
        let mut out_ref = vec![0_i32; numel];
        for linear_idx in 0..numel {
            let src_off = strided.linear_to_offset(linear_idx).unwrap();
            let dst_off = out_layout.linear_to_offset(linear_idx).unwrap();
            y_ref[dst_off] = alpha
                .wrapping_mul(x_data[src_off])
                .wrapping_add(y_ref[dst_off]);
            out_ref[dst_off] = x_data[src_off].wrapping_add(y0_data[dst_off]);
        }

        let x_view = TensorView::new(
            &x_data,
            strided.shape().to_vec(),
            strided.strides().to_vec(),
            strided.offset(),
        )
        .unwrap();
        let mut y_actual = y0_data.clone();
        let mut y_view = TensorViewMut::new(
            &mut y_actual,
            out_layout.shape().to_vec(),
            out_layout.strides().to_vec(),
            out_layout.offset(),
        )
        .unwrap();
        cpu.tensor_axpy(alpha, &x_view, &mut y_view).unwrap();
        assert_eq!(y_actual, y_ref, "case={case} tensor_axpy mismatch");

        let y0_view = TensorView::new(
            &y0_data,
            out_layout.shape().to_vec(),
            out_layout.strides().to_vec(),
            out_layout.offset(),
        )
        .unwrap();
        let mut out_actual = vec![0_i32; numel];
        let mut out_view = TensorViewMut::new(
            &mut out_actual,
            out_layout.shape().to_vec(),
            out_layout.strides().to_vec(),
            out_layout.offset(),
        )
        .unwrap();
        cpu.tensor_add(&x_view, &y0_view, &mut out_view).unwrap();
        assert_eq!(out_actual, out_ref, "case={case} tensor_add mismatch");

        checked_cases += 1;
    }

    assert!(checked_cases >= 300);
}
