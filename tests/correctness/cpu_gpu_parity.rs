use curust_core::{check_cuda_test_requirement, is_env_flag_truthy, CudaTestRequirement};
use curust_sdk::{is_cuda_available, BackendPreference, ComputeBackend, CpuBackend, Executor};

const TEST_SIZES: &[usize] = &[0, 1, 7, 255, 256, 257, 4096, 65_537];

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
