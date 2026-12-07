use curust_sdk::{is_cuda_available, BackendPreference, ComputeBackend, CpuBackend, Executor};

const TEST_SIZES: &[usize] = &[0, 1, 7, 255, 256, 257, 4096, 65_537];

fn generate_inputs(n: usize) -> (Vec<f32>, Vec<f32>) {
    let a: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.25 - 12.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 53) as f32) * 0.5 + 3.0).collect();
    (a, b)
}

#[test]
fn cpu_and_cuda_axpy_outputs_match() {
    let cpu = CpuBackend::new();
    let cuda_exec = if is_cuda_available() {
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
    let cuda_exec = if is_cuda_available() {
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
