use curust_sdk::{BackendPreference, Executor, HostTensor};

fn main() -> curust_sdk::Result<()> {
    let executor = Executor::new(BackendPreference::Auto)?;
    let caps = executor.capabilities();

    println!(
        "CuRust active backend: {:?} ({})",
        executor.active_backend(),
        caps.device_name
    );

    // Typed contiguous f64 AXPY.
    let x_f64 = vec![0.5_f64, 1.5, 2.5, 3.5];
    let mut y_f64 = vec![10.0_f64, 20.0, 30.0, 40.0];
    executor.axpy_typed(2.0_f64, &x_f64, &mut y_f64)?;
    println!("f64 axpy: {y_f64:?}");

    // Typed contiguous i32 wrapping vector_add.
    let a_i32 = [i32::MAX, -10, 42, 0];
    let b_i32 = [1, 25, -42, 7];
    let mut out_i32 = [0_i32; 4];
    executor.vector_add_typed(&a_i32, &b_i32, &mut out_i32)?;
    println!("i32 wrapping vector_add: {out_i32:?}");

    // Strided 2D tensor transpose + add (no copy for the transpose view).
    let lhs = HostTensor::from_vec((0..6).map(|i| i as f32).collect(), vec![2, 3])?;
    let rhs = HostTensor::from_vec(vec![10.0_f32; 6], vec![3, 2])?;
    let mut out = HostTensor::<f32>::zeros(vec![3, 2])?;
    let lhs_t = lhs.view().transpose(0, 1)?;

    executor.tensor_add(&lhs_t, &rhs.view(), &mut out.view_mut())?;
    println!("transposed 3x2 tensor_add: {:?}", out.as_slice());

    Ok(())
}
