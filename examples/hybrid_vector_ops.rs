use curust_sdk::{BackendPreference, Executor};

fn main() -> curust_sdk::Result<()> {
    let executor = Executor::new(BackendPreference::Auto)?;
    let caps = executor.capabilities();

    println!(
        "CuRust active backend: {:?} ({})",
        executor.active_backend(),
        caps.device_name
    );

    let x = vec![1.0_f32, 2.0, 3.0, 4.0];
    let mut y = vec![10.0_f32, 20.0, 30.0, 40.0];
    executor.axpy(2.0, &x, &mut y)?;
    println!("AXPY result (y = 2.0 * x + y): {y:?}");

    let mut out = vec![0.0_f32; 4];
    executor.vector_add(&x, &y, &mut out)?;
    println!("Vector add result (x + y): {out:?}");

    Ok(())
}
