import numpy as np
import curust


def main() -> None:
    print(f"CuRust version: {curust.__version__}")
    print(f"CUDA available: {curust.is_cuda_available()} (devices: {curust.device_count()})")

    executor = curust.Executor("auto")
    print(f"Active backend: {executor.active_backend} ({executor.device_name})")

    # Contiguous f64 AXPY in place on NumPy arrays.
    x = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    y = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    executor.axpy(2.0, x, y)
    print(f"f64 axpy result: {y.tolist()}")

    # Strided transposed f32 addition returning a zero-copy-compatible Tensor.
    a = np.arange(6, dtype=np.float32).reshape(2, 3).T
    b = np.full((3, 2), 10.0, dtype=np.float32)
    out = executor.vector_add(a, b)
    assert out is not None
    print(f"transposed 3x2 tensor_add shape={out.shape}, data={np.asarray(out).tolist()}")

    # Zero-copy view mutation through NumPy.
    view = np.asarray(out)
    view[0, 0] = 99.0
    print(f"after mutating NumPy view, out.to_list()[0] = {out.to_list()[0]}")


if __name__ == "__main__":
    main()
