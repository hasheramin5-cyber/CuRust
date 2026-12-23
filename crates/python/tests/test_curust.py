import importlib.util
import os
import pathlib
import threading

import numpy as np
import pytest

import curust
from curust import (
    BackendUnavailableError,
    CuRustError,
    CudaStream,
    DType,
    DeviceBuffer,
    Executor,
    InvalidInputError,
    PendingTransfer,
    PinnedBuffer,
    Tensor,
    UnsupportedError,
    device_count,
    is_cuda_available,
)


def _require_cuda_env() -> bool:
    return os.environ.get("CURUST_REQUIRE_CUDA", "").strip().lower() in {
        "1",
        "on",
        "true",
        "yes",
    }


def test_metadata_and_pep561_files():
    assert isinstance(curust.__version__, str) and len(curust.__version__) > 0
    assert isinstance(is_cuda_available(), bool)
    assert isinstance(device_count(), int) and device_count() >= 0

    spec = importlib.util.find_spec("curust")
    assert spec is not None and spec.origin is not None
    pkg_dir = pathlib.Path(spec.origin).parent
    assert (pkg_dir / "py.typed").is_file()
    assert (pkg_dir / "__init__.pyi").is_file()


def test_dtype_api():
    assert DType.F32.name == "f32"
    assert DType.F32.itemsize == 4
    assert DType.F32.format == "f"
    assert DType.F64.name == "f64"
    assert DType.F64.itemsize == 8
    assert DType.I32.name == "i32"
    assert DType.I32.itemsize == 4
    assert DType.I64.name == "i64"
    assert DType.I64.itemsize == 8

    assert DType.from_str("float32") == DType.F32
    assert DType.from_str("f64") == DType.F64
    assert DType.from_str("int32") == DType.I32
    assert DType.from_str("int64") == DType.I64

    with pytest.raises(UnsupportedError):
        DType.from_str("float16")


def test_backend_selection():
    auto_exec = Executor("auto")
    if is_cuda_available():
        assert auto_exec.active_backend == "cuda"
        cuda_exec = Executor("cuda")
        assert cuda_exec.active_backend == "cuda"
    else:
        assert auto_exec.active_backend == "cpu"
        with pytest.raises(BackendUnavailableError):
            Executor("cuda")

    cpu_exec = Executor("cpu")
    assert cpu_exec.active_backend == "cpu"
    assert cpu_exec.device_count >= 1

    with pytest.raises(InvalidInputError):
        Executor("unknown")


def test_tensor_buffer_protocol_zero_copy_vs_copy():
    t = Tensor.zeros((3, 4), DType.F32)
    assert t.shape == [3, 4]
    assert t.strides == [4, 1]
    assert t.byte_strides == [16, 4]
    assert t.ndim == 2
    assert t.numel == 12
    assert t.is_contiguous
    assert t.dtype == DType.F32

    # Zero-copy mutable NumPy view shares memory directly with Tensor.
    view1 = np.asarray(t)
    view2 = np.asarray(t)
    assert np.shares_memory(view1, view2)
    assert t.export_count == 2
    view1[1, 2] = 42.5
    assert view2[1, 2] == 42.5
    assert t.to_list()[1 * 4 + 2] == 42.5
    del view1, view2
    assert t.export_count == 0

    # from_numpy explicitly copies (mutating source does not alter Tensor).
    src = np.arange(6, dtype=np.float64).reshape(2, 3)
    copied = Tensor.from_numpy(src)
    src[0, 0] = -999.0
    assert copied.to_list()[0] == 0.0

    # Strided / negative-stride copy via from_buffer.
    rev = np.arange(6, dtype=np.int32).reshape(2, 3)[::-1, ::-1]
    copied_rev = Tensor.from_buffer(rev)
    assert copied_rev.to_list() == [5, 4, 3, 2, 1, 0]


@pytest.mark.parametrize(
    ("np_dtype", "alpha", "tol"),
    [
        (np.float32, 1.75, 1e-4),
        (np.float64, -2.25, 1e-12),
        (np.int32, 5, 0),
        (np.int64, -7, 0),
    ],
)
@pytest.mark.parametrize("n", [0, 1, 7, 255, 256, 257, 4096])
def test_axpy_and_vector_add_all_dtypes_and_sizes(np_dtype, alpha, tol, n):
    exec_obj = Executor("auto")
    x = (np.arange(n, dtype=np_dtype) % 31) - 10
    y0 = (np.arange(n, dtype=np_dtype) % 19) + 3

    # axpy in place
    y = y0.copy()
    exec_obj.axpy(alpha, x, y)
    if np.issubdtype(np_dtype, np.floating):
        expected_axpy = np_dtype(alpha) * x + y0
        np.testing.assert_allclose(y, expected_axpy, rtol=tol, atol=tol)
    else:
        with np.errstate(over="ignore"):
            expected_axpy = (np_dtype(alpha) * x + y0).astype(np_dtype)
        np.testing.assert_array_equal(y, expected_axpy)

    # vector_add returning new Tensor
    out_tensor = exec_obj.vector_add(x, y0)
    assert isinstance(out_tensor, Tensor)
    out_arr = np.asarray(out_tensor)
    with np.errstate(over="ignore"):
        expected_add = (x + y0).astype(np_dtype)
    if np.issubdtype(np_dtype, np.floating):
        np.testing.assert_allclose(out_arr, expected_add, rtol=tol, atol=tol)
    else:
        np.testing.assert_array_equal(out_arr, expected_add)

    # vector_add in-place
    out_buf = np.zeros(n, dtype=np_dtype)
    res = exec_obj.vector_add(x, y0, out=out_buf)
    assert res is None
    if np.issubdtype(np_dtype, np.floating):
        np.testing.assert_allclose(out_buf, expected_add, rtol=tol, atol=tol)
    else:
        np.testing.assert_array_equal(out_buf, expected_add)


def test_wrapping_integers_and_special_floats():
    exec_obj = Executor("auto")

    # Wrapping i32 overflow
    a32 = np.array([np.iinfo(np.int32).max, np.iinfo(np.int32).min], dtype=np.int32)
    b32 = np.array([1, -1], dtype=np.int32)
    out32 = np.asarray(exec_obj.vector_add(a32, b32))
    assert out32[0] == np.iinfo(np.int32).min
    assert out32[1] == np.iinfo(np.int32).max

    # Wrapping i64 overflow
    a64 = np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min], dtype=np.int64)
    b64 = np.array([1, -1], dtype=np.int64)
    out64 = np.asarray(exec_obj.vector_add(a64, b64))
    assert out64[0] == np.iinfo(np.int64).min
    assert out64[1] == np.iinfo(np.int64).max

    # Special IEEE-754 floats
    af = np.array([np.nan, np.inf, -np.inf, -0.0], dtype=np.float64)
    bf = np.array([1.0, 2.0, -3.0, -0.0], dtype=np.float64)
    outf = np.asarray(exec_obj.vector_add(af, bf))
    assert np.isnan(outf[0])
    assert np.isposinf(outf[1])
    assert np.isneginf(outf[2])
    assert np.signbit(outf[3])


def test_strided_transposed_and_negative_stride_numpy_views():
    exec_obj = Executor("auto")
    a = np.arange(12, dtype=np.float32).reshape(3, 4).T  # shape (4, 3), non-contiguous
    b = (np.arange(12, dtype=np.float32).reshape(4, 3) * 2.0)[::-1, :]  # negative stride
    out = np.zeros((4, 3), dtype=np.float32)

    exec_obj.vector_add(a, b, out=out)
    np.testing.assert_allclose(out, a + b, rtol=1e-5, atol=1e-5)

    # 3D strided slice
    x3 = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)[:, ::2, ::-1]
    y3 = np.ones_like(x3)
    expected = 3.0 * x3 + y3
    exec_obj.axpy(3.0, x3, y3)
    np.testing.assert_allclose(y3, expected, rtol=1e-12, atol=1e-12)


def test_error_mapping_and_aliasing_guards():
    exec_obj = Executor("auto")

    # Shape mismatch / broadcasting rejected
    with pytest.raises(InvalidInputError):
        exec_obj.vector_add(
            np.zeros((2, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.float32)
        )

    # Dtype mismatch
    with pytest.raises(InvalidInputError):
        exec_obj.axpy(
            1.0, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float64)
        )

    # Unsupported NumPy dtypes
    with pytest.raises(UnsupportedError):
        exec_obj.vector_add(
            np.zeros(4, dtype=np.uint8), np.zeros(4, dtype=np.uint8)
        )
    with pytest.raises(UnsupportedError):
        Tensor.from_numpy(np.zeros(4, dtype=np.float16))

    # Overlapping input and output rejected
    buf = np.arange(8, dtype=np.float32)
    with pytest.raises(InvalidInputError):
        exec_obj.axpy(2.0, buf, buf)
    with pytest.raises(InvalidInputError):
        exec_obj.vector_add(buf[:6], buf[:6], out=buf[2:])

    # Read-only output rejected
    ro = np.zeros(4, dtype=np.float32)
    ro.setflags(write=False)
    with pytest.raises((ValueError, BufferError, InvalidInputError, CuRustError)):
        exec_obj.axpy(1.0, np.ones(4, dtype=np.float32), ro)

    # Broadcast zero-stride mutable view rejected (internal aliasing)
    base = np.zeros(3, dtype=np.float32)
    bcast = np.broadcast_to(base, (2, 3))
    with pytest.raises((ValueError, BufferError, InvalidInputError, CuRustError)):
        exec_obj.axpy(1.0, np.ones((2, 3), dtype=np.float32), bcast)

    writable_alias = np.lib.stride_tricks.as_strided(
        base, shape=(2, 3), strides=(0, 4), writeable=True
    )
    with pytest.raises(InvalidInputError):
        exec_obj.axpy(1.0, np.ones((2, 3), dtype=np.float32), writable_alias)

    # Bad CUDA launch config rejected cleanly
    with pytest.raises((InvalidInputError, BackendUnavailableError)):
        Executor("cuda", block_size=4096)


def test_multithreaded_gil_release_execution():
    exec_obj = Executor("auto")
    errors = []

    def worker(tid: int):
        try:
            x = np.full(1024, float(tid + 1), dtype=np.float32)
            for _ in range(25):
                y = np.full(1024, 2.0, dtype=np.float32)
                exec_obj.axpy(3.0, x, y)
                expected = 3.0 * (tid + 1) + 2.0
                np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-5)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors


def test_pinned_and_async_transfer_safety():
    if not is_cuda_available():
        if _require_cuda_env():
            pytest.fail("CURUST_REQUIRE_CUDA=1 but CUDA is unavailable")
        with pytest.raises(BackendUnavailableError):
            PinnedBuffer.zeros(16, DType.F32)
        with pytest.raises(BackendUnavailableError):
            DeviceBuffer.alloc(16, DType.F32)
        with pytest.raises(BackendUnavailableError):
            CudaStream(0)
        return

    src = np.arange(128, dtype=np.float32) * 0.5
    pin = PinnedBuffer.from_buffer(src, device_id=0)
    dev = DeviceBuffer.alloc(128, DType.F32, device_id=0)
    stream = CudaStream(0)

    # Reject async transfer while a NumPy/memoryview view is alive.
    live_view = np.asarray(pin)
    assert pin.export_count == 1
    with pytest.raises(InvalidInputError):
        stream.copy_h2d_async(pin, dev)
    del live_view
    assert pin.export_count == 0

    # H2D async -> reject access while in flight -> wait() -> verify round-trip.
    pending = stream.copy_h2d_async(pin, dev)
    assert isinstance(pending, PendingTransfer)
    assert pending.direction == "h2d"
    assert pin.in_flight
    assert dev.in_flight
    # memoryview must raise directly because the buffer exporter rejects in-flight access.
    with pytest.raises(InvalidInputError):
        _ = memoryview(pin)
    # NumPy catches buffer-export errors and falls back to a 0-d object array wrapping `pin`
    # without exposing any backing memory; verify no memory is exposed.
    try:
        arr = np.asarray(pin)
    except InvalidInputError:
        pass
    else:
        assert arr.ndim == 0
        assert arr.shape == ()
        assert arr.dtype == np.dtype("O")
        assert arr.item() is pin
        assert pin.export_count == 0
        del arr
    with pytest.raises(InvalidInputError):
        stream.copy_h2d_async(pin, dev)

    pin, dev = pending.wait()
    assert not pin.in_flight
    assert not dev.in_flight

    # Overwrite host pinned buffer via zero-copy view, then D2H async round-trip.
    host_view = np.asarray(pin)
    host_view.fill(0.0)
    del host_view

    pending_back = stream.copy_d2h_async(dev, pin)
    assert pending_back.direction == "d2h"
    pin, dev = pending_back.wait()
    np.testing.assert_array_equal(np.asarray(pin), src)

    # TransferError restores both buffers intact on length mismatch.
    short_pin = PinnedBuffer.zeros(4, DType.F32, device_id=0)
    long_dev = DeviceBuffer.alloc(8, DType.F32, device_id=0)
    with pytest.raises(CuRustError):
        stream.copy_h2d_async(short_pin, long_dev)
    assert not short_pin.in_flight
    assert not long_dev.in_flight

    # Dropping an unwaited PendingTransfer synchronizes cleanly without crash.
    dropped_pending = stream.copy_h2d_async(pin, dev)
    del dropped_pending
    stream.synchronize()
