use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn env_flag_disabled(name: &str) -> bool {
    match env::var(name) {
        Ok(val) => matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "no"
        ),
        Err(_) => false,
    }
}

fn env_flag_enabled(name: &str) -> bool {
    match env::var(name) {
        Ok(val) => matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        ),
        Err(_) => false,
    }
}

fn command_exists(program: &str) -> bool {
    Command::new(program)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn find_cuda_lib_dir() -> Option<PathBuf> {
    if let Ok(cuda_path) = env::var("CUDA_PATH").or_else(|_| env::var("CUDAToolkit_ROOT")) {
        let base = PathBuf::from(cuda_path);
        let candidates = if cfg!(target_os = "windows") {
            vec![base.join("lib").join("x64"), base.join("lib")]
        } else {
            vec![base.join("lib64"), base.join("lib")]
        };
        for cand in candidates {
            if cand.exists() {
                return Some(cand);
            }
        }
    }

    if !cfg!(target_os = "windows") {
        let default_linux = Path::new("/usr/local/cuda/lib64");
        if default_linux.exists() {
            return Some(default_linux.to_path_buf());
        }
    }
    None
}

fn static_lib_exists(dir: &Path, name: &str) -> bool {
    dir.join(format!("lib{name}.a")).exists() || dir.join(format!("{name}.lib")).exists()
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(curust_has_native_bridge)");
    println!("cargo::rustc-check-cfg=cfg(curust_has_cuda)");

    println!("cargo:rerun-if-env-changed=CURUST_ENABLE_CUDA");
    println!("cargo:rerun-if-env-changed=CURUST_REQUIRE_CUDA");
    println!("cargo:rerun-if-env-changed=CURUST_CUDA_ARCHITECTURES");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CUDAToolkit_ROOT");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let native_dir = manifest_dir.join("native");

    for rel in [
        "CMakeLists.txt",
        "bridge/CMakeLists.txt",
        "bridge/include/curust_ffi.h",
        "bridge/src/curust_bridge_internal.h",
        "bridge/src/curust_bridge.cpp",
        "cuda/CMakeLists.txt",
        "cuda/include/curust_kernels.cuh",
        "cuda/kernels/vector_ops.cu",
    ] {
        println!("cargo:rerun-if-changed={}", native_dir.join(rel).display());
    }

    let require_cuda =
        env_flag_enabled("CURUST_REQUIRE_CUDA") || env::var("CARGO_FEATURE_CUDA").is_ok();
    if env_flag_disabled("CURUST_ENABLE_CUDA") {
        if require_cuda {
            panic!("CURUST_REQUIRE_CUDA/cuda feature is set, but CURUST_ENABLE_CUDA=OFF.");
        }
        println!("cargo:warning=CuRust: CUDA disabled via CURUST_ENABLE_CUDA; building in CPU-only mode.");
        return;
    }

    let native_cmake = native_dir.join("CMakeLists.txt");
    if !native_cmake.exists() {
        panic!(
            "CuRust native CMake project is missing at {}. Packaged crate is incomplete.",
            native_cmake.display()
        );
    }

    let has_cmake = command_exists("cmake");
    let has_nvcc_in_cuda_path = env::var("CUDA_PATH")
        .or_else(|_| env::var("CUDAToolkit_ROOT"))
        .map(|p| {
            let bin = PathBuf::from(p).join("bin");
            if cfg!(target_os = "windows") {
                bin.join("nvcc.exe").exists()
            } else {
                bin.join("nvcc").exists()
            }
        })
        .unwrap_or(false);
    let has_nvcc = command_exists("nvcc") || has_nvcc_in_cuda_path;

    if !has_cmake || !has_nvcc {
        if require_cuda {
            panic!(
                "CuRust CUDA build required, but prerequisites are missing (cmake={has_cmake}, nvcc/CUDA_PATH={has_nvcc})."
            );
        }
        println!(
            "cargo:warning=CuRust: CUDA toolkit or CMake not detected (cmake={has_cmake}, nvcc={has_nvcc}); building curust-cuda-backend in CPU-only stub mode."
        );
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out_dir.join("native-build");

    let mut cmake_cfg = Command::new("cmake");
    cmake_cfg
        .arg("-S")
        .arg(&native_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCURUST_ENABLE_CUDA=ON")
        .arg("-DCURUST_REQUIRE_CUDA=ON")
        .arg("-DCURUST_BUILD_TESTS=OFF")
        .arg("-DCMAKE_BUILD_TYPE=Release");

    if let Ok(archs) = env::var("CURUST_CUDA_ARCHITECTURES") {
        if !archs.trim().is_empty() {
            cmake_cfg.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={}", archs.trim()));
        }
    }

    let cfg_status = cmake_cfg
        .status()
        .expect("Failed to invoke cmake configure");
    if !cfg_status.success() {
        panic!("CMake configure failed for CuRust native bridge.");
    }

    let build_status = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--config")
        .arg("Release")
        .arg("--parallel")
        .status()
        .expect("Failed to invoke cmake build");
    if !build_status.success() {
        panic!("CMake build failed for CuRust native bridge.");
    }

    let search_dirs = [
        build_dir.join("bridge"),
        build_dir.join("bridge").join("Release"),
        build_dir.join("cuda"),
        build_dir.join("cuda").join("Release"),
    ];
    let mut found_bridge = false;
    let mut found_kernels = false;
    for sub in &search_dirs {
        if sub.exists() {
            println!("cargo:rustc-link-search=native={}", sub.display());
            if static_lib_exists(sub, "curust_bridge") {
                found_bridge = true;
            }
            if static_lib_exists(sub, "curust_cuda_kernels") {
                found_kernels = true;
            }
        }
    }

    if !found_bridge || !found_kernels {
        panic!(
            "CMake build did not produce expected static libraries under {} (curust_bridge={found_bridge}, curust_cuda_kernels={found_kernels}).",
            build_dir.display()
        );
    }

    if let Some(cuda_lib) = find_cuda_lib_dir() {
        println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    }

    println!("cargo:rustc-link-lib=static=curust_bridge");
    println!("cargo:rustc-link-lib=static=curust_cuda_kernels");
    println!("cargo:rustc-link-lib=cudart");

    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=stdc++");
    } else if cfg!(target_os = "macos") {
        println!("cargo:rustc-link-lib=c++");
    }

    println!("cargo:rustc-cfg=curust_has_native_bridge");
    println!("cargo:rustc-cfg=curust_has_cuda");
}
