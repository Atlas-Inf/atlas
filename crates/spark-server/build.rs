// SPDX-License-Identifier: AGPL-3.0-only

fn main() {
    if std::env::var("CARGO_FEATURE_INTEL").is_ok() {
        let manifest = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
        let intel_dir = manifest
            .parent()
            .unwrap()
            .join("spark-runtime/intel");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", intel_dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/intel/oneapi/compiler/latest/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/intel/oneapi/mkl/latest/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
    }
}
