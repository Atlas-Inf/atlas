// SPDX-License-Identifier: AGPL-3.0-only

#[path = "../build_cache.rs"]
mod build_cache;

use std::path::PathBuf;

use build_cache::CacheKeyInputs;

struct Fixture {
    root: PathBuf,
    workspace: PathBuf,
    source: PathBuf,
    compat: PathBuf,
    cache: PathBuf,
    flags: Vec<String>,
}

impl Fixture {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "atlas-kernel-cache-test-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let workspace = root.join("repo");
        let kernels = workspace.join("kernels/common");
        std::fs::create_dir_all(&kernels).unwrap();
        std::fs::write(kernels.join("leaf.h"), "#define LEAF 1\n").unwrap();
        std::fs::write(
            kernels.join("inner.cuh"),
            "#include \"leaf.h\"\n#define INNER LEAF\n",
        )
        .unwrap();
        let source = kernels.join("kernel.cu");
        std::fs::write(&source, "#include \"inner.cuh\"\n__global__ void k() {}\n").unwrap();
        let compat = workspace.join("crates/atlas-kernels/hip/compat");
        std::fs::create_dir_all(&compat).unwrap();
        std::fs::write(compat.join("cuda_bf16.h"), "// compat\n").unwrap();
        let cache = root.join("cache");
        Self {
            root,
            workspace,
            source,
            compat,
            cache,
            flags: vec!["-O3".to_string()],
        }
    }

    fn inputs(&self) -> CacheKeyInputs<'_> {
        CacheKeyInputs {
            source: &self.source,
            workspace_root: &self.workspace,
            mirror_root: None,
            include_paths: &[],
            compat_dir: Some(&self.compat),
            compiler_id: Some("hipcc test"),
            target_os: "linux",
            output_ext: "co",
            arch: "gfx1151",
            extra_flags: &self.flags,
            extra_nvcc_flags: None,
            no_strict: false,
            is_hip: true,
        }
    }

    fn key(&self) -> String {
        build_cache::compute_key(&self.inputs())
            .unwrap()
            .unwrap()
            .key
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn variant_key(inputs: &CacheKeyInputs<'_>) -> String {
    build_cache::compute_key(inputs).unwrap().unwrap().key
}

#[test]
fn key_is_deterministic() {
    let f = Fixture::new("stable");
    assert_eq!(f.key(), f.key());
}

#[test]
fn key_invalidates_on_every_compile_input() {
    let f = Fixture::new("invalidate");
    let base = f.key();
    let original = std::fs::read_to_string(&f.source).unwrap();

    std::fs::write(&f.source, original.clone() + "// edit\n").unwrap();
    assert_ne!(base, f.key());
    std::fs::write(&f.source, original).unwrap();

    let header = f.workspace.join("kernels/common/leaf.h");
    let header_original = std::fs::read_to_string(&header).unwrap();
    std::fs::write(&header, "#define LEAF 2\n").unwrap();
    assert_ne!(base, f.key());
    std::fs::write(&header, header_original).unwrap();

    let compat = f.compat.join("cuda_bf16.h");
    let compat_original = std::fs::read_to_string(&compat).unwrap();
    std::fs::write(&compat, "// compat edit\n").unwrap();
    assert_ne!(base, f.key());
    std::fs::write(&compat, compat_original).unwrap();

    let mut one = f.inputs();
    one.arch = "gfx1150";
    assert_ne!(base, variant_key(&one));
    one.arch = "gfx1151";
    one.compiler_id = Some("hipcc other");
    assert_ne!(base, variant_key(&one));
    one.compiler_id = Some("hipcc test");
    one.extra_nvcc_flags = Some("-DTEST=1");
    assert_ne!(base, variant_key(&one));
    one.extra_nvcc_flags = None;
    one.no_strict = true;
    assert_ne!(base, variant_key(&one));
    one.no_strict = false;
    one.target_os = "windows";
    assert_ne!(base, variant_key(&one));

    let reverse = vec!["-B".to_string(), "-A".to_string()];
    let mut ordered = f.inputs();
    ordered.extra_flags = &reverse;
    assert_ne!(base, variant_key(&ordered));
}

#[test]
fn unknown_compiler_fails_closed() {
    let f = Fixture::new("fail-closed");
    for compiler in [None, Some("")] {
        let mut inputs = f.inputs();
        inputs.compiler_id = compiler;
        assert!(build_cache::compute_key(&inputs).unwrap().is_none());
    }
}

#[test]
fn workspace_deps_include_transitive_headers() {
    let f = Fixture::new("deps");
    let result = build_cache::compute_key(&f.inputs()).unwrap().unwrap();
    for rel in [
        "kernels/common/kernel.cu",
        "kernels/common/inner.cuh",
        "kernels/common/leaf.h",
        "crates/atlas-kernels/hip/compat/cuda_bf16.h",
    ] {
        let expected = f.workspace.join(rel).canonicalize().unwrap();
        assert!(result.workspace_deps.contains(&expected), "missing {rel}");
    }
}

#[test]
fn atomic_round_trip_and_corruption_guards() {
    let f = Fixture::new("roundtrip");
    let compiled = f.root.join("compiled.co");
    let dst = f.root.join("restored.co");
    std::fs::write(&compiled, b"kernel bytes").unwrap();
    build_cache::store_atomic(&f.cache, "0123456789abcdef", "co", &compiled).unwrap();
    assert!(build_cache::try_restore(
        &f.cache,
        "0123456789abcdef",
        "co",
        &dst
    ));
    assert_eq!(std::fs::read(&dst).unwrap(), b"kernel bytes");

    let empty = f.root.join("empty.co");
    std::fs::write(&empty, b"").unwrap();
    build_cache::store_atomic(&f.cache, "fedcba9876543210", "co", &empty).unwrap();
    assert!(!build_cache::try_restore(
        &f.cache,
        "fedcba9876543210",
        "co",
        &dst
    ));

    let corrupt = build_cache::cache_path(&f.cache, "aaaaaaaaaaaaaaaa", "co");
    std::fs::create_dir_all(corrupt.parent().unwrap()).unwrap();
    std::fs::write(&corrupt, b"").unwrap();
    assert!(!build_cache::try_restore(
        &f.cache,
        "aaaaaaaaaaaaaaaa",
        "co",
        &dst
    ));
    for entry in std::fs::read_dir(corrupt.parent().unwrap()).unwrap() {
        let name = entry.unwrap().file_name();
        assert!(!name.to_string_lossy().contains(".tmp."));
    }
}

#[test]
fn concurrent_store_is_atomic() {
    let f = Fixture::new("concurrent");
    let compiled = f.root.join("compiled.co");
    std::fs::write(&compiled, b"same bytes").unwrap();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                for _ in 0..10 {
                    build_cache::store_atomic(&f.cache, "1122334455667788", "co", &compiled)
                        .unwrap();
                }
            });
        }
    });
    let dst = f.root.join("restored.co");
    assert!(build_cache::try_restore(
        &f.cache,
        "1122334455667788",
        "co",
        &dst
    ));
    assert_eq!(std::fs::read(&dst).unwrap(), b"same bytes");
    let shard = build_cache::cache_path(&f.cache, "1122334455667788", "co");
    for entry in std::fs::read_dir(shard.parent().unwrap()).unwrap() {
        let name = entry.unwrap().file_name();
        assert!(!name.to_string_lossy().contains(".tmp."));
    }
}

#[test]
fn cache_path_uses_two_character_shard() {
    let _ = build_cache::default_cache_dir();
    let path = build_cache::cache_path(PathBuf::from("/tmp/cache").as_path(), "abcdef", "co");
    assert!(path.ends_with(PathBuf::from("ab").join("abcdef.co")));
}
