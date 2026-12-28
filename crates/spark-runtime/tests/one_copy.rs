// SPDX-License-Identifier: AGPL-3.0-only

//! OneCopy end to end: a rank whose machine has the index but not the shards
//! loads what the home loads, byte for byte. One test, in a process of its
//! own: where a rank reads from is set once.

#![cfg(unix)]

use spark_runtime::fast_weights::{
    FastSafetensorsLoader, SliceAxis, one_copy, with_deferred_slice,
};
use spark_runtime::gpu::mock::MockGpuBackend;
use spark_runtime::weights::{WeightLoader, WeightStore};
use std::path::{Path, PathBuf};

const EXPERT: &str = "layers.0.ffn.experts.0.w1.weight";

fn dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("atlas-one-copy-e2e-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A shard of U8 tensors `(name, rows, columns)`, each byte telling its place.
fn write_shard(path: &Path, seed: usize, tensors: &[(&str, usize, usize)]) {
    let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
    for &(name, rows, columns) in tensors {
        let at = data.len();
        data.extend((0..rows * columns).map(|i| (seed + i * 7 + i / 251) as u8));
        header.insert(
            name.into(),
            serde_json::json!({ "dtype": "U8", "shape": [rows, columns], "data_offsets": [at, data.len()] }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    std::fs::write(path, file).unwrap();
}

fn load(dir: &Path) -> (MockGpuBackend, WeightStore) {
    let gpu = MockGpuBackend::new();
    let mut loader = FastSafetensorsLoader::new();
    loader
        .host_decode_modules
        .insert(EXPERT.trim_end_matches(".weight").into());
    let store = loader.load(dir, &gpu, 0).unwrap();
    (gpu, store)
}

#[test]
fn a_rank_without_the_shards_loads_what_the_home_loads() {
    let (home, away) = (dir("home"), dir("away"));
    write_shard(
        &home.join("model-1.safetensors"),
        1,
        &[("a", 9, 1000), (EXPERT, 96, 512)],
    );
    write_shard(&home.join("model-2.safetensors"), 2, &[("b", 3, 77)]);
    let index = serde_json::json!({ "weight_map": {
        "a": "model-1.safetensors", EXPERT: "model-1.safetensors", "b": "model-2.safetensors",
    }});
    for d in [&home, &away] {
        std::fs::write(d.join("model.safetensors.index.json"), index.to_string()).unwrap();
    }
    // The away machine's own copy of a shard is read, not the home's.
    write_shard(&away.join("model-2.safetensors"), 5, &[("b", 3, 77)]);

    let addr = one_copy::serve(&home, "127.0.0.1:0".parse().unwrap()).unwrap();
    let (home_gpu, home_store) = load(&home);
    one_copy::fetch_missing(&away, addr).unwrap();
    let (away_gpu, away_store) = load(&away);

    let bytes = |gpu: &MockGpuBackend, store: &WeightStore, name: &str| {
        gpu.read_alloc(store.get(name).unwrap().ptr).unwrap()
    };
    assert_eq!(
        bytes(&home_gpu, &home_store, "a"),
        bytes(&away_gpu, &away_store, "a")
    );
    assert_ne!(
        bytes(&home_gpu, &home_store, "b"),
        bytes(&away_gpu, &away_store, "b")
    );

    for axis in [SliceAxis::Rows, SliceAxis::Cols] {
        for part in 0..4 {
            let slice = |store| {
                with_deferred_slice(store, EXPERT, 96, 512, axis, part, 4, |b| Ok(b.to_vec()))
                    .unwrap()
            };
            assert_eq!(slice(&home_store), slice(&away_store), "{axis:?} {part}");
        }
    }
    assert!(
        one_copy::fetch_missing(&home, addr).is_err(),
        "it is set once"
    );
    for d in [home, away] {
        std::fs::remove_dir_all(d).unwrap();
    }
}
