// SPDX-License-Identifier: AGPL-3.0-only

use super::*;
use spark_runtime::gpu::mock::MockGpuBackend;

const S: u64 = 7;

/// The real communicator: logs what actually ran. `.1` is the rank count
/// past the pair (0: the TP2 pair).
#[derive(Default)]
struct Log(Mutex<Vec<String>>, usize);

impl Log {
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.0.lock())
    }
    fn push(&self, s: String) -> Result<()> {
        self.0.lock().push(s);
        Ok(())
    }
}

impl CommBackend for Log {
    fn all_reduce(&self, ptr: u64, bytes: usize) -> Result<()> {
        self.push(format!("ar {ptr} {bytes}"))
    }
    fn all_reduce_async(&self, ptr: u64, bytes: usize, stream: u64) -> Result<()> {
        self.push(format!("ara {ptr} {bytes} {stream}"))
    }
    fn peer_exchange_async(&self, send: u64, recv: u64, bytes: usize, stream: u64) -> Result<()> {
        self.push(format!("px {send} {recv} {bytes} {stream}"))
    }
    /// A one-shot channel for payloads up to 128 bytes. "Enqueueing into
    /// the open capture" is logged; under the mock nothing replays it.
    fn all_reduce_capturable(&self, ptr: u64, bytes: usize, stream: u64) -> Result<bool> {
        if bytes > 128 {
            return Ok(false);
        }
        self.push(format!("cap {ptr} {bytes} {stream}"))?;
        Ok(true)
    }
    fn all_gather(&self, _: u64, _: u64, _: usize) -> Result<()> {
        Ok(())
    }
    fn reduce_scatter(&self, _: u64, _: u64, _: usize) -> Result<()> {
        Ok(())
    }
    fn broadcast(&self, ptr: u64, _: usize, _: usize) -> Result<()> {
        self.push(format!("bc {ptr}"))
    }
    fn barrier(&self) -> Result<()> {
        Ok(())
    }
    fn send_to(&self, _: u64, _: usize, _: usize, _: u64) -> Result<()> {
        Ok(())
    }
    fn recv_from(&self, _: u64, _: usize, _: usize, _: u64) -> Result<()> {
        Ok(())
    }
    fn gather_async(&self, base: u64, stride: i64, bytes: usize, stream: u64) -> Result<bool> {
        if !self.supports_gather_async(bytes) {
            return Ok(false);
        }
        self.push(format!("ga {base} {stride} {bytes} {stream}"))?;
        Ok(true)
    }
    fn supports_gather_async(&self, bytes: usize) -> bool {
        bytes <= 256
    }
    fn rank(&self) -> usize {
        0
    }
    fn world_size(&self) -> usize {
        self.1.max(2)
    }
}

/// A two-collective KDA-like run: TP reduce, then the MoE all-reduce.
fn layer(c: &dyn CommBackend) -> Result<()> {
    c.peer_exchange_async(1, 2, 64, S)?;
    c.all_reduce_async(3, 128, S)?;
    c.all_reduce(4, 32)
}

const EAGER: [&str; 3] = ["px 1 2 64 7", "ara 3 128 7", "ar 4 32"];

#[test]
fn warm_then_capture_then_replay_keeps_collective_order() {
    let (gpu, comm, pieces) = (
        MockGpuBackend::new(),
        Log::default(),
        VerifyPieces::default(),
    );
    let mut bodies = 0;
    for _ in 0..4 {
        pieces
            .run((0, 5, 0), &gpu, &comm, S, |c| {
                bodies += 1;
                layer(c)
            })
            .unwrap();
        // Eager, capture (collectives deferred to the replay) and replay all
        // hand the real communicator the same calls in the same order.
        assert_eq!(comm.take(), EAGER);
    }
    assert_eq!(
        bodies, 2,
        "eager warm-up, one capture pass, then replays only"
    );
}

#[test]
fn captured_steps_alternate_graphs_and_collectives() {
    let (gpu, comm) = (MockGpuBackend::new(), Log::default());
    let recorder = Recorder::new(&comm, &gpu, S);
    layer(&recorder).unwrap();
    let steps = recorder.finish().unwrap();
    let kinds: String = steps
        .iter()
        .map(|s| match s {
            Step::Graph(_) => 'g',
            Step::Op(_) => 'c',
        })
        .collect();
    assert_eq!(kinds, "gcgcgcg");
    assert!(comm.take().is_empty(), "nothing executes while capturing");
}

#[test]
fn unrecorded_collective_refuses_the_key_and_runs_eager() {
    let (gpu, comm, pieces) = (
        MockGpuBackend::new(),
        Log::default(),
        VerifyPieces::default(),
    );
    let mut bodies = 0;
    for _ in 0..4 {
        pieces
            .run((0, 3, 4), &gpu, &comm, S, |c| {
                bodies += 1;
                c.all_reduce_async(3, 128, S)?;
                c.broadcast(9, 4, 0)
            })
            .unwrap();
        // The failed capture pass executed nothing; its eager re-run did.
        assert_eq!(comm.take(), ["ara 3 128 7", "bc 9"]);
    }
    assert_eq!(bodies, 5, "warm, failed capture + eager, then eager");
}

#[test]
fn collective_on_another_stream_refuses() {
    let (gpu, comm) = (MockGpuBackend::new(), Log::default());
    let recorder = Recorder::new(&comm, &gpu, S);
    assert!(recorder.all_reduce_async(3, 128, S + 1).is_err());
    assert!(recorder.exchange_async(1, 2, 64, true, S).is_err());
}

#[test]
fn body_error_propagates_without_capture() {
    let (gpu, comm, pieces) = (
        MockGpuBackend::new(),
        Log::default(),
        VerifyPieces::default(),
    );
    let err = pieces.run((0, 2, 0), &gpu, &comm, S, |_| bail!("boom"));
    assert!(err.is_err());
}

#[test]
fn slots_replay_independently_until_cleared() {
    let (gpu, comm, pieces) = (
        MockGpuBackend::new(),
        Log::default(),
        VerifyPieces::default(),
    );
    let bodies = std::cell::Cell::new(0);
    let step = |slot| {
        pieces
            .run((slot, 5, 0), &gpu, &comm, S, |c| {
                bodies.set(bodies.get() + 1);
                layer(c)
            })
            .unwrap()
    };
    for _ in 0..3 {
        step(0);
        step(1);
    }
    assert_eq!(bodies.get(), 4, "each slot: warm-up, capture, replay");
    // A later request on either slot (no free-time invalidation) replays.
    step(0);
    step(1);
    assert_eq!(bodies.get(), 4);
    pieces.clear(&gpu);
    step(1);
    assert_eq!(bodies.get(), 5, "a clear restarts from the warm-up");
    assert_eq!(comm.take().len(), 9 * EAGER.len());
}

#[test]
fn over_budget_keys_stay_eager_until_cleared() {
    let (gpu, comm) = (MockGpuBackend::new(), Log::default());
    let pieces = VerifyPieces::with_budget(4); // one captured `layer` run: 4 graphs
    let bodies = std::cell::Cell::new(0);
    let step = |rows| {
        pieces
            .run((0, rows, 0), &gpu, &comm, S, |c| {
                bodies.set(bodies.get() + 1);
                layer(c)
            })
            .unwrap()
    };
    for _ in 0..3 {
        step(2);
        step(3);
    }
    assert_eq!(
        bodies.get(),
        5,
        "rows=2 captured; rows=3 over budget, eager"
    );
    assert_eq!(comm.take().len(), 6 * EAGER.len());
    pieces.clear(&gpu);
    step(3);
    step(3);
    step(3);
    assert_eq!(
        bodies.get(),
        7,
        "room freed: rows=3 warms, captures, replays"
    );
}

#[test]
fn capturable_collectives_stay_in_the_graph() {
    let (gpu, comm) = (MockGpuBackend::new(), Log::default());
    let mut recorder = Recorder::new(&comm, &gpu, S);
    recorder.capture_collectives = true;
    layer(&recorder).unwrap();
    // A 4 KiB reduce is past the channel: it splits like the default.
    recorder.all_reduce_async(5, 4096, S).unwrap();
    let steps = recorder.finish().unwrap();
    let kinds: String = steps
        .iter()
        .map(|s| match s {
            Step::Graph(_) => 'g',
            Step::Op(_) => 'c',
        })
        .collect();
    // The exchange, the blocking reduce and the large reduce split; the
    // 128-byte async reduce went into the open graph.
    assert_eq!(kinds, "gcgcgcg");
    assert_eq!(comm.take(), ["cap 3 128 7"]);
}

#[test]
fn gathers_split_and_replay_and_unserved_ones_decline() {
    let (gpu, comm, pieces) = (
        MockGpuBackend::new(),
        Log::default(),
        VerifyPieces::default(),
    );
    let body = |c: &dyn CommBackend| -> Result<()> {
        ensure!(c.gather_async(8, -16, 16, S)?);
        // Past the communicator's size: declined, the caller's fallback runs.
        ensure!(!c.gather_async(9, 512, 512, S)?);
        c.all_reduce(4, 32)
    };
    for _ in 0..4 {
        pieces.run((0, 2, 0), &gpu, &comm, S, body).unwrap();
        assert_eq!(comm.take(), ["ga 8 -16 16 7", "ar 4 32"]);
    }
}

#[test]
fn the_glm_verify_captures_collectives_on_the_chain_only() {
    for (world, captured) in [(0, false), (4, true)] {
        let (gpu, comm, pieces) = (
            MockGpuBackend::new(),
            Log(Mutex::default(), world),
            VerifyPieces::default(),
        );
        for _ in 0..2 {
            pieces.run((0, 5, 0), &gpu, &comm, S, layer).unwrap();
            comm.take();
        }
        // The capture pass's replay: the one-shot went into the graph on
        // the chain and splits on the pair.
        let replay = ["px 1 2 64 7", "ar 4 32"];
        pieces.run((0, 5, 0), &gpu, &comm, S, layer).unwrap();
        if captured {
            assert_eq!(comm.take(), replay, "world {world}");
        } else {
            assert_eq!(comm.take(), EAGER, "world {world}");
        }
    }
}

#[test]
fn capturable_collectives_replay_the_rest_eagerly() {
    let (gpu, comm) = (MockGpuBackend::new(), Log::default());
    let pieces: Pieces<PieceKey> = Pieces::new("decode", "(k)", 600, true);
    let mut bodies = 0;
    let mut run = |want: &[&str]| {
        pieces
            .run_with((0, 1, 0), &gpu, Some(&comm), S, |c| {
                bodies += 1;
                layer(c.expect("TP run"))
            })
            .unwrap();
        assert_eq!(comm.take(), want);
    };
    run(&EAGER);
    // Capture records the one-shot in the graph, then the first replay runs
    // the split collectives around it.
    run(&["cap 3 128 7", "px 1 2 64 7", "ar 4 32"]);
    run(&["px 1 2 64 7", "ar 4 32"]);
    assert_eq!(bodies, 2);
}

#[test]
fn without_a_communicator_a_run_is_one_graph() {
    let gpu = MockGpuBackend::new();
    // Budget 1: one single-graph capture fills it.
    let pieces: Pieces<PieceKey> = Pieces::new("decode", "(k)", 1, false);
    let bodies = std::cell::Cell::new(0);
    let step = |rows| {
        pieces
            .run_with((0, rows, 0), &gpu, None, S, |c| {
                assert!(c.is_none(), "TP1 layers see no communicator");
                bodies.set(bodies.get() + 1);
                Ok(())
            })
            .unwrap()
    };
    for _ in 0..3 {
        step(1);
    }
    assert_eq!(bodies.get(), 2, "warm-up, capture, replay");
    for _ in 0..3 {
        step(2);
    }
    assert_eq!(
        bodies.get(),
        5,
        "the budget holds one graph: rows=2 stays eager"
    );
}

#[test]
fn lru_evicts_coldest_entry_after_warm_threshold() {
    let gpu = MockGpuBackend::new();
    // Budget 2: holds two 1-graph entries.
    let pieces: Pieces<PieceKey> = Pieces::new("dsv41", "(k)", 2, false).with_lru_eviction();
    let bodies = std::cell::Cell::new(0);
    let step = |rows| {
        pieces
            .run_with((0, rows, 0), &gpu, None, S, |_| {
                bodies.set(bodies.get() + 1);
                Ok(())
            })
            .unwrap()
    };
    // Warm + capture rows=1 and rows=2 (fills budget = 2).
    step(1);
    step(1);
    step(2);
    step(2);
    assert_eq!(bodies.get(), 4);
    assert_eq!(cached(&pieces.cache.lock().entries), 2);
    // Touch rows=1 so rows=2 becomes the LRU victim.
    step(1);
    assert_eq!(bodies.get(), 4, "rows=1 replays without running body");
    // Transient rows=3: 1st and 2nd visits run eager without evicting hot entries.
    let syncs_before = gpu.sync_count();
    step(3);
    step(3);
    assert_eq!(bodies.get(), 6);
    assert_eq!(gpu.sync_count(), syncs_before);
    // 3rd visit proves rows=3 is recurring: captures rows=3 and evicts rows=2 after stream sync.
    step(3);
    assert_eq!(bodies.get(), 7, "rows=3 captured on 3rd visit");
    assert_eq!(gpu.sync_count(), syncs_before + 1);
    assert_eq!(cached(&pieces.cache.lock().entries), 2);
    // Both rows=1 (hot) and rows=3 (newly captured) now replay; rows=2 was evicted.
    step(1);
    step(3);
    assert_eq!(bodies.get(), 7);
    step(2);
    assert_eq!(bodies.get(), 8, "evicted rows=2 restarts from warm");
}

#[test]
fn lru_zero_budget_stays_eager() {
    let gpu = MockGpuBackend::new();
    let pieces: Pieces<PieceKey> = Pieces::new("dsv41", "(k)", 0, false).with_lru_eviction();
    let bodies = std::cell::Cell::new(0);
    for _ in 0..5 {
        pieces
            .run_with((0, 1, 0), &gpu, None, S, |_| {
                bodies.set(bodies.get() + 1);
                Ok(())
            })
            .unwrap();
    }
    assert_eq!(bodies.get(), 5);
    assert_eq!(cached(&pieces.cache.lock().entries), 0);
}
