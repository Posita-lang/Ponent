use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Randomised multi-task stress with a value oracle: churn tasks
/// invalidate and re-get a small key space while the main task checks
/// every served value against the source it must equal, then drives a
/// deliberately panicking compute and asserts the poisoned key stays
/// poisoned.
///
/// Phase 3's `catch_unwind` (below) requires unwinding, so the crate
/// must not set `panic = "abort"` — `Cargo.toml`'s `[profile.release]`
/// deliberately does not, which is what keeps the release-mode run of
/// this test (and of the guard's own abort-free release behaviour)
/// meaningful.
///
/// The panic hook is scoped rather than global: phase 3 injects a panic
/// on purpose and catches it up to 40 times per `run_check` iteration,
/// and shuttle re-runs this closure dozens of times, so the un-muted
/// hook prints ~40 backtraces per iteration for panics that are the
/// expected outcome.  `QuietPanics` swaps in a no-op hook for phase 3
/// ONLY and restores the previous one through `Drop` — so a real
/// assertion failure inside the loop cannot leak a silent hook into a
/// later test, and every other phase keeps printing.  To debug a phase-3
/// failure, set `PONENT_NOISY_PANICS=1` to opt out of the swap.
struct QuietPanics {
    // Stored as an `Arc` so the filtered hook can delegate to it: only
    // the EXPECTED stress-injection panic is silenced; every other panic
    // (a real assertion failure in a concurrently running test) still
    // reaches the previous hook.  The old blanket no-op hook silenced
    // those too — under `cargo test -- --test-threads=8` a concurrent
    // test's real failure could vanish while phase 3 was running.
    prev: std::sync::Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send>,
    // Serializes the take/set hook swap process-wide: `cargo test` runs
    // tests on parallel threads, and two concurrent installs would
    // interleave — A takes the real hook, B takes A's no-op as "prev", and
    // whichever drops LAST leaves A's no-op installed for every
    // subsequent test, silencing legitimate panic output process-wide.
    // The guard is held for the whole struct lifetime (install → drop),
    // so concurrent phase-3 loops fully serialize around the swap.
    //
    // SHUTTLE CONSTRAINT: under `--features shuttle` every task runs on
    // ONE OS thread and this is a real OS-thread mutex — a contended
    // `lock()` here would BLOCK the runner, not yield to the scheduler.
    // Correct today only because no two shuttle tests install
    // concurrently (libtest serializes same-thread tests); if a second
    // shuttle test ever grows its own `QuietPanics`, the overlap becomes
    // a hang, so keep installs exclusive or switch to a
    // try-lock-or-skip shape.
    _lock: parking_lot::MutexGuard<'static, ()>,
}

static QUIET_PANICS_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

impl QuietPanics {
    fn install() -> Option<Self> {
        if std::env::var_os("PONENT_NOISY_PANICS").is_some() {
            return None;
        }
        // Lock BEFORE take_hook: the swap itself must already be exclusive.
        let lock = QUIET_PANICS_LOCK.lock();
        // `take_hook` returns the previously installed hook; there is no
        // other way to observe it, so this swap-and-restore is the only
        // shape available.
        let prev: std::sync::Arc<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send> =
            std::sync::Arc::from(std::panic::take_hook());
        let prev_hook = std::sync::Arc::clone(&prev);
        std::panic::set_hook(Box::new(move |info| {
            let msg = if let Some(s) = info.payload().downcast_ref::<&str>() {
                *s
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                s.as_str()
            } else {
                ""
            };
            // Only silence the expected stress-injection panic.
            if !msg.contains("stress panic injection") {
                prev_hook(info);
            }
        }));
        Some(Self { prev, _lock: lock })
    }
}

impl Drop for QuietPanics {
    fn drop(&mut self) {
        // Restore the previous hook through the Arc clone — set_hook
        // consumes, so the field would otherwise be moved out.
        let prev = std::sync::Arc::clone(&self.prev);
        std::panic::set_hook(Box::new(move |info| prev(info)));
        // `_lock` releases after the restore (field drop order: the local
        // `prev` clone above keeps `self.prev` intact, and `_lock` drops
        // last) — the next installer cannot interleave between set_hook
        // and unlock.
    }
}
#[test]
fn stress_random_concurrent_graph_oracle() {
    run_check_swept(|| {
        const STRESS_SLOTS: usize = 16;
        const PANIC_SLOT: usize = 15;

        static SRC: [AtomicU64; STRESS_SLOTS] = [const { AtomicU64::new(0) }; STRESS_SLOTS];
        static PANIC_FLAG: AtomicBool = AtomicBool::new(false);
        static OP_COUNTER: AtomicU64 = AtomicU64::new(0);
        static STOP: AtomicBool = AtomicBool::new(false);
        OP_COUNTER.store(0, Ordering::SeqCst);
        PANIC_FLAG.store(false, Ordering::SeqCst);
        // `STOP` is set at the end of a seed; without this reset the sweep's
        // seeds 2..=8 start with the churn thread already exited, silently
        // gutting the randomized interleaving coverage.
        STOP.store(false, Ordering::SeqCst);
        for s in &SRC {
            s.store(0, Ordering::SeqCst);
        }

        struct SrcQ;
        impl<'q, 'src: 'q> Query<'q, 'src> for SrcQ {
            type Storage = Owned;
            type Key = DKey;
            type Value = FpValue;
            type Cache = DefaultCache<DKey, Stored<'q, 'src, Self>>;
            fn descriptor() -> QueryDescriptor {
                QueryDescriptor::new("stress_src", "stress input query")
            }
            fn compute<S: Scheduler>(key: &DKey, _: &dyn QueryProvider<'q, 'src, S>) -> FpValue {
                let slot = key.0 % STRESS_SLOTS;
                if PANIC_FLAG.load(Ordering::SeqCst) && slot == PANIC_SLOT {
                    panic!("stress panic injection");
                }
                FpValue {
                    raw: format!("s{slot}_{}", SRC[slot].load(Ordering::SeqCst)),
                    semantic: SRC[slot].load(Ordering::SeqCst),
                }
            }
        }

        struct SumQ;
        impl<'q, 'src: 'q> Query<'q, 'src> for SumQ {
            type Storage = Owned;
            type Key = DKey;
            type Value = FpValue;
            type Cache = DefaultCache<DKey, Stored<'q, 'src, Self>>;
            fn descriptor() -> QueryDescriptor {
                QueryDescriptor::new("stress_sum", "stress sum query")
            }
            fn compute<S: Scheduler>(
                key: &DKey,
                provider: &dyn QueryProvider<'q, 'src, S>,
            ) -> FpValue {
                let slot = key.0 % STRESS_SLOTS;
                let a = query_get::<SrcQ, _>(provider, DKey(slot)).expect("sum reads src");
                let b = query_get::<SrcQ, _>(provider, DKey((slot + 1) % STRESS_SLOTS))
                    .expect("sum reads src");
                FpValue {
                    raw: format!("sum{slot}_{}", a.semantic + b.semantic),
                    semantic: a.semantic + b.semantic,
                }
            }
        }

        struct ChainQ;
        impl<'q, 'src: 'q> Query<'q, 'src> for ChainQ {
            type Storage = Owned;
            type Key = DKey;
            type Value = FpValue;
            type Cache = DefaultCache<DKey, Stored<'q, 'src, Self>>;
            fn descriptor() -> QueryDescriptor {
                QueryDescriptor::new("stress_chain", "stress recursive chain query")
            }
            fn compute<S: Scheduler>(
                key: &DKey,
                provider: &dyn QueryProvider<'q, 'src, S>,
            ) -> FpValue {
                let slot = key.0 / 100;
                let d = key.0 % 100;
                if d > 0 {
                    let inner = query_get::<ChainQ, _>(provider, DKey(slot * 100 + d - 1))
                        .expect("chain recurse");
                    FpValue {
                        raw: format!("c{slot}_{d}_{}", inner.semantic),
                        semantic: inner.semantic + 1,
                    }
                } else {
                    let src = query_get::<SrcQ, _>(provider, DKey(slot)).expect("chain base");
                    FpValue {
                        raw: format!("c{slot}_0_{}", src.semantic),
                        semantic: src.semantic,
                    }
                }
            }
        }

        let system = leak_system();
        let provider = leak_provider(system);
        let churn = shuttle::thread::spawn(move || {
            while !STOP.load(Ordering::SeqCst) {
                shuttle::thread::yield_now();
            }
        });
        shuttle::thread::yield_now();

        let mut local = 0usize;
        loop {
            let op = OP_COUNTER.fetch_add(1, Ordering::Relaxed);
            if op >= 200 {
                break;
            }
            let slot = ((op as usize).wrapping_mul(2654435761) + local) % STRESS_SLOTS;
            local = local.wrapping_add(1);
            match op % 10 {
                0..=3 => {
                    let v = system
                        .get::<SumQ>(DKey(slot), provider)
                        .expect("value phase must not error");
                    let hi = SRC[slot].load(Ordering::SeqCst)
                        + SRC[(slot + 1) % STRESS_SLOTS].load(Ordering::SeqCst);
                    assert!(
                        v.semantic <= hi,
                        "sum value must not exceed current sources: {v:?} vs {hi}"
                    );
                }
                4..=6 => {
                    let v = system
                        .get::<SrcQ>(DKey(slot), provider)
                        .expect("value phase must not error");
                    let hi = SRC[slot].load(Ordering::SeqCst);
                    assert!(
                        v.semantic <= hi,
                        "src value must not exceed current source: {v:?} vs {hi}"
                    );
                }
                7..=8 => {
                    let d = (op as usize % 4) as u64;
                    let v = system
                        .get::<ChainQ>(DKey(slot * 100 + d as usize), provider)
                        .expect("value phase must not error");
                    let hi = SRC[slot].load(Ordering::SeqCst) + d;
                    assert!(
                        v.semantic <= hi,
                        "chain value must not exceed current source + depth: {v:?} vs {hi}"
                    );
                }
                _ => {
                    if op % 20 >= 10 {
                        SRC[slot].fetch_add(1, Ordering::SeqCst);
                    }
                    system.invalidate::<SrcQ>(&DKey(slot));
                }
            }
        }

        for slot in 0..STRESS_SLOTS {
            system.invalidate::<SrcQ>(&DKey(slot));
        }
        for slot in 0..STRESS_SLOTS {
            let expect = SRC[slot].load(Ordering::SeqCst);
            let v = system.get::<SrcQ>(DKey(slot), provider).expect("src get");
            assert_eq!(v.semantic, expect, "quiesced src mismatch at slot {slot}");
            for d in 0..=3u64 {
                let expect_d = expect + d;
                let v = system
                    .get::<ChainQ>(DKey(slot * 100 + d as usize), provider)
                    .expect("chain get");
                assert_eq!(
                    v.semantic, expect_d,
                    "quiesced chain mismatch at slot {slot} depth {d}"
                );
            }
            let expect_sum = expect + SRC[(slot + 1) % STRESS_SLOTS].load(Ordering::SeqCst);
            let v = system.get::<SumQ>(DKey(slot), provider).expect("sum get");
            assert_eq!(
                v.semantic, expect_sum,
                "quiesced sum mismatch at slot {slot}"
            );
        }

        PANIC_FLAG.store(true, Ordering::SeqCst);
        system.invalidate::<SrcQ>(&DKey(PANIC_SLOT));
        // Phase 3 mutes the default hook: every iteration below panics
        // on purpose and catches it, and the backtrace for a panic that
        // IS the expected outcome is noise.  The guard restores the hook
        // on every exit path, including an assertion failure.
        let _quiet = QuietPanics::install();
        // Three iterations suffice: the first panics and poisons, the rest
        // re-enter the poison fast path (no recompute, no panic).  Each get
        // is step-metered under shuttle, so 40 bought nothing.
        for _ in 0..3 {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                system.get::<SrcQ>(DKey(PANIC_SLOT), provider)
            }));
            match r {
                Ok(Ok(_)) => panic!(
                    "poisoned slot served a value during the panic phase — the compute \
                     panicked, so a serve means either PANIC_FLAG was observed false or \
                     the panic did not poison the key"
                ),
                Ok(Err(e)) => {
                    assert!(
                        matches!(e, QueryError::Poisoned { .. }),
                        "panic-phase error must mention poisoning: {e:?}"
                    );
                }
                Err(_) => {}
            }
        }

        let v = system.get::<SrcQ>(DKey(0), provider).expect("liveness get");
        assert_eq!(v.semantic, SRC[0].load(Ordering::SeqCst));
        let poisoned = system.get::<SrcQ>(DKey(PANIC_SLOT), provider);
        assert!(
            poisoned.is_err(),
            "poisoned key must stay poisoned for the session: {poisoned:?}"
        );

        STOP.store(true, Ordering::SeqCst);
        churn.join().expect("churn thread panicked");
    });
}
