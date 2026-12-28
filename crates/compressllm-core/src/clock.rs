//! Injectable wall clock.
//!
//! Anything that stamps time (retention expiry, GC grace, blob creation) reads a [`Clock`] so a
//! host can supply its own source and tests can control time. The default is the system clock.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A source of wall-clock time in nanoseconds since the Unix epoch.
pub trait Clock: Send + Sync {
    fn now_ns(&self) -> u64;
}

/// The operating system's real-time clock.
///
/// On `wasm32` targets this returns `0` because `std::time::SystemTime::now()` is unavailable
/// without host bindings; prefer [`ManualClock`] or a host-injected [`Clock`] on `wasm32`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_ns(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }
}

/// A clock that only moves when told to. For tests and deterministic replays.
#[derive(Debug, Default)]
pub struct ManualClock(AtomicU64);

impl ManualClock {
    pub fn new(start_ns: u64) -> Self {
        Self(AtomicU64::new(start_ns))
    }

    pub fn set(&self, ns: u64) {
        self.0.store(ns, Ordering::SeqCst);
    }

    pub fn advance(&self, ns: u64) {
        self.0.fetch_add(ns, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn now_ns(&self) -> u64 {
        self.0.load(Ordering::SeqCst)
    }
}

/// Gap added when the inner clock has not advanced, in nanoseconds (one microsecond).
const MONOTONIC_STEP_NS: u64 = 1_000;

/// A clock whose readings never repeat and never go backwards, whatever the inner clock does.
///
/// A reading is the inner time, or one microsecond past the previous reading when the inner clock
/// has not moved on (or stepped back). Blob and turn timestamps then order the way the turns
/// arrived. This is the default clock of a session.
pub struct MonotonicClock {
    inner: Arc<dyn Clock>,
    last_ns: AtomicU64,
}

impl MonotonicClock {
    /// Wraps `inner`.
    pub fn new(inner: Arc<dyn Clock>) -> Self {
        Self {
            inner,
            last_ns: AtomicU64::new(0),
        }
    }

    /// Wraps the system clock.
    pub fn system() -> Self {
        Self::new(Arc::new(SystemClock))
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::system()
    }
}

impl std::fmt::Debug for MonotonicClock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MonotonicClock")
            .field("last_ns", &self.last_ns.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl Clock for MonotonicClock {
    fn now_ns(&self) -> u64 {
        let now = self.inner.now_ns();
        let mut last = self.last_ns.load(Ordering::Acquire);
        loop {
            let next = now.max(last.saturating_add(MONOTONIC_STEP_NS));
            match self.last_ns.compare_exchange_weak(
                last,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return next,
                Err(actual) => last = actual,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_clock_is_after_2020_and_manual_clock_moves_only_when_told() {
        #[cfg(not(target_arch = "wasm32"))]
        assert!(SystemClock.now_ns() > 1_577_836_800_000_000_000);
        #[cfg(target_arch = "wasm32")]
        assert_eq!(SystemClock.now_ns(), 0);
        let c = ManualClock::new(10);
        assert_eq!(c.now_ns(), 10);
        c.advance(5);
        assert_eq!(c.now_ns(), 15);
        c.set(1);
        assert_eq!(c.now_ns(), 1);
    }

    #[test]
    fn monotonic_clock_never_repeats_or_steps_back() {
        let manual = Arc::new(ManualClock::new(5_000));
        let c = MonotonicClock::new(manual.clone());
        let a = c.now_ns();
        let b = c.now_ns();
        assert_eq!(a, 5_000);
        assert_eq!(
            b,
            a + MONOTONIC_STEP_NS,
            "a stalled clock moves by a microsecond"
        );
        manual.set(1);
        assert!(c.now_ns() > b, "a clock that steps back does not");
        manual.set(1_000_000);
        assert_eq!(
            c.now_ns(),
            1_000_000,
            "a clock that jumps ahead is followed"
        );
        #[cfg(not(target_arch = "wasm32"))]
        {
            let sys = MonotonicClock::system();
            let mut prev = sys.now_ns();
            assert!(prev > 1_700_000_000_000_000_000, "real time");
            for _ in 0..1_000 {
                let n = sys.now_ns();
                assert!(n > prev);
                prev = n;
            }
        }
    }
}
