use std::time::Instant;

use js_engine::gc_struct;

/// <https://w3c.github.io/hr-time/#dom-performance>
#[gc_struct]
pub(crate) struct Performance {
    /// The time origin `now()` measures elapsed time from.
    #[ignore_trace]
    time_origin: Instant,
}

impl Performance {
    pub(crate) fn new(time_origin: Instant) -> Self {
        Self { time_origin }
    }

    /// <https://w3c.github.io/hr-time/#dom-performance-now>
    pub(crate) fn now(&self) -> f64 {
        // The now() method MUST return the number of milliseconds in the
        // current high resolution time given this’s relevant global object (a
        // duration).
        self.time_origin.elapsed().as_secs_f64() * 1000.0
    }
}
