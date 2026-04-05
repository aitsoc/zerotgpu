/// Bounded ring buffer for task events to prevent unbounded memory growth.
use std::collections::VecDeque;

use proto_definitions::scheduler::TaskEvent;
use tracing::debug;

pub const MAX_EVENTS_PER_JOB: usize = 1000;
pub const EVENT_TTL_SECS: f64 = 86400.0; // 24 hours

/// Event buffer that keeps the most recent MAX_EVENTS_PER_JOB events and evicts expired entries.
#[derive(Clone, Debug)]
pub struct EventBuffer {
    events: VecDeque<(f64, TaskEvent)>, // (timestamp, event)
    max_size: usize,
}

impl EventBuffer {
    pub fn new() -> Self {
        Self {
            events: VecDeque::with_capacity(MAX_EVENTS_PER_JOB),
            max_size: MAX_EVENTS_PER_JOB,
        }
    }

    /// Push a new event and evict the oldest one when capacity is exceeded.
    pub fn push(&mut self, event: TaskEvent, timestamp: f64) {
        if self.events.len() >= self.max_size {
            if let Some((ts, removed_event)) = self.events.pop_front() {
                debug!(
                    old_event_kind = %removed_event.kind,
                    age_secs = timestamp - ts,
                    "Evicted old event to make room in buffer"
                );
            }
        }
        self.events.push_back((timestamp, event));
    }

    /// Return non-expired events within the retention window.
    pub fn get_active(&self, now: f64) -> Vec<TaskEvent> {
        self.events
            .iter()
            .filter(|(ts, _)| {
                let age = now - ts;
                (0.0..=EVENT_TTL_SECS).contains(&age)
            })
            .map(|(_, e)| e.clone())
            .collect()
    }

    /// Return all stored events, including entries close to expiry.
    pub fn get_all(&self) -> Vec<TaskEvent> {
        self.events.iter().map(|(_, e)| e.clone()).collect()
    }

    /// Return true when the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// Return the current number of stored events.
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Remove every event from the buffer.
    pub fn clear(&mut self) {
        self.events.clear();
    }

    /// Remove expired events.
    pub fn cleanup_expired(&mut self, now: f64) {
        let before = self.events.len();

        // Expired events are removed from the front of the deque.
        while let Some((ts, _)) = self.events.front() {
            if now - ts > EVENT_TTL_SECS {
                self.events.pop_front();
            } else {
                break;
            }
        }

        let after = self.events.len();
        if after < before {
            debug!(
                removed_count = before - after,
                remaining = after,
                "Cleaned up expired events"
            );
        }
    }
}

impl Default for EventBuffer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_max_events_respected() {
        let mut buf = EventBuffer::new();

        // Insert more events than the configured capacity.
        for i in 0..MAX_EVENTS_PER_JOB + 100 {
            let evt = TaskEvent {
                job_id: "test".into(),
                seq: i as u64,
                kind: "test".into(),
                message: format!("Event {}", i),
                emitted_at_secs: i as f64,
            };
            buf.push(evt, i as f64);
        }

        // The buffer must never exceed MAX_EVENTS_PER_JOB.
        assert!(buf.events.len() <= MAX_EVENTS_PER_JOB);
        // The latest MAX_EVENTS_PER_JOB events should be retained.
        assert_eq!(buf.events.len(), MAX_EVENTS_PER_JOB);
    }

    #[test]
    fn test_ttl_filtering() {
        let mut buf = EventBuffer::new();

        // Add events with different timestamps.
        let now = 1000.0_f64;
        for i in 0..10 {
            let evt = TaskEvent {
                job_id: "test".into(),
                seq: i as u64,
                kind: format!("event_{}", i),
                message: format!("Event {}", i),
                emitted_at_secs: now - (i as f64 * 10000.0), // One event every 10,000 seconds.
            };
            buf.push(evt, now - (i as f64 * 10000.0));
        }

        // Only events from the last 24 hours should be returned.
        let active = buf.get_active(now);
        assert!(active.len() <= 10); // Some events may have already exceeded the TTL.

        for evt in &active {
            let idx = evt.seq as usize;
            let evt_time = now - (idx as f64 * 10000.0);
            assert!(now - evt_time <= EVENT_TTL_SECS);
        }
    }

    #[test]
    fn test_cleanup_expired() {
        let mut buf = EventBuffer::new();

        let now = 100000.0_f64;

        // Add both expired and valid events.
        for i in 0..5 {
            buf.push(
                TaskEvent {
                    job_id: "test".into(),
                    seq: i as u64,
                    kind: "old".into(),
                    message: format!("Old {}", i),
                    emitted_at_secs: 0.0, // Intentionally very old.
                },
                0.0,
            );
        }

        for i in 5..10 {
            buf.push(
                TaskEvent {
                    job_id: "test".into(),
                    seq: i as u64,
                    kind: "new".into(),
                    message: format!("New {}", i),
                    emitted_at_secs: now - 3600.0, // One hour old and still valid.
                },
                now - 3600.0,
            );
        }

        assert_eq!(buf.len(), 10);
        buf.cleanup_expired(now);

        // The five expired events should be removed.
        assert_eq!(buf.len(), 5);

        // Only the recent events should remain.
        for evt in buf.get_all() {
            assert_eq!(evt.kind, "new");
        }
    }
}
