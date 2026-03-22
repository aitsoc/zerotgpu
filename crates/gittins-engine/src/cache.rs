use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct PriorityCache {
    inner: Arc<Mutex<Inner>>,
}

struct Inner {
    ttl: Duration,
    capacity: usize,
    order: VecDeque<String>,
    values: HashMap<String, (f64, Instant)>,
}

impl PriorityCache {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                ttl,
                capacity,
                order: VecDeque::new(),
                values: HashMap::new(),
            })),
        }
    }

    pub fn get(&self, key: &str) -> Option<f64> {
        let mut guard = self.inner.lock().unwrap();
        let ttl = guard.ttl;
        match guard.values.get(key).copied() {
            Some((value, ts)) if ts.elapsed() <= ttl => Some(value),
            Some(_) => {
                guard.values.remove(key);
                None
            }
            None => None,
        }
    }

    pub fn put(&self, key: String, value: f64) {
        let mut guard = self.inner.lock().unwrap();
        if !guard.values.contains_key(&key) {
            guard.order.push_back(key.clone());
        }
        guard.values.insert(key, (value, Instant::now()));
        while guard.values.len() > guard.capacity {
            if let Some(old) = guard.order.pop_front() {
                guard.values.remove(&old);
            }
        }
    }
}
