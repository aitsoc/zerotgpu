use std::sync::Arc;
use std::time::Duration;

use zerotgpu::{AdaptScheduler, GpuSize, MockClock, UserTier};

#[tokio::main]
async fn main() {
    let scheduler = Arc::new(AdaptScheduler::new(MockClock::default()));
    tokio::spawn(AdaptScheduler::run_loop(scheduler.clone()));

    let rx = scheduler
        .submit(
            "demo-user",
            "image-gen",
            UserTier::Pro,
            GpuSize::Large,
            20.0,
        )
        .await
        .expect("submit should succeed");

    let slot = tokio::time::timeout(Duration::from_secs(1), rx)
        .await
        .expect("dispatch timeout")
        .expect("slot channel closed");

    println!(
        "job={} slice={} cuda={} timeout={}s",
        slot.job_id, slot.slice_id, slot.cuda_visible, slot.timeout_secs
    );
}
