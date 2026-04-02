use anyhow::Result;
use std::collections::HashSet;
use tokio::sync::RwLock;

use crate::container_runtime::PodmanRuntime;

#[derive(Default)]
pub struct ImageManager {
    cached: RwLock<HashSet<String>>,
}

impl ImageManager {
    pub async fn ensure_image_exists(&self, image_ref: &str) -> Result<()> {
        let is_cached = self.cached.read().await.contains(image_ref);
        if is_cached {
            return Ok(());
        }

        // Pull the image
        PodmanRuntime::pull_image(image_ref).await?;

        // Add to cache
        self.cached.write().await.insert(image_ref.to_string());
        Ok(())
    }

    pub async fn clear_cache(&self) {
        self.cached.write().await.clear();
    }
}
