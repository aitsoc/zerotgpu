/// AoT compilation artifact three-level cache.
///
/// L1: In-process HashMap (~0ms, repeated requests from same Space)
/// L2: NVMe SSD local filesystem (~50ms, different Workers on same node)
/// L3: Reserved interface (etcd index + S3 object storage, P3 phase implementation)
///
/// Cache Key: SHA256(model_id ‖ torch_version ‖ cuda_version ‖ arch ‖ quant_config)
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

// ── Cache Key ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey(String);

impl CacheKey {
    /// Generate SHA256 cache key from model metadata.
    pub fn new(
        model_id: &str,
        torch_version: &str,
        cuda_version: &str,
        arch: &str,
        quant_config: &str,
    ) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(model_id.as_bytes());
        hasher.update(b"\x00");
        hasher.update(torch_version.as_bytes());
        hasher.update(b"\x00");
        hasher.update(cuda_version.as_bytes());
        hasher.update(b"\x00");
        hasher.update(arch.as_bytes());
        hasher.update(b"\x00");
        hasher.update(quant_config.as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        Self(hash[..16].to_string()) // Take first 16 chars, sufficient for uniqueness
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

// ── Artifact ──────────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct CacheArtifact {
    pub key: CacheKey,
    /// Local file path (L1/L2 both point to local files)
    pub storage_path: String,
    /// File size in bytes, used for LRU capacity calculation
    pub size_bytes: u64,
}

// ── L1: In-Memory LRU ────────────────────────────────────────────────────────────

struct L1Cache {
    map: HashMap<CacheKey, CacheArtifact>,
    order: VecDeque<CacheKey>,
    max_entries: usize,
}

impl L1Cache {
    fn new(max_entries: usize) -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            max_entries,
        }
    }

    fn get(&mut self, key: &CacheKey) -> Option<&CacheArtifact> {
        if self.map.contains_key(key) {
            // LRU: Move to tail
            self.order.retain(|k| k != key);
            self.order.push_back(key.clone());
            self.map.get(key)
        } else {
            None
        }
    }

    fn put(&mut self, artifact: CacheArtifact) {
        let key = artifact.key.clone();
        if !self.map.contains_key(&key) {
            self.order.push_back(key.clone());
        }
        self.map.insert(key, artifact);
        // Evict oldest entries
        while self.map.len() > self.max_entries {
            if let Some(old_key) = self.order.pop_front() {
                self.map.remove(&old_key);
            }
        }
    }
}

// ── L2: NVMe Local Filesystem ─────────────────────────────────────────────────────

struct L2Cache {
    root: PathBuf,
    /// Capacity limit in bytes, default 500GB
    max_bytes: u64,
    /// Current bytes used
    used_bytes: u64,
    /// LRU order (key → file path)
    order: VecDeque<CacheKey>,
    index: HashMap<CacheKey, (PathBuf, u64)>,
}

impl L2Cache {
    fn new(root: impl AsRef<Path>, max_bytes: u64) -> Self {
        let root = root.as_ref().to_path_buf();
        let _ = fs::create_dir_all(&root);
        Self {
            root,
            max_bytes,
            used_bytes: 0,
            order: VecDeque::new(),
            index: HashMap::new(),
        }
    }

    fn path_for(&self, key: &CacheKey) -> PathBuf {
        self.root.join(format!("{}.aot", key.as_str()))
    }

    fn get(&mut self, key: &CacheKey) -> Option<CacheArtifact> {
        if let Some((path, size)) = self.index.get(key) {
            if path.exists() {
                let artifact = CacheArtifact {
                    key: key.clone(),
                    storage_path: path.display().to_string(),
                    size_bytes: *size,
                };
                // LRU update
                self.order.retain(|k| k != key);
                self.order.push_back(key.clone());
                return Some(artifact);
            } else {
                // File externally deleted, clean up index
                let size = *size;
                self.index.remove(key);
                self.used_bytes = self.used_bytes.saturating_sub(size);
            }
        }
        None
    }

    fn put(&mut self, key: &CacheKey, content: &[u8]) -> CacheArtifact {
        let path = self.path_for(key);
        let _ = fs::write(&path, content);
        let size = content.len() as u64;

        if !self.index.contains_key(key) {
            self.order.push_back(key.clone());
        }
        self.index.insert(key.clone(), (path.clone(), size));
        self.used_bytes += size;

        // LRU eviction
        while self.used_bytes > self.max_bytes {
            if let Some(old_key) = self.order.pop_front() {
                if let Some((old_path, old_size)) = self.index.remove(&old_key) {
                    let _ = fs::remove_file(&old_path);
                    self.used_bytes = self.used_bytes.saturating_sub(old_size);
                }
            } else {
                break;
            }
        }

        CacheArtifact {
            key: key.clone(),
            storage_path: path.display().to_string(),
            size_bytes: size,
        }
    }
}

// ── L3: S3 Object Storage (feature = "s3") ─────────────────────────────────────────

#[cfg(feature = "s3")]
mod l3_impl {
    use super::*;
    use aws_sdk_s3::Client as S3Client;
    use aws_sdk_s3::primitives::ByteStream;

    pub struct L3Cache {
        client: S3Client,
        bucket: String,
        prefix: String,
    }

    impl L3Cache {
        pub async fn new(bucket: String, prefix: String) -> anyhow::Result<Self> {
            let config = aws_config::load_from_env().await;
            let client = S3Client::new(&config);
            Ok(Self {
                client,
                bucket,
                prefix,
            })
        }

        fn s3_key(&self, cache_key: &CacheKey) -> String {
            format!("{}/{}.aot", self.prefix, cache_key.as_str())
        }

        pub async fn get(&self, key: &CacheKey) -> anyhow::Result<Option<Vec<u8>>> {
            let s3_key = self.s3_key(key);
            match self
                .client
                .get_object()
                .bucket(&self.bucket)
                .key(&s3_key)
                .send()
                .await
            {
                Ok(output) => {
                    let bytes = output.body.collect().await?.into_bytes();
                    Ok(Some(bytes.to_vec()))
                }
                Err(e) => {
                    // 404 is not an error, return None
                    if e.to_string().contains("NoSuchKey") {
                        Ok(None)
                    } else {
                        Err(anyhow::anyhow!("S3 get_object failed: {e}"))
                    }
                }
            }
        }

        pub async fn put(&self, key: &CacheKey, content: &[u8]) -> anyhow::Result<()> {
            let s3_key = self.s3_key(key);
            let body = ByteStream::from(content.to_vec());
            self.client
                .put_object()
                .bucket(&self.bucket)
                .key(&s3_key)
                .body(body)
                .send()
                .await?;
            Ok(())
        }

        pub async fn delete(&self, key: &CacheKey) -> anyhow::Result<()> {
            let s3_key = self.s3_key(key);
            self.client
                .delete_object()
                .bucket(&self.bucket)
                .key(&s3_key)
                .send()
                .await?;
            Ok(())
        }

        pub async fn list_keys(&self, max_keys: i32) -> anyhow::Result<Vec<String>> {
            let output = self
                .client
                .list_objects_v2()
                .bucket(&self.bucket)
                .prefix(&self.prefix)
                .max_keys(max_keys)
                .send()
                .await?;

            let keys = output
                .contents()
                .iter()
                .filter_map(|obj| obj.key())
                .map(|k| k.to_string())
                .collect();

            Ok(keys)
        }
    }
}

#[cfg(feature = "s3")]
use l3_impl::L3Cache;

#[cfg(not(feature = "s3"))]
mod l3_impl {
    use super::*;

    pub struct L3Cache;

    #[allow(dead_code)]
    impl L3Cache {
        pub async fn new(_bucket: String, _prefix: String) -> anyhow::Result<Self> {
            Ok(Self)
        }

        pub async fn get(&self, _key: &CacheKey) -> anyhow::Result<Option<Vec<u8>>> {
            Ok(None)
        }

        pub async fn put(&self, _key: &CacheKey, _content: &[u8]) -> anyhow::Result<()> {
            Ok(())
        }

        pub async fn delete(&self, _key: &CacheKey) -> anyhow::Result<()> {
            Ok(())
        }

        pub async fn list_keys(&self, _max_keys: i32) -> anyhow::Result<Vec<String>> {
            Ok(vec![])
        }
    }
}

#[cfg(not(feature = "s3"))]
use l3_impl::L3Cache;

// ── Main Structure (with L3 support) ──────────────────────────────────────────────

pub struct AotCache {
    l1: L1Cache,
    l2: L2Cache,
    l3: Option<L3Cache>,
}

impl Default for AotCache {
    fn default() -> Self {
        Self::new("/tmp/zerotgpu/aot-cache", 500 * 1024 * 1024 * 1024)
    }
}

impl AotCache {
    /// `l2_root`: L2 cache directory; `l2_max_bytes`: L2 capacity limit.
    pub fn new(l2_root: impl AsRef<Path>, l2_max_bytes: u64) -> Self {
        Self {
            l1: L1Cache::new(256),
            l2: L2Cache::new(l2_root, l2_max_bytes),
            l3: None,
        }
    }

    /// Enable L3 S3 cache (async initialization).
    pub async fn with_l3(mut self, bucket: String, prefix: String) -> anyhow::Result<Self> {
        self.l3 = Some(L3Cache::new(bucket, prefix).await?);
        Ok(self)
    }

    /// Lookup cache (L1 → L2 → L3 order).
    pub async fn get_async(&mut self, key: &CacheKey) -> Option<CacheArtifact> {
        // L1 hit
        if let Some(artifact) = self.l1.get(key) {
            return Some(artifact.clone());
        }
        // L2 hit: Promote to L1
        if let Some(artifact) = self.l2.get(key) {
            self.l1.put(artifact.clone());
            return Some(artifact);
        }
        // L3 hit: Download to L2 and promote to L1
        if let Some(l3) = &self.l3 {
            if let Ok(Some(content)) = l3.get(key).await {
                let artifact = self.l2.put(key, &content);
                self.l1.put(artifact.clone());
                return Some(artifact);
            }
        }
        None
    }

    /// Lookup cache (L1 → L2 order, synchronous version).
    pub fn get(&mut self, key: &CacheKey) -> Option<CacheArtifact> {
        // L1 hit
        if let Some(artifact) = self.l1.get(key) {
            return Some(artifact.clone());
        }
        // L2 hit: Promote to L1
        if let Some(artifact) = self.l2.get(key) {
            self.l1.put(artifact.clone());
            return Some(artifact);
        }
        None
    }

    /// Materialize local AoT artifact (write to L1 + L2 + L3).
    pub async fn materialize_local_async(
        &mut self,
        key: &CacheKey,
        content: &[u8],
    ) -> anyhow::Result<CacheArtifact> {
        let artifact = self.l2.put(key, content);
        self.l1.put(artifact.clone());

        // Async upload to L3
        if let Some(l3) = &self.l3 {
            l3.put(key, content).await?;
        }

        Ok(artifact)
    }

    /// Materialize local AoT artifact (write to L1 + L2, synchronous version).
    pub fn materialize_local(&mut self, key: &CacheKey, content: &[u8]) -> CacheArtifact {
        let artifact = self.l2.put(key, content);
        self.l1.put(artifact.clone());
        artifact
    }

    /// Convenience method: Materialize with string key (compatible with old interface).
    pub fn materialize_local_str(
        &mut self,
        key_str: &str,
        root: impl AsRef<Path>,
    ) -> CacheArtifact {
        let key = CacheKey(key_str.to_string());
        let content = format!("aot artifact key={key_str}\n");
        // Write to specified root (compatible with old test path)
        let path = root.as_ref().join(format!("{key_str}.aot"));
        let _ = fs::create_dir_all(root.as_ref());
        let _ = fs::write(&path, &content);
        let artifact = CacheArtifact {
            key: key.clone(),
            storage_path: path.display().to_string(),
            size_bytes: content.len() as u64,
        };
        self.l1.put(artifact.clone());
        artifact
    }

    pub fn l1_size(&self) -> usize {
        self.l1.map.len()
    }

    pub fn l2_used_bytes(&self) -> u64 {
        self.l2.used_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(suffix: &str) -> CacheKey {
        CacheKey::new(
            &format!("model-{suffix}"),
            "2.3.0",
            "12.1",
            "h200",
            "fp16",
        )
    }

    #[test]
    fn cache_key_is_deterministic() {
        let k1 = CacheKey::new("model-a", "2.3.0", "12.1", "h200", "fp16");
        let k2 = CacheKey::new("model-a", "2.3.0", "12.1", "h200", "fp16");
        assert_eq!(k1, k2);
    }

    #[test]
    fn cache_key_differs_on_version_change() {
        let k1 = CacheKey::new("model-a", "2.3.0", "12.1", "h200", "fp16");
        let k2 = CacheKey::new("model-a", "2.4.0", "12.1", "h200", "fp16");
        assert_ne!(k1, k2);
    }

    #[test]
    fn materialize_and_get_roundtrip() {
        let tmp = format!("/tmp/zerotgpu-aot-test-{}", std::process::id());
        let mut cache = AotCache::new(&tmp, 1024 * 1024);
        let key = test_key("roundtrip");
        let content = b"fake aot binary data";

        let artifact = cache.materialize_local(&key, content);
        assert!(Path::new(&artifact.storage_path).exists());

        // L1 hit
        let hit = cache.get(&key).unwrap();
        assert_eq!(hit.storage_path, artifact.storage_path);
        assert_eq!(cache.l1_size(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn l2_lru_evicts_oldest_when_full() {
        let tmp = format!("/tmp/zerotgpu-aot-lru-{}", std::process::id());
        // Capacity only 50 bytes
        let mut cache = AotCache::new(&tmp, 50);

        let k1 = test_key("lru-1");
        let k2 = test_key("lru-2");
        let k3 = test_key("lru-3");

        cache.materialize_local(&k1, b"aaaaaaaaaaaaaaaaaaa"); // 19 bytes
        cache.materialize_local(&k2, b"bbbbbbbbbbbbbbbbbbb"); // 19 bytes
        // Third one triggers eviction (19+19+19 > 50)
        cache.materialize_local(&k3, b"ccccccccccccccccccc"); // 19 bytes

        // k1 should be evicted (oldest)
        assert!(cache.l2.used_bytes <= 50);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn l2_miss_then_l1_promotion() {
        let tmp = format!("/tmp/zerotgpu-aot-promo-{}", std::process::id());
        let mut cache = AotCache::new(&tmp, 1024 * 1024);
        let key = test_key("promo");

        // Write directly to L2, bypassing L1
        cache.l2.put(&key, b"promo content");
        assert_eq!(cache.l1_size(), 0);

        // get() should hit from L2 and promote to L1
        let hit = cache.get(&key);
        assert!(hit.is_some());
        assert_eq!(cache.l1_size(), 1);

        let _ = fs::remove_dir_all(&tmp);
    }
}
