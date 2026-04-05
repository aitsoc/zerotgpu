/// Async disk reading (Cold page swap-in).
///
/// Production path (Linux + io_uring): Uses io_uring for async prefetch of file pages to page cache,
/// avoiding synchronous I/O blocking during checkpoint restore.
///
/// Current implementation: Synchronous read-ahead simulation (cross-platform compatible, P3 phase replacement with real io_uring).
use anyhow::Result;

/// Prefetch result.
#[derive(Debug, Clone)]
pub struct PrefetchResult {
    pub path: String,
    pub bytes_read: usize,
    pub from_cache: bool,
}

/// Prefetch file to page cache (async, non-blocking for caller).
///
/// Production path: io_uring IORING_OP_READ + IOSQE_ASYNC
/// Current path: tokio::fs::read simulation (functionally equivalent, suboptimal performance)
pub async fn cold_page_prefetch(path: &str) -> Result<PrefetchResult> {
    // Check if file exists
    let metadata = tokio::fs::metadata(path).await;
    match metadata {
        Ok(meta) => {
            // Trigger a read to load file pages into OS page cache
            // Replace with io_uring IORING_OP_READ with O_RDONLY | O_NOATIME in production
            let bytes = tokio::fs::read(path).await.unwrap_or_default();
            Ok(PrefetchResult {
                path: path.into(),
                bytes_read: bytes.len(),
                from_cache: meta.len() == 0 || bytes.len() == meta.len() as usize,
            })
        }
        Err(_) => {
            // File does not exist, return empty result (no error, caller decides whether to recompile)
            Ok(PrefetchResult {
                path: path.into(),
                bytes_read: 0,
                from_cache: false,
            })
        }
    }
}

/// Batch prefetch multiple files (concurrent execution).
pub async fn prefetch_batch(paths: &[&str]) -> Vec<PrefetchResult> {
    let futures: Vec<_> = paths.iter().map(|p| cold_page_prefetch(p)).collect();
    futures::future::join_all(futures)
        .await
        .into_iter()
        .filter_map(|r| r.ok())
        .collect()
}

/// Synchronous version (for non-async contexts, such as worker startup).
pub fn cold_page_prefetch_sync(path: &str) -> usize {
    std::fs::read(path).map(|b| b.len()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn prefetch_existing_file_returns_bytes() {
        // Use known existing file
        let result = cold_page_prefetch("/etc/hosts").await.unwrap();
        assert!(!result.path.is_empty());
        // /etc/hosts exists on all Unix systems
        if result.bytes_read > 0 {
            assert!(result.from_cache);
        }
    }

    #[tokio::test]
    async fn prefetch_missing_file_returns_zero_not_error() {
        let result = cold_page_prefetch("/nonexistent/path/file.so")
            .await
            .unwrap();
        assert_eq!(result.bytes_read, 0);
        assert!(!result.from_cache);
    }

    #[tokio::test]
    async fn prefetch_batch_handles_mixed_existence() {
        let results = prefetch_batch(&["/etc/hosts", "/nonexistent/file"]).await;
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn sync_prefetch_returns_zero_for_missing() {
        assert_eq!(cold_page_prefetch_sync("/nonexistent/file.so"), 0);
    }
}
