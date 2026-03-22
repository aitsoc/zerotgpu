use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct CacheArtifact {
    pub key: String,
    pub storage_path: String,
}

#[derive(Default)]
pub struct AotCache {
    l1: HashMap<String, CacheArtifact>,
    l2: HashMap<String, CacheArtifact>,
}

impl AotCache {
    pub fn get(&self, key: &str) -> Option<&CacheArtifact> {
        self.l1.get(key).or_else(|| self.l2.get(key))
    }

    pub fn put_l1(&mut self, artifact: CacheArtifact) {
        self.l1.insert(artifact.key.clone(), artifact);
    }

    pub fn put_l2(&mut self, artifact: CacheArtifact) {
        self.l2.insert(artifact.key.clone(), artifact);
    }

    pub fn materialize_local(&mut self, key: &str, root: impl AsRef<Path>) -> CacheArtifact {
        let mut path = PathBuf::from(root.as_ref());
        let _ = fs::create_dir_all(&path);
        path.push(format!("{key}.aot"));
        let _ = fs::write(&path, format!("aot artifact key={key}\n"));
        let artifact = CacheArtifact {
            key: key.into(),
            storage_path: path.display().to_string(),
        };
        self.put_l1(artifact.clone());
        artifact
    }
}
