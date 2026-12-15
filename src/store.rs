use crate::model::Workspace;
use anyhow::{Context, Result};
use directories::ProjectDirs;
use std::fs;
use std::path::PathBuf;

pub struct Store {
    pub data: Workspace,
    path: PathBuf,
}

impl Store {
    pub fn load() -> Result<Self> {
        let path = storage_path()?;
        let data = if path.exists() {
            let bytes =
                fs::read(&path).with_context(|| format!("failed to read {}", path.display()))?;
            let mut workspace: Workspace = serde_json::from_slice(&bytes)
                .with_context(|| format!("failed to parse {}", path.display()))?;
            workspace.seed_defaults();
            workspace
        } else {
            Workspace::default()
        };
        let store = Self { data, path };
        store.save()?;
        Ok(store)
    }

    pub fn save(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        if self.path.exists() {
            let backup = self.path.with_extension("json.bak");
            let _ = fs::copy(&self.path, backup);
        }
        let bytes =
            serde_json::to_vec_pretty(&self.data).context("failed to serialize workspace")?;
        let temporary = self.path.with_extension("json.tmp");
        fs::write(&temporary, bytes)
            .with_context(|| format!("failed to write {}", temporary.display()))?;
        if self.path.exists() {
            fs::remove_file(&self.path)
                .with_context(|| format!("failed to replace {}", self.path.display()))?;
        }
        fs::rename(&temporary, &self.path)
            .with_context(|| format!("failed to move {}", temporary.display()))?;
        Ok(())
    }

    pub fn path(&self) -> &PathBuf {
        &self.path
    }
}

fn storage_path() -> Result<PathBuf> {
    if let Some(project) = ProjectDirs::from("com", "OpenNotebook", "OpenNotebookRust") {
        Ok(project.data_dir().join("workspace.json"))
    } else {
        Ok(std::env::current_dir()?.join("open-notebook-workspace.json"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_round_trips() {
        let workspace = Workspace::default();
        let bytes = serde_json::to_vec(&workspace).unwrap();
        let decoded: Workspace = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(decoded.schema_version, 1);
        assert!(!decoded.transformations.is_empty());
    }
}
