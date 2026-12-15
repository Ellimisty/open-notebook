use crate::model::Workspace;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CitationKind {
    Source,
    Note,
    Insight,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Citation {
    pub kind: CitationKind,
    pub key: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CitationTarget {
    Source(String),
    Note(String),
    Insight(String),
}

pub fn citation_key(id: &str) -> &str {
    id.rsplit_once(':').map(|(_, key)| key).unwrap_or(id)
}

pub fn extract_citations(text: &str) -> Vec<Citation> {
    let mut citations = Vec::new();
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let after_open = &rest[open + 1..];
        let Some(close) = after_open.find(']') else {
            break;
        };
        let inner = &after_open[..close];
        if let Some((kind, key)) = inner.split_once(':') {
            let kind = match kind.trim() {
                "source" => Some(CitationKind::Source),
                "note" => Some(CitationKind::Note),
                "insight" => Some(CitationKind::Insight),
                _ => None,
            };
            if let Some(kind) = kind {
                let key = key.trim().to_string();
                if !key.is_empty()
                    && !citations
                        .iter()
                        .any(|citation: &Citation| citation.kind == kind && citation.key == key)
                {
                    citations.push(Citation { kind, key });
                }
            }
        }
        rest = &after_open[close + 1..];
    }
    citations
}

pub fn resolve_citation(workspace: &Workspace, citation: &Citation) -> Option<CitationTarget> {
    match citation.kind {
        CitationKind::Source => resolve_id(&citation.key, "source", |id| {
            workspace.sources.contains_key(id)
        })
        .map(CitationTarget::Source),
        CitationKind::Note => {
            resolve_id(&citation.key, "note", |id| workspace.notes.contains_key(id))
                .map(CitationTarget::Note)
        }
        CitationKind::Insight => resolve_id(&citation.key, "source_insight", |id| {
            workspace.source_insights.contains_key(id)
        })
        .map(CitationTarget::Insight),
    }
}

fn resolve_id(key: &str, table: &str, exists: impl Fn(&str) -> bool) -> Option<String> {
    if exists(key) {
        return Some(key.to_string());
    }
    let prefixed = format!("{table}:{key}");
    if exists(&prefixed) {
        return Some(prefixed);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Note, NoteType, Source};

    #[test]
    fn extracts_unique_citations() {
        let citations =
            extract_citations("Evidence [source:abc] and more [note:xyz]; repeat [source:abc].");
        assert_eq!(citations.len(), 2);
        assert_eq!(citations[0].kind, CitationKind::Source);
        assert_eq!(citations[1].key, "xyz");
    }

    #[test]
    fn resolves_prefixed_and_unprefixed_ids() {
        let mut workspace = Workspace::default();
        let mut legacy = Source::new("Legacy".into(), "text".into(), None, None);
        legacy.id = "source:legacy".into();
        let note = Note::new("N".into(), "text".into(), NoteType::Human, None);
        let note_id = note.id.clone();
        workspace.sources.insert(legacy.id.clone(), legacy);
        workspace.notes.insert(note_id.clone(), note);

        assert_eq!(
            resolve_citation(
                &workspace,
                &Citation {
                    kind: CitationKind::Source,
                    key: "legacy".into()
                }
            ),
            Some(CitationTarget::Source("source:legacy".into()))
        );
        assert_eq!(
            resolve_citation(
                &workspace,
                &Citation {
                    kind: CitationKind::Note,
                    key: note_id.clone()
                }
            ),
            Some(CitationTarget::Note(note_id))
        );
    }
}
