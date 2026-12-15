use crate::model::Workspace;
use unicode_segmentation::UnicodeSegmentation;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchResultKind {
    Source,
    Note,
    Insight,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub kind: SearchResultKind,
    pub item_id: String,
    pub title: String,
    pub snippet: String,
    pub score: f32,
}

pub fn tokenize(text: &str) -> Vec<String> {
    text.unicode_words()
        .filter_map(|word| {
            let normalized = word.to_lowercase();
            if normalized
                .chars()
                .any(|character| character.is_alphanumeric())
            {
                Some(normalized)
            } else {
                None
            }
        })
        .collect()
}

pub fn lexical_search(workspace: &Workspace, query: &str, limit: usize) -> Vec<SearchResult> {
    let terms = tokenize(query);
    if terms.is_empty() {
        return Vec::new();
    }

    let mut results = Vec::new();
    for source in workspace.sources.values() {
        let score = lexical_score(&terms, &source.title, &source.full_text);
        if score > 0.0 {
            results.push(SearchResult {
                kind: SearchResultKind::Source,
                item_id: source.id.clone(),
                title: source.title.clone(),
                snippet: make_snippet(&source.full_text, &terms),
                score,
            });
        }
    }
    for note in workspace.notes.values() {
        let score = lexical_score(&terms, &note.title, &note.content);
        if score > 0.0 {
            results.push(SearchResult {
                kind: SearchResultKind::Note,
                item_id: note.id.clone(),
                title: note.title.clone(),
                snippet: make_snippet(&note.content, &terms),
                score,
            });
        }
    }
    for insight in workspace.source_insights.values() {
        let source_title = workspace
            .sources
            .get(&insight.source_id)
            .map(|source| source.title.as_str())
            .unwrap_or("Source insight");
        let score = lexical_score(&terms, &insight.insight_type, &insight.content);
        if score > 0.0 {
            results.push(SearchResult {
                kind: SearchResultKind::Insight,
                item_id: insight.id.clone(),
                title: format!("{} — {}", source_title, insight.insight_type),
                snippet: make_snippet(&insight.content, &terms),
                score,
            });
        }
    }
    results.sort_by(|left, right| right.score.total_cmp(&left.score));
    results.truncate(limit);
    results
}

fn lexical_score(terms: &[String], title: &str, content: &str) -> f32 {
    let title_tokens = tokenize(title);
    let content_tokens = tokenize(content);
    let mut score = 0.0;
    for term in terms {
        score += 4.0 * title_tokens.iter().filter(|token| *token == term).count() as f32;
        score += content_tokens.iter().filter(|token| *token == term).count() as f32;
    }
    if content_tokens.is_empty() {
        score
    } else {
        score / (content_tokens.len() as f32).sqrt().max(1.0)
    }
}

fn make_snippet(content: &str, terms: &[String]) -> String {
    let lower = content.to_lowercase();
    let position = terms
        .iter()
        .filter_map(|term| lower.find(term))
        .min()
        .unwrap_or(0);
    let start = position.saturating_sub(100);
    let end = (position + 260).min(content.len());
    let mut snippet = content
        .get(start..end)
        .unwrap_or(content)
        .trim()
        .replace('\n', " ");
    if end < content.len() {
        snippet.push('…');
    }
    snippet
}

pub fn cosine_similarity(left: &[f32], right: &[f32]) -> f32 {
    if left.is_empty() || right.is_empty() || left.len() != right.len() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut left_norm = 0.0;
    let mut right_norm = 0.0;
    for index in 0..left.len() {
        dot += left[index] * right[index];
        left_norm += left[index] * left[index];
        right_norm += right[index] * right[index];
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm.sqrt() * right_norm.sqrt())
    }
}

pub fn vector_search(
    workspace: &Workspace,
    query_embedding: &[f32],
    limit: usize,
) -> Vec<SearchResult> {
    let mut results = Vec::new();
    for source in workspace.sources.values() {
        let mut best = 0.0f32;
        let mut best_content = "";
        for chunk in &source.chunks {
            let score = cosine_similarity(query_embedding, &chunk.embedding);
            if score > best {
                best = score;
                best_content = chunk.content.as_str();
            }
        }
        if best > 0.0 {
            results.push(SearchResult {
                kind: SearchResultKind::Source,
                item_id: source.id.clone(),
                title: source.title.clone(),
                snippet: best_content.chars().take(280).collect(),
                score: best,
            });
        }
    }
    for note in workspace.notes.values() {
        let score = cosine_similarity(query_embedding, &note.embedding);
        if score > 0.0 {
            results.push(SearchResult {
                kind: SearchResultKind::Note,
                item_id: note.id.clone(),
                title: note.title.clone(),
                snippet: note.content.chars().take(280).collect(),
                score,
            });
        }
    }
    for insight in workspace.source_insights.values() {
        let score = cosine_similarity(query_embedding, &insight.embedding);
        if score > 0.0 {
            let source_title = workspace
                .sources
                .get(&insight.source_id)
                .map(|source| source.title.as_str())
                .unwrap_or("Source insight");
            results.push(SearchResult {
                kind: SearchResultKind::Insight,
                item_id: insight.id.clone(),
                title: format!("{} — {}", source_title, insight.insight_type),
                snippet: insight.content.chars().take(280).collect(),
                score,
            });
        }
    }
    results.sort_by(|left, right| right.score.total_cmp(&left.score));
    results.truncate(limit);
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Note, NoteType, Source};

    #[test]
    fn lexical_search_finds_source_and_note() {
        let mut workspace = Workspace::default();
        let source = Source::new(
            "Rust systems".into(),
            "Rust memory safety and ownership".into(),
            None,
            None,
        );
        let note = Note::new(
            "Ownership".into(),
            "Ownership prevents data races".into(),
            NoteType::Human,
            None,
        );
        workspace.sources.insert(source.id.clone(), source);
        workspace.notes.insert(note.id.clone(), note);
        let results = lexical_search(&workspace, "ownership", 10);
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn cosine_similarity_is_one_for_identical_vectors() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 0.001);
    }
}
