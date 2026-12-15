use anyhow::{Context, Result, anyhow};
use reqwest::blocking::Client;
use scraper::{Html, Selector};
use std::fs;
use std::path::Path;
use std::time::Duration;

pub fn extract_file(path: &Path) -> Result<(String, String)> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_lowercase();
    let fallback_title = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("Untitled source")
        .to_string();
    let text = match extension.as_str() {
        "txt" | "md" | "markdown" | "csv" | "json" | "log" | "rs" | "py" | "js" | "ts" | "html"
        | "htm" => {
            let raw = fs::read_to_string(path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            if matches!(extension.as_str(), "html" | "htm") {
                html_to_text(&raw).0
            } else {
                raw
            }
        }
        "pdf" => pdf_extract::extract_text(path).map_err(|error| {
            anyhow!(
                "failed to extract PDF text from {}: {error}",
                path.display()
            )
        })?,
        other => {
            return Err(anyhow!(
                "unsupported file type '.{other}'. Text, Markdown, HTML, CSV, JSON and PDF are currently supported"
            ));
        }
    };
    let cleaned = normalize_whitespace(&text);
    if cleaned.trim().is_empty() {
        Err(anyhow!("no extractable text found in {}", path.display()))
    } else {
        Ok((fallback_title, cleaned))
    }
}

pub fn fetch_url(url: &str) -> Result<(String, String)> {
    validate_http_url(url)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(60))
        .connect_timeout(Duration::from_secs(15))
        .user_agent("OpenNotebookRust/0.1")
        .build()
        .context("failed to construct HTTP client")?;
    let response = client
        .get(url)
        .send()
        .with_context(|| format!("failed to fetch {url}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(anyhow!("{url} returned HTTP {status}"));
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_string();
    let body = response.text().context("failed to read URL response")?;
    if content_type.contains("html") || body.trim_start().starts_with('<') {
        let (title, text) = html_to_text(&body);
        Ok((
            if title.is_empty() {
                url.to_string()
            } else {
                title
            },
            text,
        ))
    } else {
        Ok((url.to_string(), normalize_whitespace(&body)))
    }
}

pub fn html_to_text(html: &str) -> (String, String) {
    let document = Html::parse_document(html);
    let title = Selector::parse("title")
        .ok()
        .and_then(|selector| document.select(&selector).next())
        .map(|element| element.text().collect::<String>().trim().to_string())
        .unwrap_or_default();
    let body_selector = Selector::parse("body").expect("valid body selector");
    let text = document
        .select(&body_selector)
        .next()
        .map(|body| {
            body.text()
                .map(str::trim)
                .filter(|part| !part.is_empty())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    (title, normalize_whitespace(&text))
}

pub fn normalize_whitespace(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut blank_lines = 0;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            blank_lines += 1;
            if blank_lines <= 2 {
                output.push('\n');
            }
        } else {
            blank_lines = 0;
            output.push_str(trimmed);
            output.push('\n');
        }
    }
    output.trim().to_string()
}

pub fn chunk_text(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let chunk_size = chunk_size.max(200);
    let overlap = overlap.min(chunk_size / 2);
    let characters = text.chars().collect::<Vec<_>>();
    if characters.len() <= chunk_size {
        return if text.trim().is_empty() {
            Vec::new()
        } else {
            vec![text.trim().to_string()]
        };
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < characters.len() {
        let end = (start + chunk_size).min(characters.len());
        let chunk = characters[start..end]
            .iter()
            .collect::<String>()
            .trim()
            .to_string();
        if !chunk.is_empty() {
            chunks.push(chunk);
        }
        if end == characters.len() {
            break;
        }
        start = end.saturating_sub(overlap);
    }
    chunks
}

pub fn validate_http_url(url: &str) -> Result<()> {
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err(anyhow!("URL must start with http:// or https://"));
    }
    if url.chars().any(char::is_whitespace) {
        return Err(anyhow!("URL must not contain whitespace"));
    }
    Ok(())
}

pub fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut truncated = text.chars().take(max_chars).collect::<String>();
    truncated.push_str("\n\n[Content truncated to fit the model context]");
    truncated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_overlap_without_empty_chunks() {
        let text = "a".repeat(1000);
        let chunks = chunk_text(&text, 300, 50);
        assert!(chunks.len() > 2);
        assert!(chunks.iter().all(|chunk| !chunk.is_empty()));
    }

    #[test]
    fn html_extraction_reads_title_and_text() {
        let (title, text) = html_to_text(
            "<html><head><title>Example</title></head><body><h1>Hello</h1><p>World</p></body></html>",
        );
        assert_eq!(title, "Example");
        assert!(text.contains("Hello"));
        assert!(text.contains("World"));
    }
}
