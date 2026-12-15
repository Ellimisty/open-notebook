use anyhow::{Context, Result, anyhow};
use reqwest::blocking::Client;
use scraper::{Html, Selector};
use std::fs;
use std::io::Read;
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
        "docx" => extract_docx(path)?,
        "epub" => extract_epub(path)?,
        other => {
            return Err(anyhow!(
                "unsupported file type '.{other}'. Text, Markdown, HTML, CSV, JSON, PDF, DOCX and EPUB are currently supported"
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

const MAX_ARCHIVE_MEMBER_BYTES: u64 = 12 * 1024 * 1024;
const MAX_ARCHIVE_TEXT_BYTES: usize = 64 * 1024 * 1024;

fn extract_docx(path: &Path) -> Result<String> {
    let file =
        fs::File::open(path).with_context(|| format!("failed to open DOCX {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("failed to read DOCX archive {}", path.display()))?;
    let mut output = String::new();
    for member in [
        "word/document.xml",
        "word/footnotes.xml",
        "word/endnotes.xml",
        "word/comments.xml",
    ] {
        let Ok(entry) = archive.by_name(member) else {
            continue;
        };
        let xml = read_archive_member(entry, member)?;
        push_limited_archive_text(&mut output, &extract_ooxml_text(&xml));
        output.push('\n');
    }
    if output.trim().is_empty() {
        Err(anyhow!(
            "no extractable document text found in DOCX {}",
            path.display()
        ))
    } else {
        Ok(output)
    }
}

fn extract_epub(path: &Path) -> Result<String> {
    let file =
        fs::File::open(path).with_context(|| format!("failed to open EPUB {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .with_context(|| format!("failed to read EPUB archive {}", path.display()))?;
    let mut output = String::new();
    for index in 0..archive.len() {
        let entry = archive
            .by_index(index)
            .with_context(|| format!("failed to read EPUB member {index}"))?;
        let name = entry.name().to_lowercase();
        if !(name.ends_with(".xhtml") || name.ends_with(".html") || name.ends_with(".htm")) {
            continue;
        }
        let html = read_archive_member(entry, &name)?;
        let (_, text) = html_to_text(&html);
        if !text.trim().is_empty() {
            push_limited_archive_text(&mut output, &text);
            output.push_str("\n\n");
        }
        if output.len() >= MAX_ARCHIVE_TEXT_BYTES {
            break;
        }
    }
    if output.trim().is_empty() {
        Err(anyhow!(
            "no extractable HTML content found in EPUB {}",
            path.display()
        ))
    } else {
        Ok(output)
    }
}

fn push_limited_archive_text(output: &mut String, text: &str) {
    let remaining = MAX_ARCHIVE_TEXT_BYTES.saturating_sub(output.len());
    if remaining == 0 {
        return;
    }
    let mut end = text.len().min(remaining);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    output.push_str(&text[..end]);
}

fn read_archive_member<R: Read>(entry: R, name: &str) -> Result<String> {
    let mut bytes = Vec::new();
    entry
        .take(MAX_ARCHIVE_MEMBER_BYTES)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read archive member {name}"))?;
    String::from_utf8(bytes).with_context(|| format!("archive member {name} is not valid UTF-8"))
}

fn extract_ooxml_text(xml: &str) -> String {
    let mut output = String::new();
    let mut position = 0;
    while position < xml.len() {
        let remaining = &xml[position..];
        if remaining.starts_with("<w:t")
            && remaining
                .chars()
                .nth(4)
                .is_some_and(|character| character == '>' || character.is_whitespace())
        {
            let Some(open_end) = remaining.find('>') else {
                break;
            };
            let text_start = position + open_end + 1;
            let Some(close_start) = xml[text_start..].find("</w:t>") else {
                break;
            };
            let text_end = text_start + close_start;
            output.push_str(&unescape_xml(&xml[text_start..text_end]));
            position = text_end + "</w:t>".len();
        } else if remaining.starts_with("</w:p>") {
            output.push('\n');
            position += "</w:p>".len();
        } else {
            position += remaining
                .chars()
                .next()
                .expect("remaining input is non-empty")
                .len_utf8();
        }
    }
    output
}

fn unescape_xml(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut position = 0;
    while position < input.len() {
        let remaining = &input[position..];
        if let Some(entity) = remaining.strip_prefix("&lt;") {
            output.push('<');
            position += remaining.len() - entity.len();
        } else if let Some(entity) = remaining.strip_prefix("&gt;") {
            output.push('>');
            position += remaining.len() - entity.len();
        } else if let Some(entity) = remaining.strip_prefix("&quot;") {
            output.push('"');
            position += remaining.len() - entity.len();
        } else if let Some(entity) = remaining.strip_prefix("&apos;") {
            output.push('\'');
            position += remaining.len() - entity.len();
        } else if let Some(entity) = remaining.strip_prefix("&amp;") {
            output.push('&');
            position += remaining.len() - entity.len();
        } else if remaining.starts_with("&#") {
            let Some(end) = remaining.find(';') else {
                output.push('&');
                position += 1;
                continue;
            };
            let entity = &remaining[2..end];
            let value = if let Some(hex) = entity
                .strip_prefix('x')
                .or_else(|| entity.strip_prefix('X'))
            {
                u32::from_str_radix(hex, 16).ok()
            } else {
                entity.parse::<u32>().ok()
            };
            if let Some(character) = value.and_then(char::from_u32) {
                output.push(character);
                position += end + 1;
            } else {
                output.push('&');
                position += 1;
            }
        } else {
            let character = remaining
                .chars()
                .next()
                .expect("remaining input is non-empty");
            output.push(character);
            position += character.len_utf8();
        }
    }
    output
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
    fn ooxml_extraction_preserves_text_paragraphs_and_entities() {
        let xml = r#"<w:document><w:body><w:p><w:r><w:t>Hello &amp; welcome</w:t></w:r></w:p><w:p><w:r><w:t xml:space="preserve">Second line &#8212; done</w:t></w:r></w:p></w:body></w:document>"#;
        let text = extract_ooxml_text(xml);
        assert!(text.contains("Hello & welcome"));
        assert!(text.contains("Second line — done"));
        assert!(text.contains('\n'));
    }

    #[test]
    fn extracts_docx_archives() {
        let path =
            std::env::temp_dir().join(format!("open-notebook-test-{}.docx", uuid::Uuid::new_v4()));
        let file = std::fs::File::create(&path).expect("create test docx");
        let mut writer = zip::ZipWriter::new(file);
        writer
            .start_file(
                "word/document.xml",
                zip::write::SimpleFileOptions::default(),
            )
            .expect("start document member");
        use std::io::Write;
        writer
            .write_all(
                br#"<w:document><w:body><w:p><w:r><w:t>Archived DOCX text</w:t></w:r></w:p></w:body></w:document>"#,
            )
            .expect("write document member");
        writer.finish().expect("finish test docx");
        let text = extract_docx(&path).expect("extract test docx");
        let _ = std::fs::remove_file(path);
        assert!(text.contains("Archived DOCX text"));
    }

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
