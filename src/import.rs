use anyhow::{Context, Result, anyhow};
use reqwest::blocking::Client;
use scraper::{Html, Selector};
use serde_json::Value;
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
    if is_youtube_url(url) {
        return fetch_youtube_transcript(&client, url)
            .with_context(|| format!("failed to extract a YouTube transcript from {url}"));
    }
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

pub fn is_youtube_url(url: &str) -> bool {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return false;
    };
    let Some(host) = parsed.host_str() else {
        return false;
    };
    host == "youtube.com"
        || host == "youtu.be"
        || host == "m.youtube.com"
        || host.ends_with(".youtube.com")
}

/// Extract the video id from watch, share, embed, and shorts URL shapes.
pub fn youtube_video_id(url: &str) -> Option<String> {
    let parsed = reqwest::Url::parse(url).ok()?;
    let host = parsed.host_str()?;
    if host == "youtu.be" {
        let id = parsed.path().trim_start_matches('/');
        return if id.len() >= 6 {
            Some(id.chars().take(32).collect())
        } else {
            None
        };
    }
    if parsed.path() == "/watch"
        && let Some((_, id)) = parsed.query_pairs().find(|(key, _)| key == "v")
    {
        return Some(id.to_string());
    }
    for prefix in ["/embed/", "/shorts/", "/live/"] {
        if let Some(rest) = parsed.path().strip_prefix(prefix) {
            let id = rest.split('/').next().unwrap_or_default();
            if !id.is_empty() {
                return Some(id.to_string());
            }
        }
    }
    None
}

fn fetch_youtube_transcript(client: &Client, url: &str) -> Result<(String, String)> {
    let video_id = youtube_video_id(url)
        .ok_or_else(|| anyhow!("could not determine the YouTube video id from {url}"))?;
    let watch_url = format!("https://www.youtube.com/watch?v={video_id}");
    let html = client
        .get(&watch_url)
        .header("Accept-Language", "en-US,en;q=0.9")
        .send()
        .context("failed to fetch the YouTube watch page")?
        .text()
        .context("failed to read the YouTube watch page")?;
    let player_response = extract_yt_player_response(&html)
        .ok_or_else(|| anyhow!("the watch page did not expose player data; the video may be unavailable or region-locked"))?;
    let title = player_response
        .pointer("/videoDetails/title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .unwrap_or("YouTube video")
        .to_string();
    let tracks = player_response
        .pointer("/captions/playerCaptionsTracklistRenderer/captionTracks")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            anyhow!("this video does not expose a transcript (captions may be disabled)")
        })?;
    if tracks.is_empty() {
        return Err(anyhow!("this video does not expose a transcript"));
    }
    // Prefer a manually authored English track, then any manual track, then
    // the first automatic (ASR) track, matching upstream's language-first
    // behavior in a simplified form.
    let ranked = |track: &Value| -> u8 {
        let language = track
            .get("languageCode")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let asr = track.get("kind").and_then(Value::as_str) == Some("asr");
        match (asr, language.starts_with("en")) {
            (false, true) => 0,
            (false, false) => 1,
            (true, true) => 2,
            (true, false) => 3,
        }
    };
    let mut tracks_sorted: Vec<&Value> = tracks.iter().collect();
    tracks_sorted.sort_by_key(|track| ranked(track));
    let mut last_error = None;
    for track in tracks_sorted {
        let Some(base_url) = track.get("baseUrl").and_then(Value::as_str) else {
            continue;
        };
        match fetch_transcript_track(client, base_url) {
            Ok(text) if !text.trim().is_empty() => {
                return Ok((title, normalize_whitespace(&text)));
            }
            Ok(_) => last_error = Some(anyhow!("the transcript track was empty")),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| anyhow!("no usable transcript track was found")))
}

fn extract_yt_player_response(html: &str) -> Option<Value> {
    for marker in ["ytInitialPlayerResponse =", "ytInitialPlayerResponse="] {
        if let Some(start) = html.find(marker) {
            let after = &html[start + marker.len()..];
            let json_start = after.find('{')?;
            let json_text = &after[json_start..];
            if let Some(value) = parse_json_prefix(json_text) {
                return Some(value);
            }
        }
    }
    None
}

/// Parse the JSON object at the start of `text`, tolerating trailing
/// characters, by scanning for the balanced closing brace while respecting
/// strings and escapes.
fn parse_json_prefix(text: &str) -> Option<Value> {
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (index, ch) in text.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return serde_json::from_str(&text[..=index]).ok();
                }
            }
            _ => {}
        }
    }
    None
}

fn fetch_transcript_track(client: &Client, base_url: &str) -> Result<String> {
    let url = format!("{base_url}&fmt=srv3");
    let body = client
        .get(&url)
        .send()
        .context("failed to download the transcript track")?
        .text()
        .context("failed to read the transcript track")?;
    Ok(parse_transcript_xml(&body))
}

/// Parse YouTube's transcript XML (`<text start=.. dur=..>content</text>`),
/// including the srv3 variant that nests `<s>` elements inside `<text>`.
fn parse_transcript_xml(xml: &str) -> String {
    let mut output = String::new();
    let mut rest = xml;
    while let Some(open) = rest.find("<text") {
        rest = &rest[open..];
        let Some(tag_end) = rest.find('>') else {
            break;
        };
        rest = &rest[tag_end + 1..];
        let Some(close) = rest.find("</text>") else {
            break;
        };
        let inner = &rest[..close];
        rest = &rest[close + "</text>".len()..];
        // srv3 nests words in <s> elements; strip all inner tags.
        let mut text = String::new();
        let mut inner_rest = inner;
        loop {
            if let Some(tag_start) = inner_rest.find('<') {
                text.push_str(&inner_rest[..tag_start]);
                inner_rest = &inner_rest[tag_start..];
                if let Some(tag_close) = inner_rest.find('>') {
                    inner_rest = &inner_rest[tag_close + 1..];
                } else {
                    break;
                }
            } else {
                text.push_str(inner_rest);
                break;
            }
        }
        let decoded = decode_xml_entities(&text);
        let cleaned = decoded.trim();
        if !cleaned.is_empty() {
            output.push_str(cleaned);
            output.push(' ');
        }
    }
    output.trim().to_string()
}

fn decode_xml_entities(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        output.push_str(&rest[..amp]);
        rest = &rest[amp..];
        let Some(semi) = rest.find(';') else {
            output.push_str(rest);
            return output;
        };
        let entity = &rest[1..semi];
        match entity {
            "amp" => output.push('&'),
            "lt" => output.push('<'),
            "gt" => output.push('>'),
            "quot" => output.push('"'),
            "apos" => output.push('\''),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                if let Some(ch) = u32::from_str_radix(&entity[2..], 16)
                    .ok()
                    .and_then(char::from_u32)
                {
                    output.push(ch);
                }
            }
            _ if entity.starts_with('#') => {
                if let Some(ch) = entity[1..].parse::<u32>().ok().and_then(char::from_u32) {
                    output.push(ch);
                }
            }
            _ => {
                output.push('&');
                output.push_str(entity);
                output.push(';');
            }
        }
        rest = &rest[semi + 1..];
    }
    output.push_str(rest);
    output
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
    fn youtube_urls_are_detected_and_ids_extracted() {
        assert!(is_youtube_url(
            "https://www.youtube.com/watch?v=abc123def45"
        ));
        assert!(is_youtube_url("https://youtu.be/abc123def45"));
        assert!(is_youtube_url("https://m.youtube.com/watch?v=abc123def45"));
        assert!(!is_youtube_url("https://example.com/watch?v=abc123def45"));
        assert!(!is_youtube_url("not a url"));
        assert_eq!(
            youtube_video_id("https://www.youtube.com/watch?v=abc123def45&t=30s"),
            Some("abc123def45".to_string())
        );
        assert_eq!(
            youtube_video_id("https://youtu.be/abc123def45?si=xyz"),
            Some("abc123def45".to_string())
        );
        assert_eq!(
            youtube_video_id("https://www.youtube.com/shorts/abc123def45"),
            Some("abc123def45".to_string())
        );
        assert_eq!(
            youtube_video_id("https://www.youtube.com/embed/abc123def45"),
            Some("abc123def45".to_string())
        );
        assert_eq!(youtube_video_id("https://www.youtube.com/"), None);
    }

    #[test]
    fn transcript_xml_parses_plain_and_srv3_shapes() {
        let plain = r#"<?xml version="1.0" encoding="utf-8"?><transcript><text start="0" dur="1.5">Hello &amp; welcome</text><text start="1.5" dur="2">second &#8212; line</text></transcript>"#;
        assert_eq!(parse_transcript_xml(plain), "Hello & welcome second — line");
        let srv3 = r#"<?xml version="1.0"?><timedtext><body><w>1</w><p t="0" d="1000"><text><s>Hello</s><s>there</s></text></p></body></timedtext>"#;
        let parsed = parse_transcript_xml(srv3);
        assert!(parsed.contains("Hello"), "got: {parsed}");
        assert!(parsed.contains("there"), "got: {parsed}");
        assert!(parse_transcript_xml("<transcript></transcript>").is_empty());
    }

    #[test]
    fn player_response_json_is_extracted_with_trailing_content() {
        let html = r#"<script>var ytInitialPlayerResponse = {"videoDetails":{"title":"Test"},"captions":{}};
        ytcfg.set({"x":1});</script>"#;
        let value = extract_yt_player_response(html).expect("player response should parse");
        assert_eq!(
            value.pointer("/videoDetails/title").and_then(Value::as_str),
            Some("Test")
        );
    }

    #[test]
    fn json_prefix_parser_respects_strings_and_escapes() {
        let parsed = parse_json_prefix(r#"{"a":"} not end {","b":2} trailing"#)
            .expect("balanced object should parse");
        assert_eq!(parsed.get("a").and_then(Value::as_str), Some("} not end {"));
        assert!(parse_json_prefix("{\"unterminated\":").is_none());
    }

    #[test]
    fn xml_entities_decode_named_numeric_and_hex_forms() {
        assert_eq!(
            decode_xml_entities("a &amp; b &#65; &#x42; &lt;tag&gt; &quot;q&quot; &apos;x&apos;"),
            "a & b A B <tag> \"q\" 'x'"
        );
        assert_eq!(
            decode_xml_entities("unknown &bogus; kept"),
            "unknown &bogus; kept"
        );
    }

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
