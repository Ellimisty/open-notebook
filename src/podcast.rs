use crate::ai;
use crate::model::{Credential, ModelConfig, SpeakerProfile};
use anyhow::{Context, Result, anyhow};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerTurn {
    pub speaker: String,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutlineSegment {
    pub name: String,
    pub description: String,
    pub size: String,
}

/// Extract the first balanced JSON object from model output, tolerating
/// think tags, code fences, and surrounding prose.
pub fn extract_json_object(output: &str) -> Result<Value> {
    let cleaned = ai::strip_thinking(output);
    let cleaned = cleaned
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let Some(start) = cleaned.find('{') else {
        return Err(anyhow!("model output did not contain a JSON object"));
    };
    let text = &cleaned[start..];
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
                    return serde_json::from_str(&text[..=index])
                        .context("model output contained invalid JSON");
                }
            }
            _ => {}
        }
    }
    Err(anyhow!("model output JSON object was not closed"))
}

fn parse_outline(value: &Value) -> Result<Vec<OutlineSegment>> {
    let segments = value
        .get("segments")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("outline JSON did not contain a segments array"))?;
    let mut parsed = Vec::new();
    for segment in segments {
        let name = segment
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| anyhow!("outline segment was missing a name"))?
            .to_string();
        let description = segment
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|description| !description.is_empty())
            .ok_or_else(|| anyhow!("outline segment '{name}' was missing a description"))?
            .to_string();
        let size = segment
            .get("size")
            .and_then(Value::as_str)
            .filter(|size| matches!(*size, "short" | "medium" | "long"))
            .unwrap_or("medium")
            .to_string();
        parsed.push(OutlineSegment {
            name,
            description,
            size,
        });
    }
    if parsed.is_empty() {
        return Err(anyhow!("outline did not contain any segments"));
    }
    Ok(parsed)
}

fn parse_transcript(value: &Value, speaker_names: &[String]) -> Result<Vec<SpeakerTurn>> {
    let entries = value
        .get("transcript")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("transcript JSON did not contain a transcript array"))?;
    let mut turns = Vec::new();
    for entry in entries {
        let speaker = entry
            .get("speaker")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        let dialogue = entry
            .get("dialogue")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or_default();
        if dialogue.is_empty() {
            continue;
        }
        let speaker = speaker_names
            .iter()
            .find(|name| name.eq_ignore_ascii_case(speaker))
            .cloned()
            .or_else(|| speaker_names.first().cloned())
            .unwrap_or_else(|| speaker.to_string());
        turns.push(SpeakerTurn {
            speaker,
            text: dialogue.to_string(),
        });
    }
    if turns.is_empty() {
        return Err(anyhow!("transcript did not contain any dialogue"));
    }
    Ok(turns)
}

fn speaker_block(speakers: &[SpeakerProfile]) -> String {
    speakers
        .iter()
        .map(|speaker| {
            format!(
                "- {}: {}",
                speaker.name,
                if speaker.personality.trim().is_empty() {
                    "a podcast speaker"
                } else {
                    speaker.personality.trim()
                }
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Shared inputs for one episode generation run, bundled so the pipeline
/// stages stay within reasonable arity.
pub struct PodcastJob<'a> {
    pub model: &'a ModelConfig,
    pub credential: Option<&'a Credential>,
    pub briefing: &'a str,
    pub context: &'a str,
    pub speakers: &'a [SpeakerProfile],
    pub language: Option<&'a str>,
}

/// Output-language instruction mirroring upstream's episode-profile language
/// field: empty for the model's default (English), otherwise an explicit
/// directive appended to the generation prompts.
fn language_directive(language: Option<&str>) -> String {
    let Some(language) = language
        .map(str::trim)
        .filter(|language| !language.is_empty())
    else {
        return String::new();
    };
    if language.eq_ignore_ascii_case("en") || language.eq_ignore_ascii_case("english") {
        return String::new();
    }
    format!(" Write the entire output in {language}.")
}

/// Stage one of upstream's podcast pipeline: produce a segment outline.
pub fn generate_outline(job: &PodcastJob<'_>, num_segments: usize) -> Result<Vec<OutlineSegment>> {
    let PodcastJob {
        model,
        credential,
        briefing,
        context,
        speakers,
        language,
    } = *job;
    let num_segments = num_segments.clamp(1, 20);
    let messages = vec![
        (
            "system".to_string(),
            "You are an AI assistant specialized in creating podcast outlines. Reply with exactly one raw JSON object and nothing else.".to_string(),
        ),
        (
            "user".to_string(),
            format!(
                "Briefing:\n{briefing}\n\nPodcast speakers:\n{}\n\nResearch context:\n{context}\n\nCreate an outline of exactly {num_segments} segments covering the briefing, including an introduction at the start and a wrap-up at the end. Return one JSON object with a single root key \"segments\": a list of {num_segments} entries, each with \"name\", \"description\", and \"size\" (exactly one of \"short\", \"medium\", \"long\"). Write every segment in full; never use placeholders.{}",
                speaker_block(speakers),
                language_directive(language),
            ),
        ),
    ];
    let output = ai::chat_completion(model, credential, &messages)
        .map_err(|error| anyhow!("outline generation failed: {error:#}"))?;
    parse_outline(&extract_json_object(&output)?)
}

/// Stage two: generate the dialogue turns for one outline segment, aware of
/// the full outline and the transcript so far, matching upstream's graph.
pub fn generate_segment_transcript(
    job: &PodcastJob<'_>,
    outline: &[OutlineSegment],
    segment: &OutlineSegment,
    transcript_so_far: &[SpeakerTurn],
    is_final: bool,
) -> Result<Vec<SpeakerTurn>> {
    let PodcastJob {
        model,
        credential,
        briefing,
        context,
        speakers,
        language,
    } = *job;
    let speaker_names: Vec<String> = speakers
        .iter()
        .map(|speaker| speaker.name.clone())
        .collect();
    let outline_text = outline
        .iter()
        .map(|segment| format!("- {} ({})", segment.name, segment.size))
        .collect::<Vec<_>>()
        .join("\n");
    let history = if transcript_so_far.is_empty() {
        String::new()
    } else {
        let rendered = transcript_so_far
            .iter()
            .map(|turn| format!("{}: {}", turn.speaker, turn.text))
            .collect::<Vec<_>>()
            .join("\n");
        format!("Transcript so far:\n{rendered}\n\n")
    };
    let final_note = if is_final {
        "This is the final segment: wrap up the episode with a conclusion.\n\n"
    } else {
        ""
    };
    let solo_note = if speaker_names.len() == 1 {
        format!(
            "This is a SOLO podcast: every speaker value must be exactly \"{}\".\n\n",
            speaker_names[0]
        )
    } else {
        String::new()
    };
    let messages = vec![
        (
            "system".to_string(),
            "You are an AI assistant specialized in creating podcast transcripts. Reply with exactly one raw JSON object and nothing else.".to_string(),
        ),
        (
            "user".to_string(),
            format!(
                "Briefing:\n{briefing}\n\nPodcast speakers:\n{}\n\nResearch context:\n{context}\n\nEpisode outline:\n{outline_text}\n\n{history}{final_note}{solo_note}Write the dialogue for ONLY this segment:\n{}: {}\n\nReturn one JSON object with a single root key \"transcript\": a list of entries with \"speaker\" (copied character-for-character from: {}) and \"dialogue\" (the finished words spoken aloud, sent straight to text-to-speech). Write every entry in full; never use placeholders, never use code fences.{}",
                speaker_block(speakers),
                segment.name,
                segment.description,
                speaker_names.join(", "),
                language_directive(language),
            ),
        ),
    ];
    let output = ai::chat_completion(model, credential, &messages).map_err(|error| {
        anyhow!(
            "transcript generation failed for '{}': {error:#}",
            segment.name
        )
    })?;
    parse_transcript(&extract_json_object(&output)?, &speaker_names)
}

/// Render the accumulated turns as a speaker-labeled script, which is the
/// stored episode format and the input to multi-speaker synthesis.
pub fn render_script(turns: &[SpeakerTurn]) -> String {
    turns
        .iter()
        .map(|turn| format!("{}: {}", turn.speaker, turn.text))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Run the full two-stage pipeline and return the rendered script.
pub fn generate_episode_script(
    model: &ModelConfig,
    credential: Option<&Credential>,
    briefing: &str,
    context: &str,
    speakers: &[SpeakerProfile],
    num_segments: usize,
    language: Option<&str>,
) -> Result<String> {
    let job = PodcastJob {
        model,
        credential,
        briefing,
        context,
        speakers,
        language,
    };
    let outline = generate_outline(&job, num_segments)?;
    let mut turns = Vec::new();
    for (index, segment) in outline.iter().enumerate() {
        let segment_turns = generate_segment_transcript(
            &job,
            &outline,
            segment,
            &turns,
            index + 1 == outline.len(),
        )?;
        turns.extend(segment_turns);
    }
    Ok(render_script(&turns))
}

/// Split a podcast script into speaker turns based on "Name:" line prefixes.
///
/// Lines that do not start with a known speaker label are appended to the
/// previous turn, or assigned to the first speaker when they appear before
/// any label. Speaker matching is case-insensitive and tolerates markdown
/// emphasis around the label (for example `**Host:**`).
pub fn parse_speaker_turns(script: &str, speaker_names: &[String]) -> Vec<SpeakerTurn> {
    let mut turns: Vec<SpeakerTurn> = Vec::new();
    let fallback = speaker_names
        .first()
        .cloned()
        .unwrap_or_else(|| "Host".to_string());
    for raw_line in script.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let speaker = detect_speaker_label(line, speaker_names);
        match speaker {
            Some((name, rest)) => {
                if rest.is_empty() {
                    turns.push(SpeakerTurn {
                        speaker: name,
                        text: String::new(),
                    });
                } else {
                    turns.push(SpeakerTurn {
                        speaker: name,
                        text: rest.to_string(),
                    });
                }
            }
            None => {
                if let Some(last) = turns.last_mut() {
                    if !last.text.is_empty() {
                        last.text.push(' ');
                    }
                    last.text.push_str(line);
                } else {
                    turns.push(SpeakerTurn {
                        speaker: fallback.clone(),
                        text: line.to_string(),
                    });
                }
            }
        }
    }
    turns
        .into_iter()
        .filter(|turn| !turn.text.trim().is_empty())
        .collect()
}

fn detect_speaker_label<'a>(line: &'a str, speaker_names: &[String]) -> Option<(String, &'a str)> {
    let trimmed = line.trim_start_matches(['*', '_', '#', ' ']);
    for name in speaker_names {
        if name.trim().is_empty() {
            continue;
        }
        for candidate in [name.clone(), name.replace(' ', "")] {
            let lower = trimmed.to_lowercase();
            let candidate_lower = candidate.to_lowercase();
            for suffix in [":", ":", "-", "–"] {
                let prefix = format!("{candidate_lower}{suffix}");
                if lower.starts_with(&prefix) {
                    let rest_start = prefix.len();
                    let mut rest = &trimmed[rest_start..];
                    rest = rest.trim_start_matches(['*', '_', ' ']);
                    return Some((name.clone(), rest.trim_end_matches(['*', '_'])));
                }
            }
        }
    }
    None
}

/// Merge consecutive turns by the same speaker so the synthesis makes fewer,
/// longer calls while preserving order.
pub fn merge_consecutive_turns(turns: Vec<SpeakerTurn>) -> Vec<SpeakerTurn> {
    let mut merged: Vec<SpeakerTurn> = Vec::new();
    for turn in turns {
        if let Some(last) = merged.last_mut()
            && last.speaker == turn.speaker
        {
            if !last.text.is_empty() {
                last.text.push(' ');
            }
            last.text.push_str(&turn.text);
            continue;
        }
        merged.push(turn);
    }
    merged
}

/// Fully resolved synthesis configuration for one speaker: upstream allows
/// each speaker profile to override the TTS model, so resolution happens in
/// the app layer where the workspace registry is available.
#[derive(Debug, Clone)]
pub struct SpeakerVoiceConfig {
    pub name: String,
    pub voice: String,
    pub model: ModelConfig,
    pub credential: Option<Credential>,
}

/// Synthesize every turn with its speaker's voice and voice model, then
/// concatenate the MP3 bitstreams. MP3 frames are self-contained, so
/// concatenated streams play back-to-back in standard players without
/// re-encoding. The first config is the fallback for unmatched speakers.
pub fn synthesize_multi_speaker(
    turns: &[SpeakerTurn],
    configs: &[SpeakerVoiceConfig],
) -> Result<Vec<u8>> {
    if turns.is_empty() {
        return Err(anyhow!(
            "the podcast script did not contain any speaker turns"
        ));
    }
    let Some(fallback) = configs.first() else {
        return Err(anyhow!("no speaker voice configuration was resolved"));
    };
    let config_for = |speaker_name: &str| -> &SpeakerVoiceConfig {
        configs
            .iter()
            .find(|config| config.name.eq_ignore_ascii_case(speaker_name))
            .unwrap_or(fallback)
    };
    let mut audio = Vec::new();
    for (index, turn) in turns.iter().enumerate() {
        let config = config_for(&turn.speaker);
        let segment = ai::text_to_speech(
            &config.model,
            config.credential.as_ref(),
            &turn.text,
            &config.voice,
        )
        .with_context(|| {
            format!(
                "failed to synthesize turn {} of {} for speaker '{}'",
                index + 1,
                turns.len(),
                turn.speaker
            )
        })?;
        audio.extend_from_slice(&segment);
    }
    Ok(audio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_directive_skips_default_english() {
        assert_eq!(language_directive(None), "");
        assert_eq!(language_directive(Some("")), "");
        assert_eq!(language_directive(Some("en")), "");
        assert_eq!(language_directive(Some("English")), "");
        assert!(language_directive(Some("German")).contains("German"));
        assert!(language_directive(Some("de-DE")).contains("de-DE"));
    }

    use super::*;

    fn names() -> Vec<String> {
        vec!["Host".to_string(), "Expert".to_string()]
    }

    #[test]
    fn parses_labeled_turns_and_joins_unlabeled_lines() {
        let script = "Host: Welcome to the show.\nToday we discuss research.\nExpert: Thanks for having me.\n\nHost: Let's begin.";
        let turns = parse_speaker_turns(script, &names());
        assert_eq!(turns.len(), 3);
        assert_eq!(turns[0].speaker, "Host");
        assert_eq!(
            turns[0].text,
            "Welcome to the show. Today we discuss research."
        );
        assert_eq!(turns[1].speaker, "Expert");
        assert_eq!(turns[1].text, "Thanks for having me.");
        assert_eq!(turns[2].speaker, "Host");
    }

    #[test]
    fn tolerates_markdown_emphasis_and_case() {
        let script = "**Host:** Hello there.\nexpert: hi";
        let turns = parse_speaker_turns(script, &names());
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, "Host");
        assert_eq!(turns[0].text, "Hello there.");
        assert_eq!(turns[1].speaker, "Expert");
        assert_eq!(turns[1].text, "hi");
    }

    #[test]
    fn leading_unlabeled_lines_use_first_speaker() {
        let script = "Welcome everyone.\nExpert: hello";
        let turns = parse_speaker_turns(script, &names());
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, "Host");
        assert_eq!(turns[0].text, "Welcome everyone.");
    }

    #[test]
    fn merges_only_consecutive_duplicate_speakers() {
        let turns = vec![
            SpeakerTurn {
                speaker: "Host".into(),
                text: "one".into(),
            },
            SpeakerTurn {
                speaker: "Host".into(),
                text: "two".into(),
            },
            SpeakerTurn {
                speaker: "Expert".into(),
                text: "three".into(),
            },
            SpeakerTurn {
                speaker: "Host".into(),
                text: "four".into(),
            },
        ];
        let merged = merge_consecutive_turns(turns);
        assert_eq!(merged.len(), 3);
        assert_eq!(merged[0].text, "one two");
        assert_eq!(merged[2].text, "four");
    }

    #[test]
    fn empty_turns_are_dropped() {
        let script = "Host:\nExpert: actual content";
        let turns = parse_speaker_turns(script, &names());
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].speaker, "Expert");
    }

    #[test]
    fn json_extraction_tolerates_fences_think_tags_and_prose() {
        let fenced = "```json\n{\"segments\": []}\n```";
        assert!(extract_json_object(fenced).is_ok());
        let thinking = "<think>reasoning here</think>{\"transcript\": []}";
        assert!(extract_json_object(thinking).is_ok());
        let prose = "Here is the outline:\n{\"segments\": []}\nHope that helps!";
        assert!(extract_json_object(prose).is_ok());
        assert!(extract_json_object("no json at all").is_err());
    }

    #[test]
    fn outline_parsing_validates_structure() {
        let value: Value = serde_json::from_str(
            r#"{"segments": [
                {"name": "Intro", "description": "Set the scene", "size": "short"},
                {"name": "Detail", "description": "Work through it", "size": "bogus"}
            ]}"#,
        )
        .expect("valid json");
        let segments = parse_outline(&value).expect("outline should parse");
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].name, "Intro");
        assert_eq!(segments[1].size, "medium");
        assert!(parse_outline(&serde_json::json!({"segments": []})).is_err());
        assert!(parse_outline(&serde_json::json!({"other": []})).is_err());
        assert!(parse_outline(&serde_json::json!({"segments": [{"name": "x"}]})).is_err());
    }

    #[test]
    fn transcript_parsing_maps_speakers_case_insensitively() {
        let value: Value = serde_json::from_str(
            r#"{"transcript": [
                {"speaker": "host", "dialogue": "welcome"},
                {"speaker": "Unknown Person", "dialogue": "falls back"},
                {"speaker": "Expert", "dialogue": ""}
            ]}"#,
        )
        .expect("valid json");
        let turns = parse_transcript(&value, &names()).expect("transcript should parse");
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].speaker, "Host");
        assert_eq!(turns[0].text, "welcome");
        assert_eq!(turns[1].speaker, "Host");
        assert!(parse_transcript(&serde_json::json!({"transcript": []}), &names()).is_err());
    }

    #[test]
    fn script_rendering_produces_parseable_labels() {
        let turns = vec![
            SpeakerTurn {
                speaker: "Host".into(),
                text: "hello".into(),
            },
            SpeakerTurn {
                speaker: "Expert".into(),
                text: "hi".into(),
            },
        ];
        let script = render_script(&turns);
        let reparsed = parse_speaker_turns(&script, &names());
        assert_eq!(reparsed.len(), 2);
        assert_eq!(reparsed[0].text, "hello");
        assert_eq!(reparsed[1].speaker, "Expert");
    }
}
