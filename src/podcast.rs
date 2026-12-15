use crate::ai;
use crate::model::{Credential, ModelConfig, SpeakerProfile};
use anyhow::{Context, Result, anyhow};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeakerTurn {
    pub speaker: String,
    pub text: String,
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

/// Synthesize every turn with its speaker's voice and concatenate the MP3
/// bitstreams. MP3 frames are self-contained, so concatenated streams play
/// back-to-back in standard players without re-encoding.
pub fn synthesize_multi_speaker(
    model: &ModelConfig,
    credential: Option<&Credential>,
    turns: &[SpeakerTurn],
    speakers: &[SpeakerProfile],
    default_voice: &str,
) -> Result<Vec<u8>> {
    if turns.is_empty() {
        return Err(anyhow!(
            "the podcast script did not contain any speaker turns"
        ));
    }
    let voice_for = |speaker_name: &str| -> String {
        speakers
            .iter()
            .find(|speaker| speaker.name.eq_ignore_ascii_case(speaker_name))
            .map(|speaker| speaker.voice.clone())
            .filter(|voice| !voice.trim().is_empty())
            .unwrap_or_else(|| default_voice.to_string())
    };
    let mut audio = Vec::new();
    for (index, turn) in turns.iter().enumerate() {
        let voice = voice_for(&turn.speaker);
        let segment =
            ai::text_to_speech(model, credential, &turn.text, &voice).with_context(|| {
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
}
