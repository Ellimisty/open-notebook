//! Model discovery — fetch the available model catalog from a provider
//! endpoint and classify entries into model types, mirroring upstream's
//! `open_notebook/ai/model_discovery.py`.

use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde_json::Value;
use std::time::Duration;

use crate::model::{ModelType, ProviderKind};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModel {
    pub name: String,
    pub model_type: ModelType,
}

/// Classification patterns mirroring upstream's per-provider tables. Order of
/// checks is specificity-first: speech-to-text, text-to-speech, embedding,
/// then language.
struct TypePatterns {
    stt: &'static [&'static str],
    tts: &'static [&'static str],
    embedding: &'static [&'static str],
    language: &'static [&'static str],
}

fn patterns_for(provider: ProviderKind) -> TypePatterns {
    match provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible => TypePatterns {
            stt: &["whisper"],
            tts: &["tts"],
            embedding: &["text-embedding", "embedding"],
            language: &[
                "gpt-4",
                "gpt-3.5",
                "o1",
                "o3",
                "chatgpt",
                "text-davinci",
                "davinci",
                "curie",
                "babbage",
                "ada",
            ],
        },
        ProviderKind::Google => TypePatterns {
            stt: &[],
            tts: &["tts"],
            embedding: &["embedding", "textembedding"],
            language: &["gemini", "palm", "bison", "chat"],
        },
        ProviderKind::Ollama | ProviderKind::Omlx => TypePatterns {
            stt: &[],
            tts: &[],
            embedding: &[
                "embed",
                "nomic-embed",
                "mxbai-embed",
                "all-minilm",
                "bge-",
                "e5-",
            ],
            language: &[],
        },
        ProviderKind::Mistral => TypePatterns {
            stt: &["voxtral-mini-latest", "voxtral-small-latest"],
            tts: &["voxtral-mini-tts", "voxtral-tts"],
            embedding: &["mistral-embed"],
            language: &[
                "mistral",
                "mixtral",
                "codestral",
                "ministral",
                "pixtral",
                "open-mistral",
                "open-mixtral",
            ],
        },
        ProviderKind::Groq => TypePatterns {
            stt: &["whisper"],
            tts: &[],
            embedding: &[],
            language: &["llama", "mixtral", "gemma", "whisper"],
        },
        ProviderKind::DeepSeek => TypePatterns {
            stt: &[],
            tts: &[],
            embedding: &[],
            language: &["deepseek-chat", "deepseek-reasoner", "deepseek-coder"],
        },
        ProviderKind::Xai => TypePatterns {
            stt: &[],
            tts: &[],
            embedding: &[],
            language: &["grok"],
        },
        ProviderKind::Voyage => TypePatterns {
            stt: &[],
            tts: &[],
            embedding: &["voyage"],
            language: &[],
        },
        ProviderKind::ElevenLabs => TypePatterns {
            stt: &["scribe"],
            tts: &["eleven"],
            embedding: &[],
            language: &[],
        },
        ProviderKind::Deepgram => TypePatterns {
            stt: &["nova", "whisper", "enhanced", "base"],
            tts: &["aura"],
            embedding: &[],
            language: &[],
        },
        ProviderKind::Dashscope => TypePatterns {
            stt: &[],
            tts: &[],
            embedding: &[],
            language: &["qwen"],
        },
        ProviderKind::SiliconFlow => TypePatterns {
            stt: &["sensevoice", "telespeech"],
            tts: &["cosyvoice", "fish-speech", "moss-tts"],
            embedding: &["bge-", "bce-embedding", "embedding"],
            language: &[],
        },
        ProviderKind::MiniMax => TypePatterns {
            stt: &[],
            tts: &["speech-"],
            embedding: &[],
            language: &["minimax", "abab"],
        },
        ProviderKind::Ppq => TypePatterns {
            stt: &["whisper", "nova-", "scribe"],
            tts: &["aura", "tts", "eleven"],
            embedding: &["text-embedding", "embed"],
            language: &[],
        },
        _ => TypePatterns {
            stt: &["whisper"],
            tts: &["tts"],
            embedding: &["embedding"],
            language: &[],
        },
    }
}

pub fn classify_model_type(name: &str, provider: ProviderKind) -> ModelType {
    let lower = name.to_lowercase();
    let patterns = patterns_for(provider);
    if patterns.stt.iter().any(|p| lower.contains(p)) {
        return ModelType::SpeechToText;
    }
    if patterns.tts.iter().any(|p| lower.contains(p)) {
        return ModelType::TextToSpeech;
    }
    if patterns.embedding.iter().any(|p| lower.contains(p)) {
        return ModelType::Embedding;
    }
    // Language is the default for unmatched names; the explicit patterns are
    // still consulted first so a name mixing language and non-language
    // substrings classifies the way upstream does.
    let _ = patterns.language.iter().any(|p| lower.contains(p));
    ModelType::Chat
}

fn client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .context("failed to build HTTP client")
}

fn models_endpoint(base: &str) -> String {
    let trimmed = base.trim_end_matches('/');
    if trimmed.ends_with("/models") {
        trimmed.to_string()
    } else {
        format!("{trimmed}/models")
    }
}

/// Fetch an OpenAI-style `{"data": [{"id": ...}]}` model listing.
fn discover_openai_shape(base_url: &str, api_key: &str) -> Result<Vec<String>> {
    let url = models_endpoint(base_url);
    let response = client()?
        .get(&url)
        .header("Authorization", format!("Bearer {api_key}"))
        .send()
        .with_context(|| format!("failed to reach {url}"))?;
    if !response.status().is_success() {
        bail!("model listing returned HTTP {}", response.status());
    }
    let body: Value = response.json().context("invalid model listing JSON")?;
    let mut names: Vec<String> = body
        .get("data")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    names.dedup();
    Ok(names)
}

const ANTHROPIC_FALLBACK_MODELS: &[&str] = &[
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-opus-4-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
];

/// Anthropic's native listing: `{"data": [{"id": ...}]}` at /v1/models, with
/// the static fallback list upstream uses when the listing is unreachable.
fn discover_anthropic(base_url: &str, api_key: &str) -> Result<Vec<String>> {
    let normalized = base_url.trim_end_matches('/').trim_end_matches("/v1");
    let url = format!("{normalized}/v1/models");
    let response = client()?
        .get(&url)
        .header("x-api-key", api_key)
        .header("anthropic-version", "2023-06-01")
        .send()
        .with_context(|| format!("failed to reach {url}"))?;
    if !response.status().is_success() {
        return Ok(ANTHROPIC_FALLBACK_MODELS
            .iter()
            .map(|name| name.to_string())
            .collect());
    }
    let body: Value = response.json().context("invalid Anthropic listing JSON")?;
    Ok(body
        .get("data")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_string))
                .collect()
        })
        .unwrap_or_default())
}

/// Ollama's native listing: `{"models": [{"name": ...}]}` at /api/tags.
fn discover_ollama(base_url: &str) -> Result<Vec<String>> {
    let url = format!("{}/api/tags", base_url.trim_end_matches('/'));
    let response = client()?
        .get(&url)
        .send()
        .with_context(|| format!("failed to reach {url}"))?;
    if !response.status().is_success() {
        bail!("Ollama model listing returned HTTP {}", response.status());
    }
    let body: Value = response.json().context("invalid Ollama listing JSON")?;
    Ok(body
        .get("models")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| {
                    entry
                        .get("name")
                        .or_else(|| entry.get("model"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default())
}

/// Google's native listing: `{"models": [{"name": "models/..."}]}` keyed by API key.
fn discover_google(api_key: &str) -> Result<Vec<String>> {
    let url = "https://generativelanguage.googleapis.com/v1beta/models";
    let response = client()?
        .get(url)
        .query(&[("key", api_key), ("pageSize", "1000")])
        .send()
        .with_context(|| format!("failed to reach {url}"))?;
    if !response.status().is_success() {
        bail!("Google model listing returned HTTP {}", response.status());
    }
    let body: Value = response.json().context("invalid Google listing JSON")?;
    Ok(body
        .get("models")
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| {
                    entry
                        .get("name")
                        .and_then(Value::as_str)
                        .map(|name| name.strip_prefix("models/").unwrap_or(name).to_string())
                })
                .collect()
        })
        .unwrap_or_default())
}

fn static_seed(names: &[&str], model_type: ModelType) -> Vec<DiscoveredModel> {
    names
        .iter()
        .map(|name| DiscoveredModel {
            name: name.to_string(),
            model_type,
        })
        .collect()
}

/// Discover the models available through a provider credential, mirroring
/// upstream `discover_provider_models`. Returns an error for providers whose
/// catalogs are deployment-scoped rather than listable (Azure, Vertex).
pub fn discover_models(
    provider: ProviderKind,
    base_url: &str,
    api_key: &str,
) -> Result<Vec<DiscoveredModel>> {
    if api_key.trim().is_empty() && !matches!(provider, ProviderKind::Ollama | ProviderKind::Omlx) {
        bail!("an API key is required to discover models");
    }
    let names: Vec<String> = match provider {
        ProviderKind::Ollama => discover_ollama(base_url)?,
        ProviderKind::Anthropic | ProviderKind::AnthropicCompatible => {
            discover_anthropic(base_url, api_key)?
        }
        ProviderKind::Google => discover_google(api_key)?,
        ProviderKind::Voyage => {
            return Ok(static_seed(
                &[
                    "voyage-3",
                    "voyage-3-lite",
                    "voyage-code-3",
                    "voyage-finance-2",
                    "voyage-law-2",
                    "voyage-multilingual-2",
                ],
                ModelType::Embedding,
            ));
        }
        ProviderKind::ElevenLabs => {
            let mut models = static_seed(
                &[
                    "eleven_v3",
                    "eleven_flash_v2_5",
                    "eleven_flash_v2",
                    "eleven_multilingual_v2",
                    "eleven_turbo_v2_5",
                    "eleven_turbo_v2",
                    "eleven_monolingual_v1",
                    "eleven_multilingual_v1",
                ],
                ModelType::TextToSpeech,
            );
            models.extend(static_seed(
                &["scribe_v2", "scribe_v1"],
                ModelType::SpeechToText,
            ));
            return Ok(models);
        }
        ProviderKind::Deepgram => {
            let mut models = static_seed(
                &["aura-2-thalia-en", "aura-2-andromeda-en", "aura-asteria-en"],
                ModelType::TextToSpeech,
            );
            models.extend(static_seed(
                &["nova-3", "nova-2", "whisper-large"],
                ModelType::SpeechToText,
            ));
            return Ok(models);
        }
        ProviderKind::Azure | ProviderKind::Vertex => {
            bail!(
                "{} models are deployment-scoped and cannot be listed; add them manually using the deployment name",
                provider.label()
            );
        }
        _ => discover_openai_shape(base_url, api_key)?,
    };

    let mut models: Vec<DiscoveredModel> = names
        .iter()
        .map(|name| DiscoveredModel {
            name: name.clone(),
            model_type: classify_model_type(name, provider),
        })
        .collect();

    // Audio seeds for providers whose /models listing omits audio models,
    // mirroring upstream's PROVIDER_AUDIO_SEEDS.
    match provider {
        ProviderKind::MiniMax => models.extend(static_seed(
            &["speech-2.8-hd", "speech-2.8-turbo"],
            ModelType::TextToSpeech,
        )),
        ProviderKind::OpenRouter => {
            models.extend(static_seed(
                &["microsoft/mai-voice-2"],
                ModelType::TextToSpeech,
            ));
            models.extend(static_seed(
                &["openai/whisper-1", "openai/whisper-large-v3"],
                ModelType::SpeechToText,
            ));
        }
        _ => {}
    }
    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_openai_models() {
        assert_eq!(
            classify_model_type("gpt-4o-mini", ProviderKind::OpenAi),
            ModelType::Chat
        );
        assert_eq!(
            classify_model_type("text-embedding-3-small", ProviderKind::OpenAi),
            ModelType::Embedding
        );
        assert_eq!(
            classify_model_type("whisper-1", ProviderKind::OpenAi),
            ModelType::SpeechToText
        );
        assert_eq!(
            classify_model_type("tts-1-hd", ProviderKind::OpenAi),
            ModelType::TextToSpeech
        );
    }

    #[test]
    fn classify_specificity_order() {
        // Mistral voxtral TTS must not be caught by the broader STT patterns.
        assert_eq!(
            classify_model_type("voxtral-mini-tts-2507", ProviderKind::Mistral),
            ModelType::TextToSpeech
        );
        // Deepgram Aura voices stay TTS despite the STT patterns.
        assert_eq!(
            classify_model_type("aura-2-thalia-en", ProviderKind::Deepgram),
            ModelType::TextToSpeech
        );
        assert_eq!(
            classify_model_type("nova-3", ProviderKind::Deepgram),
            ModelType::SpeechToText
        );
    }

    #[test]
    fn classify_embedding_over_language() {
        assert_eq!(
            classify_model_type("nomic-embed-text", ProviderKind::Ollama),
            ModelType::Embedding
        );
        assert_eq!(
            classify_model_type("llama3.2:latest", ProviderKind::Ollama),
            ModelType::Chat
        );
        assert_eq!(
            classify_model_type("speech-2.8-hd", ProviderKind::MiniMax),
            ModelType::TextToSpeech
        );
    }

    #[test]
    fn models_endpoint_avoids_doubling() {
        assert_eq!(
            models_endpoint("https://api.openai.com/v1"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            models_endpoint("https://api.openai.com/v1/models"),
            "https://api.openai.com/v1/models"
        );
        assert_eq!(
            models_endpoint("https://api.openai.com/v1/"),
            "https://api.openai.com/v1/models"
        );
    }
}
