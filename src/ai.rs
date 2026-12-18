use crate::model::{Credential, ModelConfig, ModelType, ProviderKind};
use anyhow::{Context, Result, anyhow, bail};
use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
use keyring::Entry;
use reqwest::blocking::{Client, multipart};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const KEYRING_SERVICE: &str = "open-notebook-rust";
const AZURE_OPENAI_API_VERSION: &str = "2024-10-21";
const VERTEX_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";
const VERTEX_DEFAULT_LOCATION: &str = "us-central1";

pub fn store_api_key(credential_id: &str, api_key: &str) -> Result<()> {
    Entry::new(KEYRING_SERVICE, credential_id)
        .context("failed to create keyring entry")?
        .set_password(api_key)
        .context("failed to store API key in the operating-system keyring")
}

pub fn get_api_key(credential_id: &str) -> Result<Option<String>> {
    match Entry::new(KEYRING_SERVICE, credential_id)
        .context("failed to create keyring entry")?
        .get_password()
    {
        Ok(value) => Ok(Some(value)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(error) => {
            Err(error).context("failed to read API key from the operating-system keyring")
        }
    }
}

pub fn delete_api_key(credential_id: &str) -> Result<()> {
    match Entry::new(KEYRING_SERVICE, credential_id)
        .context("failed to create keyring entry")?
        .delete_credential()
    {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(error) => {
            Err(error).context("failed to delete API key from the operating-system keyring")
        }
    }
}

/// Error classification mirroring upstream's `classify_error`: permanent
/// failures (validation, auth, quota exhaustion) must not be retried, while
/// transient failures (rate limits, server errors, network) are retried with
/// exponential backoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    Permanent,
    Transient,
}

pub fn classify_error_message(message: &str) -> ErrorKind {
    let lower = message.to_lowercase();
    for marker in [
        "insufficient_quota",
        "credit balance is too low",
        "quota exhausted",
        "invalid api key",
        "invalid_api_key",
        "incorrect api key",
        "http 400",
        "http 401",
        "http 403",
        "http 404",
        "http 422",
        "not implemented for",
        "requires a credential",
        "does not match model provider",
    ] {
        if lower.contains(marker) {
            return ErrorKind::Permanent;
        }
    }
    for marker in [
        "http 429",
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "rate limit",
        "rate_limit",
        "timed out",
        "timeout",
        "connection",
        "temporarily unavailable",
        "overloaded",
    ] {
        if lower.contains(marker) {
            return ErrorKind::Transient;
        }
    }
    // Unknown provider errors are treated as transient once, matching
    // upstream's retry-unless-blocklisted behavior in a conservative form.
    ErrorKind::Transient
}

/// Retry a fallible operation with exponential backoff for transient errors.
/// Permanent errors return immediately, as upstream's `stop_on` blocklist does.
pub fn with_retry<T>(mut operation: impl FnMut() -> Result<T>) -> Result<T> {
    const MAX_ATTEMPTS: u32 = 4;
    let mut attempt = 0;
    loop {
        match operation() {
            Ok(value) => return Ok(value),
            Err(error) => {
                attempt += 1;
                let message = format!("{error:#}");
                if attempt >= MAX_ATTEMPTS
                    || classify_error_message(&message) == ErrorKind::Permanent
                {
                    return Err(error);
                }
                let backoff = Duration::from_millis(500 * 2u64.pow(attempt - 1));
                std::thread::sleep(backoff);
            }
        }
    }
}

pub fn chat_completion(
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    with_retry(|| {
        let client = http_client()?;
        if model.provider == ProviderKind::Cohere {
            cohere_chat(&client, model, credential, messages)
        } else if model.provider.uses_openai_protocol() {
            openai_compatible_chat(&client, model, credential, messages)
        } else if model.provider.uses_anthropic_protocol() {
            anthropic_chat(&client, model, credential, messages)
        } else if model.provider == ProviderKind::Ollama {
            ollama_chat(&client, model, credential, messages)
        } else {
            Err(unsupported("chat", model))
        }
    })
}

pub fn chat_completion_stream<F>(
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str) -> bool,
{
    let client = http_client()?;
    if model.provider == ProviderKind::Cohere {
        cohere_chat_stream(&client, model, credential, messages, on_delta)
    } else if model.provider.uses_openai_protocol() {
        openai_compatible_chat_stream(&client, model, credential, messages, on_delta)
    } else if model.provider.uses_anthropic_protocol() {
        anthropic_chat_stream(&client, model, credential, messages, on_delta)
    } else if model.provider == ProviderKind::Ollama {
        ollama_chat_stream(&client, model, credential, messages, on_delta)
    } else {
        Err(unsupported("streaming chat", model))
    }
}

pub fn embedding(
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
) -> Result<Vec<f32>> {
    with_retry(|| embedding_once(model, credential, input))
}

fn embedding_once(
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
) -> Result<Vec<f32>> {
    let client = http_client()?;
    if model.provider == ProviderKind::Ollama {
        return ollama_embedding(&client, model, credential, input);
    }
    if model.provider == ProviderKind::Cohere {
        return cohere_embedding(&client, model, credential, input);
    }
    if !(model.provider.uses_openai_protocol() || model.provider == ProviderKind::Voyage) {
        return Err(unsupported("embeddings", model));
    }
    let url = openai_operation_url(model, credential, "embeddings")?;
    let mut body = json!({ "input": input });
    if model.provider != ProviderKind::Azure {
        body["model"] = Value::String(model.model.clone());
    }
    let response = authorized(client.post(url), model, credential)?
        .json(&body)
        .send()
        .context("embedding request failed")?;
    let value = response_json(response, "embedding")?;
    value
        .pointer("/data/0/embedding")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("embedding response did not contain data[0].embedding"))?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map(|number| number as f32)
                .ok_or_else(|| anyhow!("embedding contains a non-numeric value"))
        })
        .collect()
}

pub fn text_to_speech(
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
    voice: &str,
) -> Result<Vec<u8>> {
    with_retry(|| {
        let client = http_client()?;
        text_to_speech_once(&client, model, credential, input, voice)
    })
}

fn text_to_speech_once(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
    voice: &str,
) -> Result<Vec<u8>> {
    match model.provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible | ProviderKind::Ppq => {
            openai_text_to_speech(client, model, credential, input, voice)
        }
        ProviderKind::ElevenLabs => {
            elevenlabs_text_to_speech(client, model, credential, input, voice)
        }
        ProviderKind::Deepgram => deepgram_text_to_speech(client, model, credential, input),
        ProviderKind::MiniMax => minimax_text_to_speech(client, model, credential, input, voice),
        _ => Err(unsupported("text to speech", model)),
    }
}

pub fn speech_to_text(
    model: &ModelConfig,
    credential: Option<&Credential>,
    path: &Path,
) -> Result<String> {
    let client = http_client()?;
    match model.provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible | ProviderKind::Ppq => {
            openai_speech_to_text(&client, model, credential, path)
        }
        ProviderKind::Deepgram => deepgram_speech_to_text(&client, model, credential, path),
        _ => Err(unsupported("speech to text", model)),
    }
}

pub fn test_model_connection(
    model: &ModelConfig,
    credential: Option<&Credential>,
) -> Result<String> {
    match model.model_type {
        ModelType::Embedding => embedding(model, credential, "connection test")
            .map(|vector| format!("Embedding model responded with {} dimensions", vector.len())),
        ModelType::TextToSpeech => text_to_speech(model, credential, "ok", "alloy")
            .map(|audio| format!("Text-to-speech model returned {} audio bytes", audio.len())),
        ModelType::SpeechToText if model.provider.supports_speech_to_text() => Ok(
            "Speech-to-text provider is configured; import an audio file to test transcription"
                .to_string(),
        ),
        ModelType::SpeechToText => Err(unsupported("speech to text", model)),
        _ if !model.provider.supports_chat() => Err(unsupported("chat", model)),
        _ => chat_completion(
            model,
            credential,
            &[("user".to_string(), "Reply with exactly: ok".to_string())],
        ),
    }
}

fn openai_compatible_chat(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let url = openai_operation_url(model, credential, "chat/completions")?;
    let mut body = json!({
        "messages": openai_messages(messages),
        "temperature": 0.2,
    });
    if model.provider != ProviderKind::Azure {
        body["model"] = Value::String(model.model.clone());
    }
    let response = authorized(client.post(url), model, credential)?
        .json(&body)
        .send()
        .context("chat request failed")?;
    let value = response_json(response, "chat")?;
    if let Some(content) = value
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
    {
        return Ok(strip_thinking(content));
    }
    if let Some(parts) = value
        .pointer("/choices/0/message/content")
        .and_then(Value::as_array)
    {
        let text = parts
            .iter()
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("");
        if !text.is_empty() {
            return Ok(strip_thinking(&text));
        }
    }
    Err(anyhow!(
        "chat response did not contain choices[0].message.content"
    ))
}

fn openai_compatible_chat_stream<F>(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str) -> bool,
{
    let url = openai_operation_url(model, credential, "chat/completions")?;
    let mut body = json!({
        "messages": openai_messages(messages),
        "temperature": 0.2,
        "stream": true,
    });
    if model.provider != ProviderKind::Azure {
        body["model"] = Value::String(model.model.clone());
    }
    let response = authorized(client.post(url), model, credential)?
        .json(&body)
        .send()
        .context("streaming chat request failed")?;
    let response = ensure_success(response, "streaming chat")?;
    let mut output = String::new();
    let mut stopped = false;
    for line in BufReader::new(response).lines() {
        let line = line.context("failed while reading streaming chat response")?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            break;
        }
        if let Some(delta) = parse_openai_stream_data(data) {
            output.push_str(&delta);
            if !on_delta(&delta) {
                stopped = true;
                break;
            }
        }
    }
    if output.is_empty() && !stopped {
        Err(anyhow!(
            "streaming chat completed without content; the endpoint may not support SSE streaming"
        ))
    } else {
        Ok(strip_thinking(&output))
    }
}

fn anthropic_chat(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let (system, anthropic_messages) = anthropic_messages(messages);
    let mut body = json!({
        "model": model.model,
        "max_tokens": 4096,
        "messages": anthropic_messages,
    });
    if !system.is_empty() {
        body["system"] = Value::String(system);
    }
    let mut request = client
        .post(format!(
            "{}/v1/messages",
            anthropic_base_url(model, credential)
        ))
        .header("anthropic-version", "2023-06-01")
        .json(&body);
    if let Some(key) = credential_key(model, credential)? {
        request = request.header("x-api-key", key);
    }
    let response = request.send().context("Anthropic request failed")?;
    let value = response_json(response, "Anthropic")?;
    let text = value
        .get("content")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    if text.is_empty() {
        Err(anyhow!("Anthropic response did not contain text content"))
    } else {
        Ok(strip_thinking(&text))
    }
}

fn anthropic_chat_stream<F>(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str) -> bool,
{
    let (system, anthropic_messages) = anthropic_messages(messages);
    let mut body = json!({
        "model": model.model,
        "max_tokens": 4096,
        "messages": anthropic_messages,
        "stream": true,
    });
    if !system.is_empty() {
        body["system"] = Value::String(system);
    }
    let mut request = client
        .post(format!(
            "{}/v1/messages",
            anthropic_base_url(model, credential)
        ))
        .header("anthropic-version", "2023-06-01")
        .json(&body);
    if let Some(key) = credential_key(model, credential)? {
        request = request.header("x-api-key", key);
    }
    let response = request
        .send()
        .context("Anthropic streaming request failed")?;
    let response = ensure_success(response, "Anthropic streaming chat")?;
    let mut output = String::new();
    let mut stopped = false;
    for line in BufReader::new(response).lines() {
        let line = line.context("failed while reading Anthropic stream")?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        if let Some(delta) = parse_anthropic_stream_data(data.trim()) {
            output.push_str(&delta);
            if !on_delta(&delta) {
                stopped = true;
                break;
            }
        }
    }
    if output.is_empty() && !stopped {
        Err(anyhow!("Anthropic stream completed without text content"))
    } else {
        Ok(strip_thinking(&output))
    }
}

fn cohere_chat(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let body = json!({
        "model": model.model,
        "messages": cohere_messages(messages),
        "temperature": 0.2,
    });
    let response = authorized(
        client.post(format!("{}/v2/chat", base_url(model, credential))),
        model,
        credential,
    )?
    .json(&body)
    .send()
    .context("Cohere chat request failed")?;
    let value = response_json(response, "Cohere chat")?;
    let text = value
        .pointer("/message/content")
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();
    if text.is_empty() {
        Err(anyhow!("Cohere response did not contain text content"))
    } else {
        Ok(strip_thinking(&text))
    }
}

fn cohere_chat_stream<F>(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str) -> bool,
{
    let body = json!({
        "model": model.model,
        "messages": cohere_messages(messages),
        "temperature": 0.2,
        "stream": true,
    });
    let response = authorized(
        client.post(format!("{}/v2/chat", base_url(model, credential))),
        model,
        credential,
    )?
    .json(&body)
    .send()
    .context("Cohere streaming chat request failed")?;
    let response = ensure_success(response, "Cohere streaming chat")?;
    let mut output = String::new();
    let mut stopped = false;
    for line in BufReader::new(response).lines() {
        let line = line.context("failed while reading Cohere stream")?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        if let Some(delta) = parse_cohere_stream_data(data.trim()) {
            output.push_str(&delta);
            if !on_delta(&delta) {
                stopped = true;
                break;
            }
        }
    }
    if output.is_empty() && !stopped {
        Err(anyhow!("Cohere stream completed without text content"))
    } else {
        Ok(strip_thinking(&output))
    }
}

fn cohere_embedding(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
) -> Result<Vec<f32>> {
    let body = json!({
        "model": model.model,
        "texts": [input],
        "input_type": "search_document",
        "embedding_types": ["float"],
    });
    let response = authorized(
        client.post(format!("{}/v2/embed", base_url(model, credential))),
        model,
        credential,
    )?
    .json(&body)
    .send()
    .context("Cohere embedding request failed")?;
    let value = response_json(response, "Cohere embedding")?;
    let values = value
        .pointer("/embeddings/float/0")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("Cohere response did not contain embeddings.float[0]"))?;
    values
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map(|number| number as f32)
                .ok_or_else(|| anyhow!("embedding contains a non-numeric value"))
        })
        .collect()
}

fn ollama_chat(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let url = format!("{}/api/chat", base_url(model, credential));
    let body = json!({
        "model": model.model,
        "messages": openai_messages(messages),
        "stream": false,
    });
    let response = client
        .post(url)
        .json(&body)
        .send()
        .context("Ollama chat request failed")?;
    let value = response_json(response, "Ollama chat")?;
    value
        .pointer("/message/content")
        .and_then(Value::as_str)
        .map(strip_thinking)
        .ok_or_else(|| anyhow!("Ollama response did not contain message.content"))
}

fn ollama_chat_stream<F>(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
    on_delta: &mut F,
) -> Result<String>
where
    F: FnMut(&str) -> bool,
{
    let url = format!("{}/api/chat", base_url(model, credential));
    let body = json!({
        "model": model.model,
        "messages": openai_messages(messages),
        "stream": true,
    });
    let response = client
        .post(url)
        .json(&body)
        .send()
        .context("Ollama streaming chat request failed")?;
    let response = ensure_success(response, "Ollama streaming chat")?;
    let mut output = String::new();
    let mut stopped = false;
    for line in BufReader::new(response).lines() {
        let line = line.context("failed while reading Ollama stream")?;
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(&line).context("invalid Ollama stream JSON")?;
        if let Some(delta) = value.pointer("/message/content").and_then(Value::as_str) {
            output.push_str(delta);
            if !on_delta(delta) {
                stopped = true;
                break;
            }
        }
        if value.get("done").and_then(Value::as_bool) == Some(true) {
            break;
        }
    }
    if output.is_empty() && !stopped {
        Err(anyhow!("Ollama stream completed without content"))
    } else {
        Ok(strip_thinking(&output))
    }
}

fn ollama_embedding(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
) -> Result<Vec<f32>> {
    let root = base_url(model, credential);
    let body = json!({ "model": model.model, "input": input });
    let response = client
        .post(format!("{root}/api/embed"))
        .json(&body)
        .send()
        .context("Ollama embedding request failed")?;
    let value = response_json(response, "Ollama embedding")?;
    let values = value
        .pointer("/embeddings/0")
        .and_then(Value::as_array)
        .or_else(|| value.get("embedding").and_then(Value::as_array))
        .ok_or_else(|| anyhow!("Ollama embedding response did not contain embeddings"))?;
    values
        .iter()
        .map(|value| {
            value
                .as_f64()
                .map(|number| number as f32)
                .ok_or_else(|| anyhow!("embedding contains a non-numeric value"))
        })
        .collect()
}

fn openai_text_to_speech(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
    voice: &str,
) -> Result<Vec<u8>> {
    let voice = if voice.trim().is_empty() || voice == "default" {
        "alloy"
    } else {
        voice.trim()
    };
    let body = json!({
        "model": model.model,
        "input": input,
        "voice": voice,
        "response_format": "mp3",
    });
    let response = authorized(
        client.post(format!("{}/audio/speech", base_url(model, credential))),
        model,
        credential,
    )?
    .json(&body)
    .send()
    .context("text-to-speech request failed")?;
    let response = ensure_success(response, "text to speech")?;
    response
        .bytes()
        .context("failed to read generated audio")
        .map(|bytes| bytes.to_vec())
}

fn elevenlabs_text_to_speech(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
    voice: &str,
) -> Result<Vec<u8>> {
    let voice = if voice.trim().is_empty() || voice == "default" {
        "21m00Tcm4TlvDq8ikWAM"
    } else {
        voice.trim()
    };
    let root = base_url(model, credential);
    let mut request = client
        .post(format!("{root}/text-to-speech/{voice}"))
        .query(&[("output_format", "mp3_44100_128")])
        .json(&json!({ "text": input, "model_id": model.model }));
    if let Some(key) = credential_key(model, credential)? {
        request = request.header("xi-api-key", key);
    }
    let response = request.send().context("ElevenLabs request failed")?;
    let response = ensure_success(response, "ElevenLabs text to speech")?;
    response
        .bytes()
        .context("failed to read generated audio")
        .map(|bytes| bytes.to_vec())
}

fn deepgram_text_to_speech(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
) -> Result<Vec<u8>> {
    let mut request = client
        .post(format!("{}/speak", base_url(model, credential)))
        .query(&[("model", model.model.as_str())])
        .json(&json!({ "text": input }));
    if let Some(key) = credential_key(model, credential)? {
        request = request.header("Authorization", format!("Token {key}"));
    }
    let response = request.send().context("Deepgram speech request failed")?;
    let response = ensure_success(response, "Deepgram text to speech")?;
    response
        .bytes()
        .context("failed to read generated audio")
        .map(|bytes| bytes.to_vec())
}

/// MiniMax native speech synthesis (`/v1/t2a_v2`). The group ID required by
/// the endpoint is a claim inside the JWT API key, matching how upstream's
/// esperanto adapter resolves it; the payload is decoded without verifying
/// the signature because the key itself is the credential.
fn minimax_text_to_speech(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
    voice: &str,
) -> Result<Vec<u8>> {
    let key = credential_key(model, credential)?
        .context("MiniMax speech synthesis requires an API key")?;
    let group_id =
        minimax_group_id(&key).context("MiniMax API key is not a JWT carrying a GroupID claim")?;
    let voice_id = if voice.trim().is_empty() {
        "male-qn-qingse"
    } else {
        voice
    };
    let response = client
        .post(format!("{}/t2a_v2", base_url(model, credential)))
        .query(&[("GroupId", group_id.as_str())])
        .header("Authorization", format!("Bearer {key}"))
        .json(&json!({
            "model": model.model,
            "text": input,
            "stream": false,
            "voice_setting": {
                "voice_id": voice_id,
                "speed": 1.0,
                "vol": 1.0,
                "pitch": 0,
            },
            "audio_setting": {
                "format": "mp3",
                "sample_rate": 32000,
                "bitrate": 128000,
                "channel": 1,
            },
        }))
        .send()
        .context("MiniMax speech request failed")?;
    let response = ensure_success(response, "MiniMax text to speech")?;
    let value: Value = response
        .json()
        .context("invalid MiniMax speech response JSON")?;
    if let Some(message) = value
        .pointer("/base_resp/status_msg")
        .and_then(Value::as_str)
        .filter(|message| !message.is_empty() && *message != "success")
    {
        bail!("MiniMax speech synthesis failed: {message}");
    }
    let hex_audio = value
        .pointer("/data/audio")
        .and_then(Value::as_str)
        .context("MiniMax response did not contain audio data")?;
    decode_hex(hex_audio).context("MiniMax audio data was not valid hex")
}

/// Extract the `GroupID` claim from a MiniMax JWT API key without verifying
/// the signature — the key is the credential itself, so verification adds
/// nothing here.
fn minimax_group_id(api_key: &str) -> Option<String> {
    let payload = api_key.split('.').nth(1)?;
    let bytes = decode_base64url(payload)?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    value
        .get("GroupID")
        .or_else(|| value.get("group_id"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn decode_base64url(input: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(input.len() * 3 / 4);
    let mut buffer = 0u32;
    let mut bits = 0u32;
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'-' | b'+' => 62,
            b'_' | b'/' => 63,
            b'=' => break,
            _ => return None,
        } as u32;
        buffer = (buffer << 6) | value;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
        }
    }
    Some(bytes)
}

fn decode_hex(input: &str) -> Option<Vec<u8>> {
    if !input.len().is_multiple_of(2) {
        return None;
    }
    (0..input.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&input[index..index + 2], 16).ok())
        .collect()
}

fn openai_speech_to_text(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    path: &Path,
) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("audio.bin")
        .to_string();
    let mime = mime_for_audio_path(path);
    let file = multipart::Part::bytes(bytes)
        .file_name(filename)
        .mime_str(mime)
        .context("unsupported audio content type")?;
    let form = multipart::Form::new()
        .text("model", model.model.clone())
        .part("file", file);
    let response = authorized(
        client.post(format!(
            "{}/audio/transcriptions",
            base_url(model, credential)
        )),
        model,
        credential,
    )?
    .multipart(form)
    .send()
    .context("speech-to-text request failed")?;
    let value = response_json(response, "speech to text")?;
    value
        .get("text")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| anyhow!("speech-to-text response did not contain text"))
}

fn deepgram_speech_to_text(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    path: &Path,
) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let mut request = client
        .post(format!("{}/listen", base_url(model, credential)))
        .query(&[("model", model.model.as_str())])
        .header(reqwest::header::CONTENT_TYPE, mime_for_audio_path(path))
        .body(bytes);
    if let Some(key) = credential_key(model, credential)? {
        request = request.header("Authorization", format!("Token {key}"));
    }
    let response = request.send().context("Deepgram transcription failed")?;
    let value = response_json(response, "Deepgram transcription")?;
    value
        .pointer("/results/channels/0/alternatives/0/transcript")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| anyhow!("Deepgram response did not contain a transcript"))
}

fn cohere_messages(messages: &[(String, String)]) -> Vec<Value> {
    messages
        .iter()
        .map(|(role, content)| {
            let role = match role.as_str() {
                "assistant" => "assistant",
                "system" => "system",
                _ => "user",
            };
            json!({"role": role, "content": content})
        })
        .collect()
}

fn openai_messages(messages: &[(String, String)]) -> Vec<Value> {
    messages
        .iter()
        .map(|(role, content)| json!({"role": role, "content": content}))
        .collect()
}

fn anthropic_messages(messages: &[(String, String)]) -> (String, Vec<Value>) {
    let system = messages
        .iter()
        .filter(|(role, _)| role == "system")
        .map(|(_, content)| content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let anthropic_messages = messages
        .iter()
        .filter(|(role, _)| role != "system")
        .map(|(role, content)| {
            json!({"role": if role == "assistant" { "assistant" } else { "user" }, "content": content})
        })
        .collect::<Vec<_>>();
    (system, anthropic_messages)
}

fn parse_openai_stream_data(data: &str) -> Option<String> {
    let value: Value = serde_json::from_str(data).ok()?;
    if let Some(delta) = value
        .pointer("/choices/0/delta/content")
        .and_then(Value::as_str)
    {
        return Some(delta.to_string());
    }
    let parts = value
        .pointer("/choices/0/delta/content")
        .and_then(Value::as_array)?;
    let text = parts
        .iter()
        .filter_map(|part| part.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("");
    if text.is_empty() { None } else { Some(text) }
}

fn parse_cohere_stream_data(data: &str) -> Option<String> {
    let value: Value = serde_json::from_str(data).ok()?;
    if let Some(text) = value
        .pointer("/delta/message/content/text")
        .and_then(Value::as_str)
    {
        return Some(text.to_string());
    }
    value
        .pointer("/delta/message/content/0/text")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn parse_anthropic_stream_data(data: &str) -> Option<String> {
    let value: Value = serde_json::from_str(data).ok()?;
    if value.get("type").and_then(Value::as_str) != Some("content_block_delta") {
        return None;
    }
    value
        .pointer("/delta/text")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn http_client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(300))
        .connect_timeout(Duration::from_secs(20))
        .build()
        .context("failed to construct HTTP client")
}

fn authorized(
    request: reqwest::blocking::RequestBuilder,
    model: &ModelConfig,
    credential: Option<&Credential>,
) -> Result<reqwest::blocking::RequestBuilder> {
    if let Some(key) = credential_key(model, credential)? {
        if model.provider == ProviderKind::Azure {
            Ok(request.header("api-key", key))
        } else if model.provider == ProviderKind::Vertex {
            let token = vertex_access_token(&key)?;
            Ok(request.bearer_auth(token))
        } else {
            Ok(request.bearer_auth(key))
        }
    } else if model.provider == ProviderKind::Azure {
        Err(anyhow!(
            "Azure OpenAI requires a credential with an API key in the Rust port"
        ))
    } else if model.provider == ProviderKind::Vertex {
        Err(anyhow!(
            "Vertex AI requires a credential whose API key field holds the service-account JSON key"
        ))
    } else {
        Ok(request)
    }
}

fn openai_operation_url(
    model: &ModelConfig,
    credential: Option<&Credential>,
    operation: &str,
) -> Result<String> {
    if model.provider == ProviderKind::Azure {
        azure_openai_url(model, credential, operation)
    } else if model.provider == ProviderKind::Vertex {
        vertex_openai_url(model, credential, operation)
    } else {
        Ok(format!("{}/{operation}", base_url(model, credential)))
    }
}

struct VertexServiceAccount {
    client_email: String,
    private_key: String,
    token_uri: String,
    project_id: String,
}

fn parse_vertex_service_account(key_json: &str) -> Result<VertexServiceAccount> {
    let value: Value = serde_json::from_str(key_json.trim()).context(
        "Vertex credential must contain the service-account JSON key downloaded from Google Cloud",
    )?;
    let read = |field: &str| {
        value
            .get(field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_string)
            .ok_or_else(|| anyhow!("Vertex service-account JSON is missing '{field}'"))
    };
    Ok(VertexServiceAccount {
        client_email: read("client_email")?,
        private_key: read("private_key")?,
        token_uri: read("token_uri")
            .unwrap_or_else(|_| "https://oauth2.googleapis.com/token".to_string()),
        project_id: read("project_id")?,
    })
}

fn vertex_token_cache() -> &'static Mutex<HashMap<String, (String, u64)>> {
    static CACHE: OnceLock<Mutex<HashMap<String, (String, u64)>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn vertex_access_token(service_account_json: &str) -> Result<String> {
    let account = parse_vertex_service_account(service_account_json)?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .context("system clock is before the Unix epoch")?
        .as_secs();
    if let Ok(cache) = vertex_token_cache().lock()
        && let Some((token, expiry)) = cache.get(&account.client_email)
        && *expiry > now + 60
    {
        return Ok(token.clone());
    }
    let claims = json!({
        "iss": account.client_email,
        "scope": VERTEX_SCOPE,
        "aud": account.token_uri,
        "iat": now,
        "exp": now + 3600,
    });
    let key = EncodingKey::from_rsa_pem(account.private_key.as_bytes())
        .context("Vertex service-account private_key is not a valid RSA PEM key")?;
    let assertion = encode(&Header::new(Algorithm::RS256), &claims, &key)
        .context("failed to sign the Vertex service-account JWT")?;
    let response = http_client()?
        .post(&account.token_uri)
        .form(&[
            ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
            ("assertion", assertion.as_str()),
        ])
        .send()
        .context("Vertex OAuth token exchange failed")?;
    let value = response_json(response, "Vertex OAuth token exchange")?;
    let token = value
        .get("access_token")
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow!("Vertex token response did not contain access_token"))?
        .to_string();
    let expires_in = value
        .get("expires_in")
        .and_then(Value::as_u64)
        .unwrap_or(3600);
    if let Ok(mut cache) = vertex_token_cache().lock() {
        cache.insert(
            account.client_email,
            (token.clone(), now + expires_in.saturating_sub(120)),
        );
    }
    Ok(token)
}

fn vertex_location(credential: Option<&Credential>) -> Result<String> {
    let configured = credential
        .map(|credential| credential.base_url.trim())
        .filter(|value| !value.is_empty());
    let Some(configured) = configured else {
        return Ok(VERTEX_DEFAULT_LOCATION.to_string());
    };
    if configured.contains("://") {
        let url = reqwest::Url::parse(configured)
            .with_context(|| format!("invalid Vertex base URL '{configured}'"))?;
        let host = url
            .host_str()
            .ok_or_else(|| anyhow!("Vertex base URL does not contain a host"))?;
        let location = host
            .strip_suffix("-aiplatform.googleapis.com")
            .ok_or_else(|| {
                anyhow!(
                    "Vertex base URL host must be <location>-aiplatform.googleapis.com, got '{host}'"
                )
            })?;
        if location.is_empty() {
            return Err(anyhow!("Vertex base URL does not include a location"));
        }
        Ok(location.to_string())
    } else if configured
        .chars()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
    {
        Ok(configured.to_string())
    } else {
        Err(anyhow!(
            "Vertex base URL must be a location such as us-central1 or a full https://<location>-aiplatform.googleapis.com URL"
        ))
    }
}

fn vertex_openai_url(
    model: &ModelConfig,
    credential: Option<&Credential>,
    operation: &str,
) -> Result<String> {
    let key = credential_key(model, credential)?.ok_or_else(|| {
        anyhow!(
            "Vertex AI requires a credential whose API key field holds the service-account JSON key"
        )
    })?;
    let account = parse_vertex_service_account(&key)?;
    let location = vertex_location(credential)?;
    Ok(format!(
        "https://{location}-aiplatform.googleapis.com/v1beta1/projects/{}/locations/{location}/endpoints/openapi/{operation}",
        encode_path_segment(&account.project_id),
    ))
}

fn azure_openai_url(
    model: &ModelConfig,
    credential: Option<&Credential>,
    operation: &str,
) -> Result<String> {
    let base = base_url(model, credential);
    if base.is_empty() {
        return Err(anyhow!(
            "Azure OpenAI requires the credential base URL, for example https://<resource>.openai.azure.com"
        ));
    }
    let deployment = model.model.trim();
    if deployment.is_empty() {
        return Err(anyhow!(
            "Azure OpenAI requires the model identifier to be the deployment name"
        ));
    }
    let mut url = reqwest::Url::parse(&base)
        .with_context(|| format!("invalid Azure OpenAI base URL '{base}'"))?;
    if !matches!(url.scheme(), "https" | "http") {
        return Err(anyhow!("Azure OpenAI base URL must use http or https"));
    }

    let mut path = url.path().trim_end_matches('/').to_string();
    for suffix in ["/chat/completions", "/embeddings"] {
        if let Some(stripped) = path.strip_suffix(suffix) {
            path = stripped.trim_end_matches('/').to_string();
            break;
        }
    }
    if !path.contains("/openai/deployments/") {
        if path.ends_with("/openai/deployments") {
            path = format!("{path}/{}", encode_path_segment(deployment));
        } else {
            let root = path
                .strip_suffix("/openai")
                .unwrap_or(&path)
                .trim_end_matches('/');
            path = format!(
                "{root}/openai/deployments/{}",
                encode_path_segment(deployment)
            );
        }
    }
    path = format!("{}/{operation}", path.trim_end_matches('/'));
    url.set_path(&path);
    if !url.query_pairs().any(|(key, _)| key == "api-version") {
        url.query_pairs_mut()
            .append_pair("api-version", AZURE_OPENAI_API_VERSION);
    }
    Ok(url.to_string())
}

fn encode_path_segment(input: &str) -> String {
    let mut output = String::new();
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            output.push(byte as char);
        } else {
            output.push_str(&format!("%{byte:02X}"));
        }
    }
    output
}

fn credential_key(model: &ModelConfig, credential: Option<&Credential>) -> Result<Option<String>> {
    let Some(credential) = credential else {
        return Ok(None);
    };
    if credential.provider != model.provider {
        return Err(anyhow!("credential provider does not match model provider"));
    }
    get_api_key(&credential.id)
}

fn base_url(model: &ModelConfig, credential: Option<&Credential>) -> String {
    let configured = credential
        .map(|credential| credential.base_url.trim())
        .filter(|value| !value.is_empty());
    let base = configured.unwrap_or_else(|| model.provider.default_base_url());
    if base.is_empty() && model.provider == ProviderKind::OpenAiCompatible {
        "http://127.0.0.1:1234/v1".to_string()
    } else {
        base.trim_end_matches('/').to_string()
    }
}

fn anthropic_base_url(model: &ModelConfig, credential: Option<&Credential>) -> String {
    base_url(model, credential)
        .trim_end_matches("/v1")
        .to_string()
}

fn response_json(response: reqwest::blocking::Response, operation: &str) -> Result<Value> {
    let response = ensure_success(response, operation)?;
    serde_json::from_str(
        &response
            .text()
            .context("failed to read provider response")?,
    )
    .context("provider response was not valid JSON")
}

fn ensure_success(
    response: reqwest::blocking::Response,
    operation: &str,
) -> Result<reqwest::blocking::Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().unwrap_or_default();
    let truncated = body.chars().take(600).collect::<String>();
    Err(anyhow!(
        "{operation} provider returned HTTP {status}: {truncated}"
    ))
}

fn unsupported(operation: &str, model: &ModelConfig) -> anyhow::Error {
    let note = model
        .provider
        .implementation_note()
        .map(|note| format!(" {note}"))
        .unwrap_or_default();
    anyhow!(
        "{} is not implemented for {} models yet.{}",
        operation,
        model.provider.label(),
        note
    )
}

fn mime_for_audio_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or_default()
        .to_lowercase()
        .as_str()
    {
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        "m4a" => "audio/mp4",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        "ogg" | "oga" => "audio/ogg",
        "opus" => "audio/opus",
        "webm" => "audio/webm",
        _ => "application/octet-stream",
    }
}

pub fn strip_thinking(content: &str) -> String {
    let mut output = content.trim().to_string();
    while let Some(start) = output.find("<think>") {
        if let Some(end_relative) = output[start..].find("</think>") {
            let end = start + end_relative + "</think>".len();
            output.replace_range(start..end, "");
        } else {
            break;
        }
    }
    output.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_thinking_blocks() {
        assert_eq!(strip_thinking("<think>hidden</think>answer"), "answer");
    }

    #[test]
    fn minimax_group_id_reads_jwt_payload() {
        // Payload {"GroupID":"g-123"} base64url-encoded, wrapped in a dummy JWT.
        let payload = "eyJHcm91cElEIjoiZy0xMjMifQ";
        let key = format!("header.{payload}.signature");
        assert_eq!(minimax_group_id(&key), Some("g-123".to_string()));
        assert_eq!(minimax_group_id("not-a-jwt"), None);
        assert_eq!(minimax_group_id("a.!!!.c"), None);
    }

    #[test]
    fn decode_hex_roundtrip() {
        assert_eq!(decode_hex("ff00ab"), Some(vec![0xff, 0x00, 0xab]));
        assert_eq!(decode_hex("abc"), None);
        assert_eq!(decode_hex("zz"), None);
        assert_eq!(decode_hex(""), Some(vec![]));
    }

    #[test]
    fn decode_base64url_handles_unpadded() {
        // "hi" is aGk= in standard base64; JWT payloads drop the padding.
        assert_eq!(decode_base64url("aGk"), Some(b"hi".to_vec()));
        assert_eq!(decode_base64url("aGk="), Some(b"hi".to_vec()));
    }

    #[test]
    fn parses_openai_stream_delta() {
        let data = r#"{"choices":[{"delta":{"content":"hello"}}]}"#;
        assert_eq!(parse_openai_stream_data(data), Some("hello".to_string()));
    }

    #[test]
    fn parses_anthropic_stream_delta() {
        let data = r#"{"type":"content_block_delta","delta":{"type":"text_delta","text":"hello"}}"#;
        assert_eq!(parse_anthropic_stream_data(data), Some("hello".to_string()));
    }

    #[test]
    fn parses_cohere_stream_delta() {
        let data = r#"{"type":"content-delta","delta":{"message":{"content":{"text":"hello"}}}}"#;
        assert_eq!(parse_cohere_stream_data(data), Some("hello".to_string()));
    }

    #[test]
    fn azure_urls_use_deployments_and_default_api_version() {
        let model = ModelConfig::new(
            "Azure chat".to_string(),
            ProviderKind::Azure,
            "gpt-4o-deployment".to_string(),
            ModelType::Chat,
            None,
        );
        let credential = Credential::new(
            "Azure".to_string(),
            ProviderKind::Azure,
            "https://example.openai.azure.com".to_string(),
            true,
        );
        let url = azure_openai_url(&model, Some(&credential), "chat/completions")
            .expect("Azure URL should be constructed");
        assert_eq!(
            url,
            "https://example.openai.azure.com/openai/deployments/gpt-4o-deployment/chat/completions?api-version=2024-10-21"
        );
    }

    #[test]
    fn azure_urls_preserve_configured_api_version_and_operation_normalization() {
        let model = ModelConfig::new(
            "Azure embeddings".to_string(),
            ProviderKind::Azure,
            "embedding-deployment".to_string(),
            ModelType::Embedding,
            None,
        );
        let credential = Credential::new(
            "Azure".to_string(),
            ProviderKind::Azure,
            "https://example.openai.azure.com/openai/deployments/embedding-deployment/chat/completions?api-version=2025-01-01-preview".to_string(),
            true,
        );
        let url = azure_openai_url(&model, Some(&credential), "embeddings")
            .expect("Azure URL should be constructed");
        assert_eq!(
            url,
            "https://example.openai.azure.com/openai/deployments/embedding-deployment/embeddings?api-version=2025-01-01-preview"
        );
    }

    #[test]
    fn vertex_service_account_parsing_reads_required_fields() {
        let account = parse_vertex_service_account(
            r#"{
                "client_email": "bot@example.iam.gserviceaccount.com",
                "private_key": "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----\n",
                "project_id": "example-project"
            }"#,
        )
        .expect("service account should parse");
        assert_eq!(account.client_email, "bot@example.iam.gserviceaccount.com");
        assert_eq!(account.project_id, "example-project");
        assert_eq!(account.token_uri, "https://oauth2.googleapis.com/token");
        assert!(parse_vertex_service_account("{\"client_email\":\"x\"}").is_err());
        assert!(parse_vertex_service_account("not json").is_err());
    }

    #[test]
    fn vertex_location_accepts_bare_region_or_full_host() {
        assert_eq!(vertex_location(None).expect("default"), "us-central1");
        let bare = Credential::new(
            "Vertex".to_string(),
            ProviderKind::Vertex,
            "europe-west4".to_string(),
            true,
        );
        assert_eq!(vertex_location(Some(&bare)).expect("bare"), "europe-west4");
        let full = Credential::new(
            "Vertex".to_string(),
            ProviderKind::Vertex,
            "https://asia-east1-aiplatform.googleapis.com".to_string(),
            true,
        );
        assert_eq!(vertex_location(Some(&full)).expect("full"), "asia-east1");
        let invalid = Credential::new(
            "Vertex".to_string(),
            ProviderKind::Vertex,
            "https://example.com".to_string(),
            true,
        );
        assert!(vertex_location(Some(&invalid)).is_err());
    }

    #[test]
    fn error_classification_matches_upstream_retry_semantics() {
        assert_eq!(
            classify_error_message("chat provider returned HTTP 429: rate limit reached"),
            ErrorKind::Transient
        );
        assert_eq!(
            classify_error_message("embedding provider returned HTTP 503: overloaded"),
            ErrorKind::Transient
        );
        assert_eq!(
            classify_error_message("connection timed out"),
            ErrorKind::Transient
        );
        assert_eq!(
            classify_error_message("HTTP 401: insufficient_quota for current api key"),
            ErrorKind::Permanent
        );
        assert_eq!(
            classify_error_message("credit balance is too low"),
            ErrorKind::Permanent
        );
        assert_eq!(
            classify_error_message("chat provider returned HTTP 400: invalid request"),
            ErrorKind::Permanent
        );
        assert_eq!(
            classify_error_message("chat is not implemented for X models yet"),
            ErrorKind::Permanent
        );
    }

    #[test]
    fn retry_stops_immediately_for_permanent_errors() {
        let mut attempts = 0;
        let result: Result<()> = with_retry(|| {
            attempts += 1;
            Err(anyhow!("HTTP 401: invalid api key"))
        });
        assert!(result.is_err());
        assert_eq!(attempts, 1);
    }

    #[test]
    fn retry_recovers_from_transient_errors() {
        let mut attempts = 0;
        let result: Result<&str> = with_retry(|| {
            attempts += 1;
            if attempts < 3 {
                Err(anyhow!("HTTP 503: overloaded"))
            } else {
                Ok("recovered")
            }
        });
        assert_eq!(result.expect("should recover"), "recovered");
        assert_eq!(attempts, 3);
    }

    #[test]
    fn provider_defaults_cover_major_openai_compatible_services() {
        assert!(
            ProviderKind::OpenRouter
                .default_base_url()
                .contains("openrouter")
        );
        assert!(ProviderKind::Groq.default_base_url().contains("groq"));
        assert!(ProviderKind::Ollama.supports_chat());
        assert!(ProviderKind::Cohere.supports_chat());
        assert!(ProviderKind::Cohere.supports_embeddings());
        assert!(!ProviderKind::Voyage.supports_chat());
    }
}
