use crate::model::{Credential, ModelConfig, ProviderKind};
use anyhow::{Context, Result, anyhow};
use keyring::Entry;
use reqwest::blocking::Client;
use serde_json::{Value, json};
use std::time::Duration;

const KEYRING_SERVICE: &str = "open-notebook-rust";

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

pub fn chat_completion(
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let client = http_client()?;
    match model.provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible => {
            openai_compatible_chat(&client, model, credential, messages)
        }
        ProviderKind::Ollama => ollama_chat(&client, model, credential, messages),
        ProviderKind::Anthropic => anthropic_chat(&client, model, credential, messages),
    }
}

pub fn embedding(
    model: &ModelConfig,
    credential: Option<&Credential>,
    input: &str,
) -> Result<Vec<f32>> {
    let client = http_client()?;
    match model.provider {
        ProviderKind::OpenAi | ProviderKind::OpenAiCompatible => {
            let url = format!("{}/embeddings", base_url(model, credential));
            let body = json!({ "model": model.model, "input": input });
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
        ProviderKind::Ollama => {
            let root = base_url(model, credential);
            let body = json!({ "model": model.model, "input": input });
            let response = client
                .post(format!("{root}/api/embed"))
                .json(&body)
                .send()
                .context("Ollama embedding request failed")?;
            let value = response_json(response, "Ollama embedding")?;
            if let Some(values) = value.pointer("/embeddings/0").and_then(Value::as_array) {
                return values
                    .iter()
                    .map(|value| {
                        value
                            .as_f64()
                            .map(|number| number as f32)
                            .ok_or_else(|| anyhow!("embedding contains a non-numeric value"))
                    })
                    .collect();
            }
            value
                .get("embedding")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("Ollama embedding response did not contain embeddings"))?
                .iter()
                .map(|value| {
                    value
                        .as_f64()
                        .map(|number| number as f32)
                        .ok_or_else(|| anyhow!("embedding contains a non-numeric value"))
                })
                .collect()
        }
        ProviderKind::Anthropic => Err(anyhow!(
            "Anthropic does not expose an embedding API compatible with this port"
        )),
    }
}

pub fn test_model_connection(
    model: &ModelConfig,
    credential: Option<&Credential>,
) -> Result<String> {
    match model.model_type {
        crate::model::ModelType::Embedding => embedding(model, credential, "connection test")
            .map(|vector| format!("Embedding model responded with {} dimensions", vector.len())),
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
    let url = format!("{}/chat/completions", base_url(model, credential));
    let body = json!({
        "model": model.model,
        "messages": messages.iter().map(|(role, content)| json!({"role": role, "content": content})).collect::<Vec<_>>(),
        "temperature": 0.2,
    });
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

fn ollama_chat(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let url = format!("{}/api/chat", base_url(model, credential));
    let body = json!({
        "model": model.model,
        "messages": messages.iter().map(|(role, content)| json!({"role": role, "content": content})).collect::<Vec<_>>(),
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

fn anthropic_chat(
    client: &Client,
    model: &ModelConfig,
    credential: Option<&Credential>,
    messages: &[(String, String)],
) -> Result<String> {
    let root = base_url(model, credential);
    let system = messages
        .iter()
        .filter(|(role, _)| role == "system")
        .map(|(_, content)| content.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let anthropic_messages = messages
        .iter()
        .filter(|(role, _)| role != "system")
        .map(|(role, content)| json!({"role": if role == "assistant" { "assistant" } else { "user" }, "content": content}))
        .collect::<Vec<_>>();
    let mut body = json!({
        "model": model.model,
        "max_tokens": 4096,
        "messages": anthropic_messages,
    });
    if !system.is_empty() {
        body["system"] = Value::String(system);
    }
    let mut request = client
        .post(format!("{root}/v1/messages"))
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

fn http_client() -> Result<Client> {
    Client::builder()
        .timeout(Duration::from_secs(180))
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
        Ok(request.bearer_auth(key))
    } else {
        Ok(request)
    }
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
    let default = match model.provider {
        ProviderKind::OpenAi => "https://api.openai.com/v1",
        ProviderKind::Anthropic => "https://api.anthropic.com",
        ProviderKind::Ollama => "http://127.0.0.1:11434",
        ProviderKind::OpenAiCompatible => "",
    };
    let base = configured.unwrap_or(default);
    if base.is_empty() && model.provider == ProviderKind::OpenAiCompatible {
        "http://127.0.0.1:1234/v1".to_string()
    } else {
        base.trim_end_matches('/').to_string()
    }
}

fn response_json(response: reqwest::blocking::Response, operation: &str) -> Result<Value> {
    let status = response.status();
    let body = response
        .text()
        .context("failed to read provider response")?;
    if !status.is_success() {
        let truncated = body.chars().take(600).collect::<String>();
        return Err(anyhow!(
            "{operation} provider returned HTTP {status}: {truncated}"
        ));
    }
    serde_json::from_str(&body).context("provider response was not valid JSON")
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
}
