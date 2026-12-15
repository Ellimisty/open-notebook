use crate::model::{ChatMessage, ChatSession, Workspace, now};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, Utc};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Debug, Default)]
pub struct CheckpointImportSummary {
    pub threads_seen: usize,
    pub sessions_updated: usize,
    pub sessions_created: usize,
    pub messages_imported: usize,
    pub skipped_threads: usize,
    pub warnings: Vec<String>,
}

impl CheckpointImportSummary {
    pub fn message(&self) -> String {
        format!(
            "Imported {} messages into {} existing chats and created {} orphan chats from {} checkpoint threads",
            self.messages_imported, self.sessions_updated, self.sessions_created, self.threads_seen
        )
    }
}

#[derive(Debug)]
struct ImportedMessage {
    role: String,
    content: String,
}

pub fn import_checkpoint_db(
    workspace: &mut Workspace,
    path: &Path,
) -> Result<CheckpointImportSummary> {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("failed to open checkpoint database {}", path.display()))?;
    let mut statement = match connection.prepare(
        "SELECT thread_id, type, checkpoint FROM checkpoints \
         WHERE checkpoint_ns = '' ORDER BY thread_id, checkpoint_id DESC",
    ) {
        Ok(statement) => statement,
        Err(error) => {
            bail!(
                "failed to read LangGraph checkpoints table in {}: {error}. Choose the upstream data/sqlite-db/checkpoints.sqlite file.",
                path.display()
            )
        }
    };
    let rows = statement
        .query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?.unwrap_or_default(),
                row.get::<_, Vec<u8>>(2)?,
            ))
        })
        .context("failed to query checkpoint rows")?;

    let mut seen_threads = BTreeSet::new();
    let mut summary = CheckpointImportSummary::default();
    for row in rows {
        let (thread_id, serialization_type, checkpoint) =
            row.context("failed to decode checkpoint row")?;
        if !seen_threads.insert(thread_id.clone()) {
            continue;
        }
        summary.threads_seen += 1;
        match decode_checkpoint_messages(&serialization_type, &checkpoint) {
            Ok((messages, timestamp)) if !messages.is_empty() => {
                import_thread(workspace, &thread_id, messages, timestamp, &mut summary);
            }
            Ok(_) => {
                summary.skipped_threads += 1;
                summary.warnings.push(format!(
                    "{thread_id}: latest checkpoint contains no messages"
                ));
            }
            Err(error) => {
                summary.skipped_threads += 1;
                summary.warnings.push(format!(
                    "{thread_id}: could not decode latest checkpoint: {error:#}"
                ));
            }
        }
    }
    if summary.threads_seen == 0 {
        bail!(
            "no root LangGraph checkpoint threads were found in {}",
            path.display()
        );
    }
    Ok(summary)
}

fn import_thread(
    workspace: &mut Workspace,
    thread_id: &str,
    messages: Vec<ImportedMessage>,
    timestamp: DateTime<Utc>,
    summary: &mut CheckpointImportSummary,
) {
    let existing_key = workspace
        .chat_sessions
        .keys()
        .find(|key| checkpoint_thread_matches(key, thread_id))
        .cloned();
    let session_key = if let Some(key) = existing_key {
        if workspace
            .chat_sessions
            .get(&key)
            .is_some_and(|session| !session.messages.is_empty())
        {
            summary.skipped_threads += 1;
            summary.warnings.push(format!(
                "{thread_id}: existing chat already has messages; left it unchanged"
            ));
            return;
        }
        summary.sessions_updated += 1;
        key
    } else {
        let mut session = ChatSession::new(
            format!("Imported checkpoint {}", short_thread_label(thread_id)),
            None,
            None,
        );
        session.id = thread_id.to_string();
        session.created_at = timestamp;
        session.updated_at = timestamp;
        let key = session.id.clone();
        workspace.chat_sessions.insert(key.clone(), session);
        summary.sessions_created += 1;
        key
    };

    if let Some(session) = workspace.chat_sessions.get_mut(&session_key) {
        session.messages = messages
            .into_iter()
            .map(|message| {
                let mut imported = ChatMessage::new(message.role, message.content);
                imported.created_at = timestamp;
                imported
            })
            .collect();
        session.updated_at = timestamp.max(session.updated_at);
        summary.messages_imported += session.messages.len();
    }
}

fn checkpoint_thread_matches(session_id: &str, thread_id: &str) -> bool {
    session_id == thread_id
        || session_id.strip_prefix("chat_session:") == Some(thread_id)
        || thread_id.strip_prefix("chat_session:") == Some(session_id)
}

fn short_thread_label(thread_id: &str) -> String {
    let key = thread_id.rsplit(':').next().unwrap_or(thread_id);
    key.chars().take(8).collect()
}

fn decode_checkpoint_messages(
    serialization_type: &str,
    bytes: &[u8],
) -> Result<(Vec<ImportedMessage>, DateTime<Utc>)> {
    let checkpoint = match serialization_type {
        "msgpack" => decode_msgpack_checkpoint(bytes)?,
        "json" => serde_json::from_slice(bytes).context("checkpoint JSON was not valid")?,
        other => {
            return Err(anyhow!(
                "unsupported checkpoint serialization type '{other}'"
            ));
        }
    };
    let timestamp = checkpoint
        .get("ts")
        .and_then(Value::as_str)
        .and_then(|value| DateTime::parse_from_rfc3339(value).ok())
        .map(|value| value.with_timezone(&Utc))
        .unwrap_or_else(now);
    let messages = checkpoint
        .get("channel_values")
        .and_then(|channels| channels.get("messages"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("checkpoint did not contain channel_values.messages"))?
        .iter()
        .filter_map(imported_message)
        .collect::<Vec<_>>();
    Ok((messages, timestamp))
}

fn imported_message(value: &Value) -> Option<ImportedMessage> {
    let object = if let Some(kwargs) = constructor_kwargs(value) {
        kwargs
    } else {
        value.as_object()?
    };
    let content = object.get("content").and_then(content_text)?;
    if content.trim().is_empty() {
        return None;
    }
    let raw_type = object
        .get("type")
        .and_then(Value::as_str)
        .or_else(|| object.get("_class").and_then(Value::as_str))
        .unwrap_or("unknown")
        .trim_start_matches('_')
        .trim_end_matches("MessageChunk")
        .trim_end_matches("Message")
        .to_lowercase();
    let role = match raw_type.as_str() {
        "human" | "user" => "user",
        "ai" | "assistant" => "assistant",
        "system" => "system",
        "chat" => match object.get("role").and_then(Value::as_str) {
            Some("user") | Some("human") => "user",
            Some("system") => "system",
            _ => "assistant",
        },
        _ => "assistant",
    };
    Some(ImportedMessage {
        role: role.to_string(),
        content,
    })
}

fn constructor_kwargs(value: &Value) -> Option<&Map<String, Value>> {
    if value.get("type").and_then(Value::as_str) != Some("constructor") {
        return None;
    }
    let is_message = value
        .get("id")
        .and_then(Value::as_array)
        .and_then(|parts| parts.last())
        .and_then(Value::as_str)
        .is_some_and(|name| name.ends_with("Message") || name.ends_with("MessageChunk"));
    if is_message {
        value.get("kwargs").and_then(Value::as_object)
    } else {
        None
    }
}

fn content_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Array(parts) => {
            let text = parts
                .iter()
                .filter_map(|part| {
                    part.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| part.as_str())
                })
                .collect::<Vec<_>>()
                .join("");
            if text.is_empty() { None } else { Some(text) }
        }
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
enum MsgValue {
    Nil,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Float(f64),
    String(String),
    Binary(Vec<u8>),
    Array(Vec<MsgValue>),
    Map(Vec<(MsgValue, MsgValue)>),
    Ext(i8, Vec<u8>),
}

fn decode_msgpack_checkpoint(bytes: &[u8]) -> Result<Value> {
    let (value, consumed) = parse_msgpack(bytes, 0)?;
    if consumed != bytes.len() {
        return Err(anyhow!(
            "msgpack checkpoint had {} trailing byte(s)",
            bytes.len() - consumed
        ));
    }
    Ok(msgpack_to_json(&value))
}

fn msgpack_to_json(value: &MsgValue) -> Value {
    match value {
        MsgValue::Nil => Value::Null,
        MsgValue::Bool(value) => Value::Bool(*value),
        MsgValue::Int(value) => Value::Number((*value).into()),
        MsgValue::UInt(value) => Value::Number((*value).into()),
        MsgValue::Float(value) => serde_json::Number::from_f64(*value)
            .map(Value::Number)
            .unwrap_or(Value::Null),
        MsgValue::String(value) => Value::String(value.clone()),
        MsgValue::Binary(bytes) => Value::String(format!("<{} binary bytes>", bytes.len())),
        MsgValue::Array(values) => Value::Array(values.iter().map(msgpack_to_json).collect()),
        MsgValue::Map(entries) => Value::Object(
            entries
                .iter()
                .map(|(key, value)| (msgpack_key(key), msgpack_to_json(value)))
                .collect(),
        ),
        MsgValue::Ext(code, data) => ext_to_json(*code, data),
    }
}

fn msgpack_key(value: &MsgValue) -> String {
    match value {
        MsgValue::String(value) => value.clone(),
        MsgValue::Int(value) => value.to_string(),
        MsgValue::UInt(value) => value.to_string(),
        MsgValue::Bool(value) => value.to_string(),
        _ => format!("{value:?}"),
    }
}

fn ext_to_json(code: i8, data: &[u8]) -> Value {
    let Ok((inner, _)) = parse_msgpack(data, 0) else {
        return Value::Null;
    };
    if let MsgValue::Array(items) = &inner
        && matches!(code, 0..=5)
        && items.len() > 2
    {
        let class_name = match items.get(1) {
            Some(MsgValue::String(value)) => value.as_str(),
            _ => "",
        };
        let payload = msgpack_to_json(&items[2]);
        if let Value::Object(mut object) = payload {
            if !class_name.is_empty() {
                object.insert("_class".to_string(), Value::String(class_name.to_string()));
            }
            return Value::Object(object);
        }
        return payload;
    }
    msgpack_to_json(&inner)
}

fn parse_msgpack(bytes: &[u8], depth: usize) -> Result<(MsgValue, usize)> {
    if depth > 100 {
        return Err(anyhow!("msgpack value is nested too deeply"));
    }
    let Some(&marker) = bytes.first() else {
        return Err(anyhow!("unexpected end of msgpack data"));
    };
    let mut position = 1;
    let value = match marker {
        0x00..=0x7f => MsgValue::UInt(marker as u64),
        0x80..=0x8f => {
            let len = (marker & 0x0f) as usize;
            let (entries, used) = parse_msgpack_map(&bytes[position..], len, depth + 1)?;
            position += used;
            MsgValue::Map(entries)
        }
        0x90..=0x9f => {
            let len = (marker & 0x0f) as usize;
            let (items, used) = parse_msgpack_array(&bytes[position..], len, depth + 1)?;
            position += used;
            MsgValue::Array(items)
        }
        0xa0..=0xbf => {
            let len = (marker & 0x1f) as usize;
            MsgValue::String(string_bytes(take(bytes, &mut position, len)?))
        }
        0xc0 => MsgValue::Nil,
        0xc1 => return Err(anyhow!("0xc1 is not valid msgpack data")),
        0xc2 => MsgValue::Bool(false),
        0xc3 => MsgValue::Bool(true),
        0xc4 => {
            let len = read_u8(bytes, &mut position)? as usize;
            MsgValue::Binary(take(bytes, &mut position, len)?.to_vec())
        }
        0xc5 => {
            let len = read_u16(bytes, &mut position)? as usize;
            MsgValue::Binary(take(bytes, &mut position, len)?.to_vec())
        }
        0xc6 => {
            let len = read_u32(bytes, &mut position)? as usize;
            MsgValue::Binary(take(bytes, &mut position, len)?.to_vec())
        }
        0xc7 => {
            let len = read_u8(bytes, &mut position)? as usize;
            let code = read_i8(bytes, &mut position)?;
            MsgValue::Ext(code, take(bytes, &mut position, len)?.to_vec())
        }
        0xc8 => {
            let len = read_u16(bytes, &mut position)? as usize;
            let code = read_i8(bytes, &mut position)?;
            MsgValue::Ext(code, take(bytes, &mut position, len)?.to_vec())
        }
        0xc9 => {
            let len = read_u32(bytes, &mut position)? as usize;
            let code = read_i8(bytes, &mut position)?;
            MsgValue::Ext(code, take(bytes, &mut position, len)?.to_vec())
        }
        0xca => MsgValue::Float(f32::from_bits(read_u32(bytes, &mut position)?) as f64),
        0xcb => MsgValue::Float(f64::from_bits(read_u64(bytes, &mut position)?)),
        0xcc => MsgValue::UInt(read_u8(bytes, &mut position)? as u64),
        0xcd => MsgValue::UInt(read_u16(bytes, &mut position)? as u64),
        0xce => MsgValue::UInt(read_u32(bytes, &mut position)? as u64),
        0xcf => MsgValue::UInt(read_u64(bytes, &mut position)?),
        0xd0 => MsgValue::Int(read_i8(bytes, &mut position)? as i64),
        0xd1 => MsgValue::Int(read_i16(bytes, &mut position)? as i64),
        0xd2 => MsgValue::Int(read_i32(bytes, &mut position)? as i64),
        0xd3 => MsgValue::Int(read_i64(bytes, &mut position)?),
        0xd4..=0xd8 => {
            let len = match marker {
                0xd4 => 1,
                0xd5 => 2,
                0xd6 => 4,
                0xd7 => 8,
                _ => 16,
            };
            let code = read_i8(bytes, &mut position)?;
            MsgValue::Ext(code, take(bytes, &mut position, len)?.to_vec())
        }
        0xd9 => {
            let len = read_u8(bytes, &mut position)? as usize;
            MsgValue::String(string_bytes(take(bytes, &mut position, len)?))
        }
        0xda => {
            let len = read_u16(bytes, &mut position)? as usize;
            MsgValue::String(string_bytes(take(bytes, &mut position, len)?))
        }
        0xdb => {
            let len = read_u32(bytes, &mut position)? as usize;
            MsgValue::String(string_bytes(take(bytes, &mut position, len)?))
        }
        0xdc => {
            let len = read_u16(bytes, &mut position)? as usize;
            let (items, used) = parse_msgpack_array(&bytes[position..], len, depth + 1)?;
            position += used;
            MsgValue::Array(items)
        }
        0xdd => {
            let len = read_u32(bytes, &mut position)? as usize;
            let (items, used) = parse_msgpack_array(&bytes[position..], len, depth + 1)?;
            position += used;
            MsgValue::Array(items)
        }
        0xde => {
            let len = read_u16(bytes, &mut position)? as usize;
            let (entries, used) = parse_msgpack_map(&bytes[position..], len, depth + 1)?;
            position += used;
            MsgValue::Map(entries)
        }
        0xdf => {
            let len = read_u32(bytes, &mut position)? as usize;
            let (entries, used) = parse_msgpack_map(&bytes[position..], len, depth + 1)?;
            position += used;
            MsgValue::Map(entries)
        }
        0xe0..=0xff => MsgValue::Int((marker as i8) as i64),
    };
    Ok((value, position))
}

fn parse_msgpack_array(bytes: &[u8], len: usize, depth: usize) -> Result<(Vec<MsgValue>, usize)> {
    let mut items = Vec::with_capacity(len.min(1024));
    let mut used = 0;
    for _ in 0..len {
        let (item, item_used) = parse_msgpack(&bytes[used..], depth)?;
        used += item_used;
        items.push(item);
    }
    Ok((items, used))
}

fn parse_msgpack_map(
    bytes: &[u8],
    len: usize,
    depth: usize,
) -> Result<(Vec<(MsgValue, MsgValue)>, usize)> {
    let mut entries = Vec::with_capacity(len.min(1024));
    let mut used = 0;
    for _ in 0..len {
        let (key, key_used) = parse_msgpack(&bytes[used..], depth)?;
        used += key_used;
        let (value, value_used) = parse_msgpack(&bytes[used..], depth)?;
        used += value_used;
        entries.push((key, value));
    }
    Ok((entries, used))
}

fn string_bytes(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).to_string()
}

fn take<'a>(bytes: &'a [u8], position: &mut usize, len: usize) -> Result<&'a [u8]> {
    let end = position
        .checked_add(len)
        .ok_or_else(|| anyhow!("msgpack length overflow"))?;
    if end > bytes.len() {
        return Err(anyhow!("truncated msgpack data"));
    }
    let data = &bytes[*position..end];
    *position = end;
    Ok(data)
}

fn read_exact<const N: usize>(bytes: &[u8], position: &mut usize) -> Result<[u8; N]> {
    take(bytes, position, N)?
        .try_into()
        .map_err(|_| anyhow!("failed to read fixed-width msgpack integer"))
}

fn read_u8(bytes: &[u8], position: &mut usize) -> Result<u8> {
    Ok(read_exact::<1>(bytes, position)?[0])
}

fn read_i8(bytes: &[u8], position: &mut usize) -> Result<i8> {
    Ok(read_u8(bytes, position)? as i8)
}

fn read_u16(bytes: &[u8], position: &mut usize) -> Result<u16> {
    Ok(u16::from_be_bytes(read_exact(bytes, position)?))
}

fn read_i16(bytes: &[u8], position: &mut usize) -> Result<i16> {
    Ok(i16::from_be_bytes(read_exact(bytes, position)?))
}

fn read_u32(bytes: &[u8], position: &mut usize) -> Result<u32> {
    Ok(u32::from_be_bytes(read_exact(bytes, position)?))
}

fn read_i32(bytes: &[u8], position: &mut usize) -> Result<i32> {
    Ok(i32::from_be_bytes(read_exact(bytes, position)?))
}

fn read_u64(bytes: &[u8], position: &mut usize) -> Result<u64> {
    Ok(u64::from_be_bytes(read_exact(bytes, position)?))
}

fn read_i64(bytes: &[u8], position: &mut usize) -> Result<i64> {
    Ok(i64::from_be_bytes(read_exact(bytes, position)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(output: &mut Vec<u8>, value: &str) {
        if value.len() < 32 {
            output.push(0xa0 | value.len() as u8);
        } else {
            output.push(0xd9);
            output.push(value.len() as u8);
        }
        output.extend_from_slice(value.as_bytes());
    }

    fn push_array_header(output: &mut Vec<u8>, len: usize) {
        assert!(len < 16);
        output.push(0x90 | len as u8);
    }

    fn push_map_header(output: &mut Vec<u8>, len: usize) {
        assert!(len < 16);
        output.push(0x80 | len as u8);
    }

    fn push_message_ext(output: &mut Vec<u8>, class_name: &str, content: &str, message_type: &str) {
        let mut payload = Vec::new();
        push_array_header(&mut payload, 4);
        push_str(&mut payload, "langchain_core.messages.human");
        push_str(&mut payload, class_name);
        push_map_header(&mut payload, 2);
        push_str(&mut payload, "content");
        push_str(&mut payload, content);
        push_str(&mut payload, "type");
        push_str(&mut payload, message_type);
        push_str(&mut payload, "model_validate_json");
        if payload.len() < 256 {
            output.push(0xc7);
            output.push(payload.len() as u8);
        } else {
            output.push(0xc8);
            output.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        output.push(5);
        output.extend_from_slice(&payload);
    }

    fn synthetic_msgpack_checkpoint() -> Vec<u8> {
        let mut output = Vec::new();
        push_map_header(&mut output, 3);
        push_str(&mut output, "v");
        output.push(1);
        push_str(&mut output, "ts");
        push_str(&mut output, "2025-01-02T03:04:05Z");
        push_str(&mut output, "channel_values");
        push_map_header(&mut output, 1);
        push_str(&mut output, "messages");
        push_array_header(&mut output, 2);
        push_message_ext(
            &mut output,
            "HumanMessage",
            "What is in this notebook?",
            "human",
        );
        push_message_ext(
            &mut output,
            "AIMessage",
            "The notebook contains research.",
            "ai",
        );
        output
    }

    #[test]
    fn decodes_langchain_msgpack_messages() {
        let (messages, _) = decode_checkpoint_messages("msgpack", &synthetic_msgpack_checkpoint())
            .expect("synthetic checkpoint decodes");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, "What is in this notebook?");
        assert_eq!(messages[1].role, "assistant");
    }

    #[test]
    fn decodes_reference_langgraph_msgpack_checkpoint() {
        let hex = "87a17601a27473b9323032352d30312d30325430333a30343a30352b30303a3030a26964a178ae6368616e6e656c5f76616c75657381a86d6573736167657392c7a00594bd6c616e67636861696e5f636f72652e6d657373616765732e68756d616eac48756d616e4d65737361676586a7636f6e74656e74b95768617420697320696e2074686973206e6f7465626f6f6b3fb16164646974696f6e616c5f6b776172677380b1726573706f6e73655f6d6574616461746180a474797065a568756d616ea46e616d65c0a26964a26d31b36d6f64656c5f76616c69646174655f6a736f6ec7cd0594ba6c616e67636861696e5f636f72652e6d657373616765732e6169a941494d65737361676589a7636f6e74656e74bf546865206e6f7465626f6f6b20636f6e7461696e732072657365617263682eb16164646974696f6e616c5f6b776172677380b1726573706f6e73655f6d6574616461746180a474797065a26169a46e616d65c0a26964a26d32aa746f6f6c5f63616c6c7390b2696e76616c69645f746f6f6c5f63616c6c7390ae75736167655f6d65746164617461c0b36d6f64656c5f76616c69646174655f6a736f6eb06368616e6e656c5f76657273696f6e7380ad76657273696f6e735f7365656e80b0757064617465645f6368616e6e656c7391a86d65737361676573";
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).expect("hex byte"))
            .collect::<Vec<_>>();
        let (messages, _) = decode_checkpoint_messages("msgpack", &bytes)
            .expect("reference LangGraph checkpoint decodes");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, "What is in this notebook?");
        assert_eq!(messages[1].role, "assistant");
        assert_eq!(messages[1].content, "The notebook contains research.");
    }

    #[test]
    fn decodes_legacy_json_constructor_messages() {
        let checkpoint = serde_json::json!({
            "ts": "2025-01-02T03:04:05Z",
            "channel_values": {
                "messages": [{
                    "lc": 1,
                    "type": "constructor",
                    "id": ["langchain", "schema", "messages", "HumanMessage"],
                    "kwargs": {"content": "hello", "type": "human"}
                }]
            }
        });
        let bytes = serde_json::to_vec(&checkpoint).expect("serialize checkpoint");
        let (messages, _) = decode_checkpoint_messages("json", &bytes).expect("json decodes");
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, "user");
        assert_eq!(messages[0].content, "hello");
    }

    #[test]
    fn imports_latest_sqlite_checkpoint_into_matching_session() {
        let path = std::env::temp_dir().join(format!(
            "open-notebook-checkpoints-{}.sqlite",
            uuid::Uuid::new_v4()
        ));
        let connection = Connection::open(&path).expect("create checkpoint database");
        connection
            .execute_batch(
                "CREATE TABLE checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT,
                    checkpoint BLOB,
                    metadata BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );",
            )
            .expect("create checkpoints table");
        connection
            .execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, type, checkpoint, metadata) VALUES (?1, '', ?2, 'msgpack', ?3, X'')",
                rusqlite::params![
                    "chat_session:abc",
                    "00000000-0000-0000-0000-000000000002",
                    synthetic_msgpack_checkpoint()
                ],
            )
            .expect("insert checkpoint");
        drop(connection);

        let mut workspace = Workspace::default();
        let mut session = ChatSession::new("Legacy chat".into(), None, None);
        session.id = "chat_session:abc".into();
        workspace.chat_sessions.insert(session.id.clone(), session);

        let summary = import_checkpoint_db(&mut workspace, &path).expect("import checkpoints");
        let _ = std::fs::remove_file(path);
        assert_eq!(summary.sessions_updated, 1);
        assert_eq!(summary.messages_imported, 2);
        assert_eq!(
            workspace.chat_sessions["chat_session:abc"].messages[1].content,
            "The notebook contains research."
        );
    }
}
