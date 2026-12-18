use crate::model::{
    Asset, AssetKind, ChatSession, Credential, EmbeddingChunk, EpisodeProfile, EpisodeStatus,
    ModelConfig, ModelType, Note, NoteType, Notebook, PodcastEpisode, ProviderKind, Source,
    SourceInsight, SpeakerProfile, Transformation, Workspace,
};
use anyhow::{Context, Result, anyhow, bail};
use chrono::{DateTime, NaiveDateTime, Utc};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Debug, Default)]
pub struct LegacyImportSummary {
    pub notebooks: usize,
    pub sources: usize,
    pub notes: usize,
    pub insights: usize,
    pub chat_sessions: usize,
    pub transformations: usize,
    pub credentials: usize,
    pub models: usize,
    pub speaker_profiles: usize,
    pub episode_profiles: usize,
    pub podcast_episodes: usize,
    pub skipped_records: usize,
    pub warnings: Vec<String>,
}

impl LegacyImportSummary {
    pub fn message(&self) -> String {
        format!(
            "Imported {} notebooks, {} sources, {} notes, {} insights, {} chats, {} transformations, {} models, and {} podcast episodes",
            self.notebooks,
            self.sources,
            self.notes,
            self.insights,
            self.chat_sessions,
            self.transformations,
            self.models,
            self.podcast_episodes
        )
    }
}

pub fn import_surreal_dump(workspace: &mut Workspace, input: &str) -> Result<LegacyImportSummary> {
    let (records, mut warnings) = extract_records(input);
    if records.is_empty() {
        bail!("no SurrealDB INSERT or CREATE record statements were found");
    }
    let mut tables: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for (fallback_table, object) in records {
        let table = object
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| id.split(':').next())
            .map(str::to_string)
            .or(fallback_table)
            .unwrap_or_else(|| "unknown".to_string());
        tables.entry(table).or_default().push(object);
    }
    let mut summary = LegacyImportSummary {
        warnings: std::mem::take(&mut warnings),
        ..Default::default()
    };
    let empty = Vec::new();
    let references = tables.get("reference").unwrap_or(&empty).clone();
    let artifacts = tables.get("artifact").unwrap_or(&empty).clone();
    let refers = tables.get("refers_to").unwrap_or(&empty).clone();

    import_credentials(
        workspace,
        tables.get("credential").unwrap_or(&empty),
        &mut summary,
    );
    import_models(
        workspace,
        tables.get("model").unwrap_or(&empty),
        &mut summary,
    );
    import_defaults(workspace, tables.get("open_notebook").unwrap_or(&empty));
    import_notebooks(
        workspace,
        tables.get("notebook").unwrap_or(&empty),
        &mut summary,
    );
    import_sources(
        workspace,
        tables.get("source").unwrap_or(&empty),
        tables.get("source_embedding").unwrap_or(&empty),
        &references,
        &mut summary,
    );
    import_insights(
        workspace,
        tables.get("source_insight").unwrap_or(&empty),
        &mut summary,
    );
    import_notes(
        workspace,
        tables.get("note").unwrap_or(&empty),
        &artifacts,
        &mut summary,
    );
    import_transformations(
        workspace,
        tables.get("transformation").unwrap_or(&empty),
        &mut summary,
    );
    import_chats(
        workspace,
        tables.get("chat_session").unwrap_or(&empty),
        &refers,
        &mut summary,
    );
    let speaker_map = import_speakers(
        workspace,
        tables.get("speaker_profile").unwrap_or(&empty),
        &mut summary,
    );
    import_episode_profiles(
        workspace,
        tables.get("episode_profile").unwrap_or(&empty),
        &speaker_map,
        &mut summary,
    );
    import_episodes(
        workspace,
        tables.get("episode").unwrap_or(&empty),
        &mut summary,
    );

    if summary.credentials > 0 {
        summary.warnings.push("Credential metadata was imported, but legacy encrypted API keys cannot be decrypted; re-enter keys in Models.".into());
    }
    if summary.chat_sessions > 0 {
        summary.warnings.push("Chat metadata was imported without messages because upstream stores messages in SQLite checkpoints; import data/sqlite-db/checkpoints.sqlite separately after this dump.".into());
    }
    Ok(summary)
}

fn import_notebooks(workspace: &mut Workspace, rows: &[Value], summary: &mut LegacyImportSummary) {
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let mut item = Notebook::new(
            text(row, "name").unwrap_or_else(|| "Imported notebook".into()),
            text(row, "description").unwrap_or_default(),
        );
        item.id = id.clone();
        item.archived = row
            .get("archived")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        item.last_viewed_at = row.get("last_viewed_at").and_then(datetime_value);
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.notebooks.insert(id, item);
        summary.notebooks += 1;
    }
}

fn import_sources(
    workspace: &mut Workspace,
    rows: &[Value],
    embedding_rows: &[Value],
    references: &[Value],
    summary: &mut LegacyImportSummary,
) {
    let mut links: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in references {
        if let (Some(source), Some(notebook)) = (ref_field(row, "in"), ref_field(row, "out")) {
            links.entry(source).or_default().push(notebook);
        }
    }
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let asset = row
            .get("asset")
            .and_then(Value::as_object)
            .and_then(|asset| {
                asset
                    .get("file_path")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                    .map(|path| Asset {
                        kind: AssetKind::File,
                        uri: path.into(),
                    })
                    .or_else(|| {
                        asset
                            .get("url")
                            .and_then(Value::as_str)
                            .filter(|v| !v.is_empty())
                            .map(|url| Asset {
                                kind: AssetKind::Url,
                                uri: url.into(),
                            })
                    })
            });
        let mut item = Source::new(
            text(row, "title").unwrap_or_else(|| "Untitled source".into()),
            text(row, "full_text").unwrap_or_default(),
            asset,
            None,
        );
        item.id = id.clone();
        item.topics = strings(row.get("topics"));
        item.notebook_ids = links.get(&id).cloned().unwrap_or_default();
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.sources.insert(id, item);
        summary.sources += 1;
    }
    let mut chunks: BTreeMap<String, Vec<EmbeddingChunk>> = BTreeMap::new();
    for row in embedding_rows {
        if let Some(source_id) = ref_field(row, "source") {
            chunks.entry(source_id).or_default().push(EmbeddingChunk {
                order: row.get("order").and_then(Value::as_u64).unwrap_or_default() as usize,
                content: text(row, "content").unwrap_or_default(),
                embedding: floats(row.get("embedding")),
            });
        }
    }
    for (source_id, mut source_chunks) in chunks {
        if let Some(source) = workspace.sources.get_mut(&source_id) {
            source_chunks.sort_by_key(|chunk| chunk.order);
            source.chunks = source_chunks;
        }
    }
}

fn import_insights(workspace: &mut Workspace, rows: &[Value], summary: &mut LegacyImportSummary) {
    for row in rows {
        let (Some(id), Some(source_id)) = (id_of(row), ref_field(row, "source")) else {
            summary.skipped_records += 1;
            continue;
        };
        let mut item = SourceInsight::new(
            source_id,
            text(row, "insight_type").unwrap_or_else(|| "Insight".into()),
            text(row, "content").unwrap_or_default(),
        );
        item.id = id.clone();
        item.embedding = floats(row.get("embedding"));
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.source_insights.insert(id, item);
        summary.insights += 1;
    }
}

fn import_notes(
    workspace: &mut Workspace,
    rows: &[Value],
    artifacts: &[Value],
    summary: &mut LegacyImportSummary,
) {
    let mut links = BTreeMap::new();
    for row in artifacts {
        if let (Some(note), Some(notebook)) = (ref_field(row, "in"), ref_field(row, "out")) {
            links.entry(note).or_insert(notebook);
        }
    }
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let kind = if text(row, "note_type").as_deref() == Some("ai") {
            NoteType::Ai
        } else {
            NoteType::Human
        };
        let mut item = Note::new(
            text(row, "title").unwrap_or_else(|| "Untitled note".into()),
            text(row, "content").unwrap_or_default(),
            kind,
            links.get(&id).cloned(),
        );
        item.id = id.clone();
        item.embedding = floats(row.get("embedding"));
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.notes.insert(id, item);
        summary.notes += 1;
    }
}

fn import_transformations(
    workspace: &mut Workspace,
    rows: &[Value],
    summary: &mut LegacyImportSummary,
) {
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let name = text(row, "name").unwrap_or_else(|| "imported".into());
        if workspace
            .transformations
            .values()
            .any(|existing| existing.name == name)
        {
            summary.skipped_records += 1;
            continue;
        }
        let mut item = Transformation::new(
            name,
            text(row, "title").unwrap_or_else(|| "Imported transformation".into()),
            text(row, "description").unwrap_or_default(),
            text(row, "prompt").unwrap_or_default(),
            row.get("apply_default")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        );
        item.id = id.clone();
        item.model_id = ref_field(row, "model_id");
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.transformations.insert(id, item);
        summary.transformations += 1;
    }
}

fn import_chats(
    workspace: &mut Workspace,
    rows: &[Value],
    refers: &[Value],
    summary: &mut LegacyImportSummary,
) {
    let mut notebooks = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for row in refers {
        if let (Some(chat), Some(target)) = (ref_field(row, "in"), ref_field(row, "out")) {
            if target.starts_with("notebook:") {
                notebooks.entry(chat).or_insert(target);
            } else if target.starts_with("source:") {
                sources.entry(chat).or_insert(target);
            }
        }
    }
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let mut item = ChatSession::new(
            text(row, "title").unwrap_or_else(|| "Imported chat".into()),
            notebooks.get(&id).cloned(),
            sources.get(&id).cloned(),
        );
        item.id = id.clone();
        item.model_id = ref_field(row, "model_override");
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        if let Some(existing) = workspace.chat_sessions.get(&id) {
            item.messages = existing.messages.clone();
        }
        workspace.chat_sessions.insert(id, item);
        summary.chat_sessions += 1;
    }
}

fn import_credentials(
    workspace: &mut Workspace,
    rows: &[Value],
    summary: &mut LegacyImportSummary,
) {
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let provider_name = text(row, "provider").unwrap_or_default();
        let Some(provider) = provider_kind(&provider_name) else {
            summary.warnings.push(format!(
                "Skipped credential {id}: unknown provider {provider_name}"
            ));
            summary.skipped_records += 1;
            continue;
        };
        let mut item = Credential::new(
            text(row, "name").unwrap_or_else(|| provider.label().into()),
            provider,
            text(row, "base_url")
                .or_else(|| text(row, "endpoint"))
                .unwrap_or_default(),
            false,
        );
        item.id = id.clone();
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.credentials.insert(id, item);
        summary.credentials += 1;
    }
}

fn import_models(workspace: &mut Workspace, rows: &[Value], summary: &mut LegacyImportSummary) {
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let provider_name = text(row, "provider").unwrap_or_default();
        let type_name = text(row, "type").unwrap_or_default();
        let (Some(provider), Some(kind)) =
            (provider_kind(&provider_name), legacy_model_type(&type_name))
        else {
            summary.warnings.push(format!(
                "Skipped model {id}: unsupported provider/type {provider_name}/{type_name}"
            ));
            summary.skipped_records += 1;
            continue;
        };
        let model_name = text(row, "name").unwrap_or_else(|| "imported-model".into());
        let mut item = ModelConfig::new(
            format!("{model_name} ({})", provider.label()),
            provider,
            model_name,
            kind,
            ref_field(row, "credential"),
        );
        item.id = id.clone();
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.models.insert(id, item);
        summary.models += 1;
    }
}

fn import_defaults(workspace: &mut Workspace, rows: &[Value]) {
    let Some(row) = rows
        .iter()
        .find(|row| row.get("id").and_then(Value::as_str) == Some("open_notebook:default_models"))
    else {
        return;
    };
    workspace.settings.default_chat_model = nonempty_ref(row.get("default_chat_model"));
    workspace.settings.default_transformation_model =
        nonempty_ref(row.get("default_transformation_model"));
    workspace.settings.default_embedding_model = nonempty_ref(row.get("default_embedding_model"));
    workspace.settings.default_text_to_speech_model =
        nonempty_ref(row.get("default_text_to_speech_model"));
    workspace.settings.default_speech_to_text_model =
        nonempty_ref(row.get("default_speech_to_text_model"));
}

fn import_speakers(
    workspace: &mut Workspace,
    rows: &[Value],
    summary: &mut LegacyImportSummary,
) -> BTreeMap<String, Vec<String>> {
    let mut map = BTreeMap::new();
    for row in rows {
        let Some(profile_id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let profile_name = text(row, "name").unwrap_or_else(|| "Imported speakers".into());
        let speakers = row
            .get("speakers")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut ids = Vec::new();
        for (index, speaker) in speakers.iter().enumerate() {
            let name = speaker
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Speaker");
            let voice = speaker
                .get("voice_id")
                .and_then(Value::as_str)
                .unwrap_or("default");
            let personality = [
                speaker
                    .get("backstory")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                speaker
                    .get("personality")
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
            ]
            .into_iter()
            .filter(|part| !part.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
            let mut item = SpeakerProfile::new(
                format!("{profile_name} · {name}"),
                voice.into(),
                personality,
            );
            item.id = if index == 0 {
                profile_id.clone()
            } else {
                format!("{profile_id}/speaker-{index}")
            };
            timestamps(row, &mut item.created_at, &mut item.updated_at);
            ids.push(item.id.clone());
            workspace.speaker_profiles.insert(item.id.clone(), item);
            summary.speaker_profiles += 1;
        }
        map.insert(profile_id, ids);
    }
    map
}

fn import_episode_profiles(
    workspace: &mut Workspace,
    rows: &[Value],
    speaker_map: &BTreeMap<String, Vec<String>>,
    summary: &mut LegacyImportSummary,
) {
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let speakers = ref_field(row, "speaker_config")
            .and_then(|legacy| speaker_map.get(&legacy).cloned())
            .unwrap_or_default();
        let mut item = EpisodeProfile::new(
            text(row, "name").unwrap_or_else(|| "Imported episode profile".into()),
            text(row, "description").unwrap_or_default(),
            speakers,
            text(row, "default_briefing").unwrap_or_else(|| {
                "Create an engaging podcast episode grounded in the supplied research.".into()
            }),
        );
        item.id = id.clone();
        item.language = text(row, "language")
            .filter(|language| !language.trim().is_empty() && !language.eq_ignore_ascii_case("en"));
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.episode_profiles.insert(id, item);
        summary.episode_profiles += 1;
    }
}

fn import_episodes(workspace: &mut Workspace, rows: &[Value], summary: &mut LegacyImportSummary) {
    if rows.is_empty() {
        return;
    }
    let notebook_id = workspace
        .notebooks
        .keys()
        .next()
        .cloned()
        .unwrap_or_else(|| {
            let item = Notebook::new(
                "Imported podcast episodes".into(),
                "Episodes imported from a legacy SurrealDB workspace.".into(),
            );
            let id = item.id.clone();
            workspace.notebooks.insert(id.clone(), item);
            summary.notebooks += 1;
            id
        });
    for row in rows {
        let Some(id) = id_of(row) else {
            summary.skipped_records += 1;
            continue;
        };
        let mut item = PodcastEpisode::new(
            notebook_id.clone(),
            None,
            text(row, "name").unwrap_or_else(|| "Imported episode".into()),
        );
        item.id = id.clone();
        item.script = row
            .get("transcript")
            .map(transcript_script)
            .filter(|script| !script.trim().is_empty())
            .unwrap_or_else(|| text(row, "content").unwrap_or_default());
        item.audio_path = text(row, "audio_file").filter(|path| !path.is_empty());
        item.status = if item.audio_path.is_some() {
            EpisodeStatus::AudioReady
        } else if item.script.trim().is_empty() {
            EpisodeStatus::Draft
        } else {
            EpisodeStatus::ScriptReady
        };
        timestamps(row, &mut item.created_at, &mut item.updated_at);
        workspace.podcast_episodes.insert(id, item);
        summary.podcast_episodes += 1;
    }
}

fn transcript_script(value: &Value) -> String {
    let mut lines = Vec::new();
    transcript_lines(value, &mut lines);
    lines.join("\n\n")
}

fn transcript_lines(value: &Value, lines: &mut Vec<String>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| transcript_lines(item, lines)),
        Value::Object(object) => {
            let speaker = object.get("speaker").and_then(Value::as_str);
            let dialogue = object
                .get("dialogue")
                .or_else(|| object.get("text"))
                .or_else(|| object.get("content"))
                .and_then(Value::as_str);
            if let (Some(speaker), Some(dialogue)) = (speaker, dialogue) {
                lines.push(format!("{speaker}: {dialogue}"));
            } else {
                object
                    .values()
                    .for_each(|child| transcript_lines(child, lines));
            }
        }
        _ => {}
    }
}

fn extract_records(input: &str) -> (Vec<(Option<String>, Value)>, Vec<String>) {
    let masked = mask_code(input);
    let mut records = Vec::new();
    let mut warnings = Vec::new();
    for position in keyword_positions(&masked, "INSERT") {
        let Some(relative) = masked[position..].find('[') else {
            continue;
        };
        let bracket = position + relative;
        if bracket - position > 300 {
            continue;
        }
        let table = insert_table(&masked[position..bracket]);
        match Parser::new(input, bracket).parse_value() {
            Ok(Value::Array(items)) => records.extend(
                items
                    .into_iter()
                    .filter(|item| item.is_object())
                    .map(|item| (table.clone(), item)),
            ),
            Ok(_) => warnings.push(format!(
                "INSERT at byte {position} did not contain an array"
            )),
            Err(error) => warnings.push(format!(
                "Could not parse INSERT at byte {position}: {error}"
            )),
        }
    }
    for position in keyword_positions(&masked, "CREATE") {
        let end = masked[position..]
            .find(';')
            .map(|offset| position + offset)
            .unwrap_or(masked.len().min(position + 1000));
        let Some(relative_content) = keyword_positions(&masked[position..end], "CONTENT")
            .into_iter()
            .next()
        else {
            continue;
        };
        let content = position + relative_content;
        let Some(relative) = masked[content..end].find('{') else {
            continue;
        };
        let brace = content + relative;
        match Parser::new(input, brace).parse_value() {
            Ok(object) if object.is_object() => records.push((None, object)),
            Ok(_) => warnings.push(format!(
                "CREATE at byte {position} did not contain an object"
            )),
            Err(error) => warnings.push(format!(
                "Could not parse CREATE at byte {position}: {error}"
            )),
        }
    }
    (records, warnings)
}

fn insert_table(prefix: &str) -> Option<String> {
    let upper = prefix.to_ascii_uppercase();
    let start = upper.find("INTO")? + 4;
    let token = prefix[start..]
        .split_whitespace()
        .next()?
        .trim_matches(|c| c == '`' || c == '[' || c == ';');
    (!token.is_empty()).then(|| token.to_string())
}

fn mask_code(input: &str) -> String {
    let mut bytes = input.as_bytes().to_vec();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' | b'"' => {
                let quote = bytes[i];
                bytes[i] = b' ';
                i += 1;
                while i < bytes.len() {
                    let byte = bytes[i];
                    bytes[i] = if byte == b'\n' { b'\n' } else { b' ' };
                    i += 1;
                    if byte == quote {
                        if i < bytes.len() && bytes[i] == quote {
                            bytes[i] = b' ';
                            i += 1;
                            continue;
                        }
                        break;
                    }
                    if byte == b'\\' && i < bytes.len() {
                        bytes[i] = if bytes[i] == b'\n' { b'\n' } else { b' ' };
                        i += 1;
                    }
                }
            }
            b'-' if i + 1 < bytes.len() && bytes[i + 1] == b'-' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    bytes[i] = b' ';
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn keyword_positions(input: &str, keyword: &str) -> Vec<usize> {
    let upper = input.to_ascii_uppercase();
    let bytes = upper.as_bytes();
    let mut positions = Vec::new();
    let mut start = 0;
    while let Some(relative) = upper.get(start..).and_then(|tail| tail.find(keyword)) {
        let position = start + relative;
        let before = position == 0 || !word_byte(bytes[position - 1]);
        let end = position + keyword.len();
        let after = end >= bytes.len() || !word_byte(bytes[end]);
        if before && after {
            positions.push(position);
        }
        start = end;
    }
    positions
}

fn word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn new(input: &str, byte_pos: usize) -> Self {
        Self {
            chars: input.chars().collect(),
            pos: input[..byte_pos.min(input.len())].chars().count(),
        }
    }
    fn parse_value(&mut self) -> Result<Value> {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.object(),
            Some('[') => self.array(),
            Some('\'') | Some('"') => self.string().map(Value::String),
            Some('d') | Some('u') if self.peek_at(1).is_some_and(|c| c == '\'' || c == '"') => {
                self.pos += 1;
                self.string().map(Value::String)
            }
            Some('-') | Some('0'..='9') => self.number(),
            Some(_) => self.bare(),
            None => Err(anyhow!("unexpected end of input")),
        }
    }
    fn object(&mut self) -> Result<Value> {
        self.expect('{')?;
        let mut object = Map::new();
        loop {
            self.skip_ws();
            if self.consume('}') {
                break;
            }
            let key = if matches!(self.peek(), Some('\'') | Some('"')) {
                self.string()?
            } else {
                self.key()?
            };
            self.expect(':')?;
            object.insert(key, self.parse_value()?);
            self.skip_ws();
            if self.consume('}') {
                break;
            }
            self.expect(',')?;
        }
        Ok(Value::Object(object))
    }
    fn array(&mut self) -> Result<Value> {
        self.expect('[')?;
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.consume(']') {
                break;
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.consume(']') {
                break;
            }
            self.expect(',')?;
        }
        Ok(Value::Array(items))
    }
    fn string(&mut self) -> Result<String> {
        let quote = self.next().ok_or_else(|| anyhow!("expected string"))?;
        let mut output = String::new();
        while let Some(c) = self.next() {
            if c == quote {
                if self.peek() == Some(quote) {
                    self.pos += 1;
                    output.push(quote);
                    continue;
                }
                return Ok(output);
            }
            if c == '\\' {
                let escaped = self.next().ok_or_else(|| anyhow!("unterminated escape"))?;
                output.push(match escaped {
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    other => other,
                });
            } else {
                output.push(c);
            }
        }
        Err(anyhow!("unterminated string"))
    }
    fn number(&mut self) -> Result<Value> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.peek() == Some('.') {
            self.pos += 1;
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some('e') | Some('E')) {
            self.pos += 1;
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.pos += 1;
            }
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let text = self.slice(start, self.pos);
        Ok(Value::from(
            text.parse::<f64>()
                .with_context(|| format!("invalid number {text}"))?,
        ))
    }
    fn bare(&mut self) -> Result<Value> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_whitespace() || matches!(c, ',' | ']' | '}') {
                break;
            }
            self.pos += 1;
        }
        match self.slice(start, self.pos).trim_end_matches(';') {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            "NONE" | "none" | "NULL" | "null" => Ok(Value::Null),
            "" => Err(anyhow!("expected value")),
            token => Ok(Value::String(token.into())),
        }
    }
    fn key(&mut self) -> Result<String> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c == ':' || c.is_whitespace() {
                break;
            }
            self.pos += 1;
        }
        let key = self.slice(start, self.pos);
        if key.is_empty() {
            Err(anyhow!("expected object key"))
        } else {
            Ok(key)
        }
    }
    fn skip_ws(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.pos += 1;
        }
    }
    fn expect(&mut self, expected: char) -> Result<()> {
        self.skip_ws();
        if self.next() == Some(expected) {
            Ok(())
        } else {
            Err(anyhow!("expected '{expected}' at character {}", self.pos))
        }
    }
    fn consume(&mut self, expected: char) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }
    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }
    fn next(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }
    fn slice(&self, start: usize, end: usize) -> String {
        self.chars[start..end].iter().collect()
    }
}

fn id_of(row: &Value) -> Option<String> {
    row.get("id").and_then(Value::as_str).map(str::to_string)
}
fn text(row: &Value, key: &str) -> Option<String> {
    row.get(key)
        .and_then(Value::as_str)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}
fn ref_field(row: &Value, key: &str) -> Option<String> {
    nonempty_ref(row.get(key))
}
fn nonempty_ref(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .filter(|v| v.contains(':'))
        .map(str::to_string)
}
fn strings(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}
fn floats(value: Option<&Value>) -> Vec<f32> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_f64)
                .map(|n| n as f32)
                .collect()
        })
        .unwrap_or_default()
}
fn timestamps(row: &Value, created: &mut DateTime<Utc>, updated: &mut DateTime<Utc>) {
    if let Some(value) = row.get("created").and_then(datetime_value) {
        *created = value;
    }
    if let Some(value) = row.get("updated").and_then(datetime_value) {
        *updated = value;
    }
}
fn datetime_value(value: &Value) -> Option<DateTime<Utc>> {
    let text = value.as_str()?;
    if let Ok(parsed) = DateTime::parse_from_rfc3339(text) {
        return Some(parsed.with_timezone(&Utc));
    }
    for format in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(parsed) = NaiveDateTime::parse_from_str(text.trim_end_matches('Z'), format) {
            return Some(DateTime::from_naive_utc_and_offset(parsed, Utc));
        }
    }
    None
}

fn provider_kind(provider: &str) -> Option<ProviderKind> {
    match provider.to_ascii_lowercase().replace('-', "_").as_str() {
        "openai" => Some(ProviderKind::OpenAi),
        "openai_compatible" => Some(ProviderKind::OpenAiCompatible),
        "anthropic" => Some(ProviderKind::Anthropic),
        "anthropic_compatible" => Some(ProviderKind::AnthropicCompatible),
        "ollama" => Some(ProviderKind::Ollama),
        "omlx" => Some(ProviderKind::Omlx),
        "google" | "gemini" => Some(ProviderKind::Google),
        "groq" => Some(ProviderKind::Groq),
        "mistral" => Some(ProviderKind::Mistral),
        "deepseek" => Some(ProviderKind::DeepSeek),
        "xai" => Some(ProviderKind::Xai),
        "openrouter" => Some(ProviderKind::OpenRouter),
        "dashscope" => Some(ProviderKind::Dashscope),
        "minimax" => Some(ProviderKind::MiniMax),
        "novita" => Some(ProviderKind::Novita),
        "siliconflow" => Some(ProviderKind::SiliconFlow),
        "zai" => Some(ProviderKind::Zai),
        "ppq" | "payperq" => Some(ProviderKind::Ppq),
        "cohere" => Some(ProviderKind::Cohere),
        "voyage" => Some(ProviderKind::Voyage),
        "elevenlabs" => Some(ProviderKind::ElevenLabs),
        "deepgram" => Some(ProviderKind::Deepgram),
        "azure" => Some(ProviderKind::Azure),
        "vertex" => Some(ProviderKind::Vertex),
        _ => None,
    }
}

fn legacy_model_type(kind: &str) -> Option<ModelType> {
    match kind {
        "language" | "chat" => Some(ModelType::Chat),
        "embedding" => Some(ModelType::Embedding),
        "text_to_speech" => Some(ModelType::TextToSpeech),
        "speech_to_text" => Some(ModelType::SpeechToText),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_insert_export_records() {
        let input = r#"
        OPTION IMPORT;
        INSERT INTO notebook [ { id: notebook:abc, name: 'Research', description: 'Notes', archived: false, created: d'2024-01-01T00:00:00Z', updated: d'2024-01-02T00:00:00Z' } ];
        INSERT INTO source [ { id: source:one, title: 'Paper', full_text: 'Full text', asset: { url: 'https://example.com' }, topics: ['ai'] } ];
        INSERT INTO reference [ { id: reference:r1, in: source:one, out: notebook:abc } ];
        "#;
        let (records, warnings) = extract_records(input);
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(records.len(), 3);
        let mut workspace = Workspace::default();
        let summary = import_surreal_dump(&mut workspace, input).unwrap();
        assert_eq!(summary.notebooks, 1);
        assert_eq!(summary.sources, 1);
        let source = workspace.sources.get("source:one").unwrap();
        assert_eq!(source.notebook_ids, vec!["notebook:abc"]);
        assert_eq!(source.full_text, "Full text");
    }

    #[test]
    fn chat_import_preserves_previously_imported_checkpoint_messages() {
        let input = r#"
        INSERT INTO chat_session [ { id: chat_session:abc, title: 'Legacy chat' } ];
        "#;
        let mut workspace = Workspace::default();
        let mut session = ChatSession::new("Orphan checkpoint".into(), None, None);
        session.id = "chat_session:abc".into();
        session
            .messages
            .push(crate::model::ChatMessage::new("user", "preserved"));
        workspace.chat_sessions.insert(session.id.clone(), session);

        import_surreal_dump(&mut workspace, input).expect("chat import succeeds");
        let imported = workspace.chat_sessions.get("chat_session:abc").unwrap();
        assert_eq!(imported.title, "Legacy chat");
        assert_eq!(imported.messages.len(), 1);
        assert_eq!(imported.messages[0].content, "preserved");
    }

    #[test]
    fn transcript_objects_convert_to_script() {
        let value = serde_json::json!({"transcript":{"transcript":[{"speaker":"Host","dialogue":"Hello"},{"speaker":"Guest","dialogue":"Hi"}]}});
        assert_eq!(transcript_script(&value), "Host: Hello\n\nGuest: Hi");
    }
}
