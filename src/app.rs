use crate::ai;
use crate::citations::{CitationTarget, citation_key, extract_citations, resolve_citation};
use crate::discovery;
use crate::i18n::tr;
use crate::import::{chunk_text, extract_file, fetch_url, truncate_chars};
use crate::model::{
    ChatMessage, ChatSession, Credential, EpisodeProfile, EpisodeStatus, Id, ModelConfig,
    ModelType, Note, NoteType, Notebook, PodcastEpisode, ProviderKind, Source, SourceInsight,
    SpeakerProfile, Transformation, Workspace, now,
};
use crate::search::{SearchResult, lexical_search, vector_search};
use crate::store::Store;
use egui::{Color32, Context, RichText};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tab {
    Notebook,
    Search,
    Chat,
    Transformations,
    Models,
    Podcasts,
    Settings,
}

enum BackgroundEvent {
    ChatDelta {
        session_id: Id,
        delta: String,
    },
    Chat {
        session_id: Id,
        result: Result<String, String>,
    },
    UrlImport {
        notebook_id: Option<Id>,
        url: String,
        result: Result<(String, String), String>,
    },
    AudioTranscription {
        notebook_id: Option<Id>,
        path: String,
        result: Result<String, String>,
    },
    Transformation {
        source_id: Id,
        transformation_id: Id,
        result: Result<String, String>,
    },
    TestModel {
        model_name: String,
        result: Result<String, String>,
    },
    VectorIndex {
        result: Result<Vec<EmbeddingUpdate>, String>,
    },
    VectorSearch {
        result: Result<Vec<f32>, String>,
    },
    Ask {
        result: Result<String, String>,
    },
    PodcastScript {
        episode_id: Id,
        result: Result<String, String>,
    },
    PodcastAudio {
        episode_id: Id,
        path: String,
        result: Result<(), String>,
    },
    ModelDiscovery {
        credential_name: String,
        result: Result<Vec<(String, String, crate::model::ModelType)>, String>,
    },
}

#[derive(Debug, Clone)]
enum AutoEmbedItem {
    Source(Id),
    Note(Id),
    Insight(Id),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RebuildMode {
    Missing,
    Existing,
    All,
}

impl RebuildMode {
    fn label(&self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Existing => "existing",
            Self::All => "all",
        }
    }
}

#[derive(Debug)]
enum EmbeddingUpdate {
    Source {
        id: Id,
        chunks: Vec<(usize, String, Vec<f32>)>,
    },
    Note {
        id: Id,
        embedding: Vec<f32>,
    },
    Insight {
        id: Id,
        embedding: Vec<f32>,
    },
}

pub struct OpenNotebookApp {
    store: Store,
    tab: Tab,
    status: String,
    selected_notebook: Option<Id>,
    selected_source: Option<Id>,
    selected_note: Option<Id>,
    selected_chat: Option<Id>,
    selected_transformation: Option<Id>,
    selected_episode_profile: Option<Id>,
    new_notebook_name: String,
    new_notebook_description: String,
    source_title: String,
    source_text: String,
    source_url: String,
    source_file_path: String,
    note_title: String,
    note_content: String,
    search_query: String,
    search_results: Vec<SearchResult>,
    search_answer: String,
    search_current_notebook_only: bool,
    confirm_workspace_import: bool,
    chat_input: String,
    streaming_chats: BTreeMap<Id, String>,
    chat_cancel: BTreeMap<Id, std::sync::Arc<std::sync::atomic::AtomicBool>>,
    transformation_name: String,
    transformation_title: String,
    transformation_description: String,
    transformation_prompt: String,
    credential_name: String,
    credential_provider: ProviderKind,
    credential_base_url: String,
    credential_api_key: String,
    model_name: String,
    model_identifier: String,
    model_provider: ProviderKind,
    model_type: ModelType,
    model_credential_id: Option<Id>,
    speaker_name: String,
    speaker_voice: String,
    speaker_personality: String,
    episode_profile_name: String,
    episode_profile_description: String,
    episode_profile_prompt: String,
    episode_profile_num_segments: usize,
    episode_profile_language: String,
    pending_duplicates: Vec<(Source, Vec<String>)>,
    episode_title: String,
    rebuild_mode: RebuildMode,
    rename_notebook_name: String,
    pending_jobs: VecDeque<String>,
    event_tx: Sender<BackgroundEvent>,
    event_rx: Receiver<BackgroundEvent>,
}

impl OpenNotebookApp {
    pub fn new(store: Store) -> Self {
        let (event_tx, event_rx) = channel();
        let selected_notebook = store.data.notebooks.keys().next().cloned();
        Self {
            store,
            tab: Tab::Notebook,
            status: "Ready".to_string(),
            selected_notebook,
            selected_source: None,
            selected_note: None,
            selected_chat: None,
            selected_transformation: None,
            selected_episode_profile: None,
            new_notebook_name: String::new(),
            new_notebook_description: String::new(),
            source_title: String::new(),
            source_text: String::new(),
            source_url: String::new(),
            source_file_path: String::new(),
            note_title: String::new(),
            note_content: String::new(),
            search_query: String::new(),
            search_results: Vec::new(),
            search_answer: String::new(),
            search_current_notebook_only: false,
            confirm_workspace_import: false,
            chat_input: String::new(),
            streaming_chats: BTreeMap::new(),
            chat_cancel: BTreeMap::new(),
            transformation_name: String::new(),
            transformation_title: String::new(),
            transformation_description: String::new(),
            transformation_prompt: String::new(),
            credential_name: String::new(),
            credential_provider: ProviderKind::OpenAi,
            credential_base_url: String::new(),
            credential_api_key: String::new(),
            model_name: String::new(),
            model_identifier: String::new(),
            model_provider: ProviderKind::OpenAi,
            model_type: ModelType::Chat,
            model_credential_id: None,
            speaker_name: String::new(),
            speaker_voice: String::new(),
            speaker_personality: String::new(),
            episode_profile_name: String::new(),
            episode_profile_description: String::new(),
            episode_profile_prompt: String::new(),
            episode_profile_num_segments: 5,
            episode_profile_language: String::new(),
            pending_duplicates: Vec::new(),
            episode_title: String::new(),
            rebuild_mode: RebuildMode::Missing,
            rename_notebook_name: String::new(),
            pending_jobs: VecDeque::new(),
            event_tx,
            event_rx,
        }
    }

    fn lang(&self) -> crate::i18n::Language {
        crate::i18n::Language::from_code(&self.store.data.settings.language)
    }

    fn save(&mut self, success_message: impl Into<String>) {
        match self.store.save() {
            Ok(()) => self.status = success_message.into(),
            Err(error) => self.status = format!("Failed to save workspace: {error:#}"),
        }
    }

    fn drain_events(&mut self, ctx: &Context) {
        while let Ok(event) = self.event_rx.try_recv() {
            let is_delta = matches!(event, BackgroundEvent::ChatDelta { .. });
            if !is_delta {
                self.pending_jobs.pop_front();
            }
            match event {
                BackgroundEvent::ChatDelta { session_id, delta } => {
                    self.streaming_chats
                        .entry(session_id)
                        .or_default()
                        .push_str(&delta);
                }
                BackgroundEvent::Chat { session_id, result } => {
                    self.chat_cancel.remove(&session_id);
                    match result {
                        Ok(content) => {
                            self.streaming_chats.remove(&session_id);
                            if !content.trim().is_empty()
                                && let Some(session) =
                                    self.store.data.chat_sessions.get_mut(&session_id)
                            {
                                session
                                    .messages
                                    .push(ChatMessage::new("assistant", content));
                                session.updated_at = now();
                            }
                            self.save("Chat response received");
                        }
                        Err(error) => {
                            if let Some(partial) = self.streaming_chats.remove(&session_id)
                                && !partial.trim().is_empty()
                            {
                                if let Some(session) =
                                    self.store.data.chat_sessions.get_mut(&session_id)
                                {
                                    session.messages.push(ChatMessage::new(
                                        "assistant",
                                        format!(
                                            "{partial}

[Generation interrupted: {error}]"
                                        ),
                                    ));
                                    session.updated_at = now();
                                }
                                let _ = self.store.save();
                            }
                            self.status = format!("Chat failed: {error}");
                        }
                    }
                }
                BackgroundEvent::UrlImport {
                    notebook_id,
                    url,
                    result,
                } => match result {
                    Ok((title, text)) => {
                        let source = Source::new(
                            title,
                            text,
                            Some(crate::model::Asset {
                                kind: crate::model::AssetKind::Url,
                                uri: url,
                            }),
                            notebook_id,
                        );
                        self.insert_source_or_flag_duplicate_with(ctx, source, "URL imported");
                    }
                    Err(error) => self.status = format!("URL import failed: {error}"),
                },
                BackgroundEvent::AudioTranscription {
                    notebook_id,
                    path,
                    result,
                } => match result {
                    Ok(text) => {
                        let title = PathBuf::from(&path)
                            .file_stem()
                            .and_then(|stem| stem.to_str())
                            .unwrap_or("Audio transcription")
                            .to_string();
                        let source = Source::new(
                            title,
                            text,
                            Some(crate::model::Asset {
                                kind: crate::model::AssetKind::File,
                                uri: path,
                            }),
                            notebook_id,
                        );
                        self.insert_source_or_flag_duplicate_with(
                            ctx,
                            source,
                            "Audio transcribed and imported",
                        );
                    }
                    Err(error) => self.status = format!("Audio transcription failed: {error}"),
                },
                BackgroundEvent::Transformation {
                    source_id,
                    transformation_id,
                    result,
                } => match result {
                    Ok(content) => {
                        let title = self
                            .store
                            .data
                            .transformations
                            .get(&transformation_id)
                            .map(|transformation| transformation.title.clone())
                            .unwrap_or_else(|| "Insight".to_string());
                        let insight = SourceInsight::new(source_id, title, content);
                        let insight_id = insight.id.clone();
                        self.store
                            .data
                            .source_insights
                            .insert(insight.id.clone(), insight);
                        self.save("Transformation completed");
                        self.auto_embed_item(ctx, AutoEmbedItem::Insight(insight_id));
                    }
                    Err(error) => self.status = format!("Transformation failed: {error}"),
                },
                BackgroundEvent::TestModel { model_name, result } => match result {
                    Ok(message) => self.status = format!("{model_name}: {message}"),
                    Err(error) => self.status = format!("{model_name} failed: {error}"),
                },
                BackgroundEvent::VectorIndex { result } => match result {
                    Ok(updates) => {
                        let count = updates.len();
                        for update in updates {
                            match update {
                                EmbeddingUpdate::Source { id, chunks } => {
                                    if let Some(source) = self.store.data.sources.get_mut(&id) {
                                        source.chunks = chunks
                                            .into_iter()
                                            .map(|(order, content, embedding)| {
                                                crate::model::EmbeddingChunk {
                                                    order,
                                                    content,
                                                    embedding,
                                                }
                                            })
                                            .collect();
                                        source.updated_at = now();
                                    }
                                }
                                EmbeddingUpdate::Note { id, embedding } => {
                                    if let Some(note) = self.store.data.notes.get_mut(&id) {
                                        note.embedding = embedding;
                                        note.updated_at = now();
                                    }
                                }
                                EmbeddingUpdate::Insight { id, embedding } => {
                                    if let Some(insight) =
                                        self.store.data.source_insights.get_mut(&id)
                                    {
                                        insight.embedding = embedding;
                                        insight.updated_at = now();
                                    }
                                }
                            }
                        }
                        self.save(format!("Indexed {count} items"));
                    }
                    Err(error) => self.status = format!("Embedding index failed: {error}"),
                },
                BackgroundEvent::VectorSearch { result } => match result {
                    Ok(embedding) => {
                        self.search_results = vector_search(&self.store.data, &embedding, 30);
                        if self.search_current_notebook_only
                            && let Some(notebook_id) = self.selected_notebook.as_ref()
                        {
                            self.search_results.retain(|result| {
                                result_in_notebook(&self.store.data, result, notebook_id)
                            });
                        }
                        self.status = format!(
                            "Vector search returned {} results",
                            self.search_results.len()
                        );
                    }
                    Err(error) => self.status = format!("Vector search failed: {error}"),
                },
                BackgroundEvent::Ask { result } => match result {
                    Ok(answer) => {
                        self.search_answer = answer;
                        self.status = "Answer generated".to_string();
                    }
                    Err(error) => self.status = format!("Ask failed: {error}"),
                },
                BackgroundEvent::PodcastScript { episode_id, result } => {
                    if let Some(episode) = self.store.data.podcast_episodes.get_mut(&episode_id) {
                        match result {
                            Ok(script) => {
                                episode.script = script;
                                episode.status = EpisodeStatus::ScriptReady;
                                episode.updated_at = now();
                                self.save("Podcast script generated");
                            }
                            Err(error) => {
                                episode.status = EpisodeStatus::Failed(error.clone());
                                episode.updated_at = now();
                                self.status = format!("Podcast generation failed: {error}");
                            }
                        }
                    }
                }
                BackgroundEvent::PodcastAudio {
                    episode_id,
                    path,
                    result,
                } => {
                    if let Some(episode) = self.store.data.podcast_episodes.get_mut(&episode_id) {
                        match result {
                            Ok(()) => {
                                episode.audio_path = Some(path);
                                episode.status = EpisodeStatus::AudioReady;
                                episode.updated_at = now();
                                self.save("Podcast audio generated");
                            }
                            Err(error) => {
                                episode.status = EpisodeStatus::Failed(error.clone());
                                episode.updated_at = now();
                                self.status = format!("Podcast audio failed: {error}");
                            }
                        }
                    }
                }
                BackgroundEvent::ModelDiscovery {
                    credential_name,
                    result,
                } => match result {
                    Ok(discovered) => {
                        let mut added = 0usize;
                        for (model_name, _provider_label, model_type) in discovered {
                            let provider = self
                                .store
                                .data
                                .credentials
                                .values()
                                .find(|credential| credential.name == credential_name)
                                .map(|credential| credential.provider);
                            let credential_id = self
                                .store
                                .data
                                .credentials
                                .values()
                                .find(|credential| credential.name == credential_name)
                                .map(|credential| credential.id.clone());
                            let Some(provider) = provider else { continue };
                            let exists = self.store.data.models.values().any(|model| {
                                model.provider == provider
                                    && model.model == model_name
                                    && model.model_type == model_type
                            });
                            if exists {
                                continue;
                            }
                            let config = crate::model::ModelConfig::new(
                                format!("{provider} {model_name}", provider = provider.label()),
                                provider,
                                model_name,
                                model_type,
                                credential_id,
                            );
                            self.set_default_model_if_missing(&config);
                            self.store.data.models.insert(config.id.clone(), config);
                            added += 1;
                        }
                        if added > 0 {
                            self.save(format!("Discovered {added} new model(s)"));
                        } else {
                            self.status = "No new models discovered".to_string();
                        }
                    }
                    Err(error) => {
                        self.status = format!("Model discovery failed: {error}");
                    }
                },
            }
        }
    }

    fn spawn_with_context(
        &mut self,
        ctx: &Context,
        label: impl Into<String>,
        job: impl FnOnce(Sender<BackgroundEvent>) + Send + 'static,
    ) {
        self.pending_jobs.push_back(label.into());
        let tx = self.event_tx.clone();
        let repaint = ctx.clone();
        thread::spawn(move || {
            job(tx);
            repaint.request_repaint();
        });
    }

    fn selected_model(&self, model_type: ModelType) -> Option<(ModelConfig, Option<Credential>)> {
        let settings = &self.store.data.settings;
        let id = match model_type {
            ModelType::Chat => settings.default_chat_model.as_ref(),
            ModelType::Transformation => settings
                .default_transformation_model
                .as_ref()
                .or(settings.default_chat_model.as_ref()),
            ModelType::Embedding => settings.default_embedding_model.as_ref(),
            ModelType::TextToSpeech => settings.default_text_to_speech_model.as_ref(),
            ModelType::SpeechToText => settings.default_speech_to_text_model.as_ref(),
        }?;
        let model = self.store.data.models.get(id)?.clone();
        let credential = model
            .credential_id
            .as_ref()
            .and_then(|credential_id| self.store.data.credentials.get(credential_id))
            .cloned();
        Some((model, credential))
    }

    /// Rough token estimate mirroring upstream's `token_count` closely enough
    /// for the 105,000-token large-context threshold: English text averages
    /// about four characters per token.
    fn estimate_tokens(text: &str) -> usize {
        text.chars().count() / 4
    }

    /// Pick the model for a language task the way upstream's
    /// `provision_langchain_model` does: content over 105,000 tokens upgrades
    /// to the configured large-context model ahead of any explicit override,
    /// then the explicit override, then the workspace default.
    fn provisioned_model(
        &self,
        content: &str,
        explicit: Option<(ModelConfig, Option<Credential>)>,
        model_type: ModelType,
    ) -> Option<(ModelConfig, Option<Credential>)> {
        if Self::estimate_tokens(content) > 105_000
            && let Some(id) = self.store.data.settings.large_context_model.as_ref()
            && let Some(model) = self.store.data.models.get(id).cloned()
        {
            let credential = model
                .credential_id
                .as_ref()
                .and_then(|credential_id| self.store.data.credentials.get(credential_id))
                .cloned();
            return Some((model, credential));
        }
        explicit.or_else(|| self.selected_model(model_type))
    }

    fn model_override_pair(
        &self,
        model_id: Option<&Id>,
        model_type: ModelType,
    ) -> Option<(ModelConfig, Option<Credential>)> {
        let model = self.store.data.models.get(model_id?)?;
        let valid_language_model = matches!(
            model.model_type,
            ModelType::Chat | ModelType::Transformation
        );
        if model_type == ModelType::Chat && !valid_language_model {
            return None;
        }
        if model_type != ModelType::Chat && model.model_type != model_type {
            return None;
        }
        let credential = model
            .credential_id
            .as_ref()
            .and_then(|credential_id| self.store.data.credentials.get(credential_id))
            .cloned();
        Some((model.clone(), credential))
    }

    /// Delete a source together with the insights and chat sessions that
    /// reference it, matching upstream's cascading delete.
    fn delete_source_cascade(&mut self, source_id: &Id) {
        self.store.data.sources.remove(source_id);
        let insight_ids = self
            .store
            .data
            .source_insights
            .values()
            .filter(|insight| &insight.source_id == source_id)
            .map(|insight| insight.id.clone())
            .collect::<Vec<_>>();
        for id in insight_ids {
            self.store.data.source_insights.remove(&id);
        }
        let chat_ids = self
            .store
            .data
            .chat_sessions
            .values()
            .filter(|session| session.source_id.as_ref() == Some(source_id))
            .map(|session| session.id.clone())
            .collect::<Vec<_>>();
        for id in chat_ids {
            self.store.data.chat_sessions.remove(&id);
            if self.selected_chat.as_ref() == Some(&id) {
                self.selected_chat = None;
            }
        }
        if self.selected_source.as_ref() == Some(source_id) {
            self.selected_source = None;
        }
    }

    /// Delete a notebook with its notes, chats, and episodes. Sources are
    /// unlinked rather than deleted because they can belong to several
    /// notebooks; orphaned sources remain manageable from search.
    fn delete_notebook_cascade(&mut self, notebook_id: &Id) {
        self.store.data.notebooks.remove(notebook_id);
        let note_ids = self
            .store
            .data
            .notes
            .values()
            .filter(|note| note.notebook_id.as_ref() == Some(notebook_id))
            .map(|note| note.id.clone())
            .collect::<Vec<_>>();
        for id in note_ids {
            self.store.data.notes.remove(&id);
            if self.selected_note.as_ref() == Some(&id) {
                self.selected_note = None;
            }
        }
        let chat_ids = self
            .store
            .data
            .chat_sessions
            .values()
            .filter(|session| session.notebook_id.as_ref() == Some(notebook_id))
            .map(|session| session.id.clone())
            .collect::<Vec<_>>();
        for id in chat_ids {
            self.store.data.chat_sessions.remove(&id);
            if self.selected_chat.as_ref() == Some(&id) {
                self.selected_chat = None;
            }
        }
        let episode_ids = self
            .store
            .data
            .podcast_episodes
            .values()
            .filter(|episode| &episode.notebook_id == notebook_id)
            .map(|episode| episode.id.clone())
            .collect::<Vec<_>>();
        for id in episode_ids {
            self.store.data.podcast_episodes.remove(&id);
        }
        for source in self.store.data.sources.values_mut() {
            if source.notebook_ids.iter().any(|id| id == notebook_id) {
                source.notebook_ids.retain(|id| id != notebook_id);
                source.updated_at = now();
            }
        }
        if self.selected_notebook.as_ref() == Some(notebook_id) {
            self.selected_notebook = self.store.data.notebooks.keys().next().cloned();
        }
    }

    /// Remove a model and clear every default or per-chat reference to it.
    fn delete_model_cascade(&mut self, model_id: &Id) {
        self.store.data.models.remove(model_id);
        let settings = &mut self.store.data.settings;
        for default in [
            &mut settings.default_chat_model,
            &mut settings.default_transformation_model,
            &mut settings.default_embedding_model,
            &mut settings.default_podcast_model,
            &mut settings.default_text_to_speech_model,
            &mut settings.default_speech_to_text_model,
        ] {
            if default.as_ref() == Some(model_id) {
                *default = None;
            }
        }
        for session in self.store.data.chat_sessions.values_mut() {
            if session.model_id.as_ref() == Some(model_id) {
                session.model_id = None;
                session.updated_at = now();
            }
        }
        for transformation in self.store.data.transformations.values_mut() {
            if transformation.model_id.as_ref() == Some(model_id) {
                transformation.model_id = None;
                transformation.updated_at = now();
            }
        }
        for speaker in self.store.data.speaker_profiles.values_mut() {
            if speaker.voice_model_id.as_ref() == Some(model_id) {
                speaker.voice_model_id = None;
                speaker.updated_at = now();
            }
        }
    }

    fn delete_speaker_cascade(&mut self, speaker_id: &Id) {
        self.store.data.speaker_profiles.remove(speaker_id);
        for profile in self.store.data.episode_profiles.values_mut() {
            if profile
                .speaker_profile_ids
                .iter()
                .any(|id| id == speaker_id)
            {
                profile.speaker_profile_ids.retain(|id| id != speaker_id);
                profile.updated_at = now();
            }
        }
    }

    /// Run every transformation flagged `apply_default` against a freshly
    /// ingested source, mirroring upstream's process_source command.
    fn auto_transform_source(&mut self, ctx: &Context, source_id: Id) {
        let transformation_ids = self
            .store
            .data
            .transformations
            .values()
            .filter(|transformation| transformation.apply_default)
            .map(|transformation| transformation.id.clone())
            .collect::<Vec<_>>();
        for transformation_id in transformation_ids {
            self.start_transformation(ctx, transformation_id, source_id.clone());
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.heading(tr(self.lang(), "Open Notebook Rust"));
            ui.separator();
            for (tab, label) in [
                (Tab::Notebook, tr(self.lang(), "Notebook")),
                (Tab::Search, tr(self.lang(), "Search")),
                (Tab::Chat, tr(self.lang(), "Chat")),
                (Tab::Transformations, tr(self.lang(), "Transformations")),
                (Tab::Models, tr(self.lang(), "Models")),
                (Tab::Podcasts, tr(self.lang(), "Podcasts")),
                (Tab::Settings, tr(self.lang(), "Settings")),
            ] {
                if ui.selectable_label(self.tab == tab, label).clicked() {
                    self.tab = tab;
                }
            }
            ui.separator();
            if self.pending_jobs.is_empty() {
                ui.colored_label(Color32::from_rgb(80, 160, 90), &self.status);
            } else {
                ui.colored_label(
                    Color32::from_rgb(220, 170, 60),
                    format!("{} running — {}", self.pending_jobs.len(), self.status),
                );
            }
        });
    }

    fn render_notebook_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Notebooks"));
        ui.label(tr(self.lang(), "Name"));
        ui.add(
            egui::TextEdit::singleline(&mut self.new_notebook_name).hint_text("Research notebook"),
        );
        ui.label(tr(self.lang(), "Description"));
        ui.add(egui::TextEdit::multiline(&mut self.new_notebook_description).desired_rows(2));
        if ui.button(tr(self.lang(), "Create notebook")).clicked()
            && !self.new_notebook_name.trim().is_empty()
        {
            let notebook = Notebook::new(
                self.new_notebook_name.trim().to_string(),
                self.new_notebook_description.trim().to_string(),
            );
            self.selected_notebook = Some(notebook.id.clone());
            self.store
                .data
                .notebooks
                .insert(notebook.id.clone(), notebook);
            self.new_notebook_name.clear();
            self.new_notebook_description.clear();
            self.save("Notebook created");
        }
        ui.separator();
        let notebook_ids = self
            .store
            .data
            .notebooks
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        egui::ScrollArea::vertical().show(ui, |ui| {
            for id in notebook_ids {
                let Some(notebook) = self.store.data.notebooks.get(&id).cloned() else {
                    continue;
                };
                ui.horizontal(|ui| {
                    let label = if notebook.archived {
                        format!("{} (archived)", notebook.name)
                    } else {
                        notebook.name.clone()
                    };
                    if ui
                        .selectable_label(self.selected_notebook.as_ref() == Some(&id), label)
                        .clicked()
                    {
                        self.selected_notebook = Some(id.clone());
                        if let Some(notebook) = self.store.data.notebooks.get_mut(&id) {
                            notebook.last_viewed_at = Some(now());
                        }
                    }
                    if ui
                        .small_button(if notebook.archived {
                            "unarchive"
                        } else {
                            "archive"
                        })
                        .clicked()
                    {
                        if let Some(notebook) = self.store.data.notebooks.get_mut(&id) {
                            notebook.archived = !notebook.archived;
                            notebook.updated_at = now();
                        }
                        self.save("Notebook updated");
                    }
                    if ui.small_button("delete").clicked() {
                        self.delete_notebook_cascade(&id);
                        self.save("Notebook deleted");
                    }
                });
            }
        });
    }

    fn render_notebook_tab(&mut self, ui: &mut egui::Ui) {
        let Some(notebook_id) = self.selected_notebook.clone() else {
            ui.heading(tr(self.lang(), "Create or select a notebook"));
            ui.label(tr(self.lang(), "The notebook is the workspace that groups sources, notes, chats and generated episodes."));
            return;
        };
        let Some(notebook) = self.store.data.notebooks.get(&notebook_id).cloned() else {
            self.selected_notebook = None;
            return;
        };

        // Duplicate-source confirmations, mirroring upstream's warning dialog:
        // the add never blocks silently — the user picks "add anyway" or cancel.
        if !self.pending_duplicates.is_empty() {
            let pending = std::mem::take(&mut self.pending_duplicates);
            let mut keep = Vec::new();
            for (source, duplicates) in pending {
                let mut decision: Option<bool> = None;
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        Color32::from_rgb(220, 170, 60),
                        format!(
                            "Possible duplicate: \"{}\" looks like {}",
                            source.title,
                            duplicates.join(", ")
                        ),
                    );
                    if ui.button(tr(self.lang(), "Add anyway")).clicked() {
                        decision = Some(true);
                    }
                    if ui.button(tr(self.lang(), "Cancel")).clicked() {
                        decision = Some(false);
                    }
                });
                match decision {
                    Some(true) => self.insert_source(ui.ctx(), source, "Source added"),
                    Some(false) => self.status = "Duplicate source dismissed".to_string(),
                    None => keep.push((source, duplicates)),
                }
            }
            self.pending_duplicates = keep;
            ui.separator();
        }

        ui.horizontal(|ui| {
            ui.heading(&notebook.name);
            ui.add(
                egui::TextEdit::singleline(&mut self.rename_notebook_name)
                    .hint_text("rename")
                    .desired_width(160.0),
            );
            if ui.button(tr(self.lang(), "Rename")).clicked()
                && !self.rename_notebook_name.trim().is_empty()
            {
                if let Some(stored) = self.store.data.notebooks.get_mut(&notebook_id) {
                    stored.name = self.rename_notebook_name.trim().to_string();
                    stored.updated_at = now();
                }
                self.rename_notebook_name.clear();
                self.save("Notebook renamed");
            }
        });
        if !notebook.description.is_empty() {
            ui.label(&notebook.description);
        }
        ui.horizontal(|ui| {
            if ui
                .button(tr(self.lang(), "Index notebook embeddings"))
                .clicked()
            {
                self.start_vector_index(ui.ctx());
            }
            ui.label(tr(self.lang(), "mode"));
            for mode in [
                RebuildMode::Missing,
                RebuildMode::Existing,
                RebuildMode::All,
            ] {
                ui.selectable_value(&mut self.rebuild_mode, mode, mode.label());
            }
            ui.label(format!("Data file: {}", self.store.path().display()));
        });
        ui.separator();

        egui::CollapsingHeader::new("Add source")
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(tr(self.lang(), "Title"));
                    ui.add(egui::TextEdit::singleline(&mut self.source_title).desired_width(260.0));
                });
                ui.label(tr(self.lang(), "Paste text or Markdown"));
                ui.add(
                    egui::TextEdit::multiline(&mut self.source_text)
                        .desired_rows(5)
                        .desired_width(f32::INFINITY),
                );
                ui.horizontal(|ui| {
                    if ui.button(tr(self.lang(), "Add pasted text")).clicked()
                        && !self.source_text.trim().is_empty()
                    {
                        let title = if self.source_title.trim().is_empty() {
                            "Pasted text".to_string()
                        } else {
                            self.source_title.trim().to_string()
                        };
                        let source = Source::new(
                            title,
                            self.source_text.trim().to_string(),
                            Some(crate::model::Asset {
                                kind: crate::model::AssetKind::Text,
                                uri: "pasted".to_string(),
                            }),
                            Some(notebook_id.clone()),
                        );
                        self.insert_source_or_flag_duplicate(ui.ctx(), source);
                        self.source_title.clear();
                        self.source_text.clear();
                    }
                    if ui.button(tr(self.lang(), "Choose file")).clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter(
                                "Documents",
                                &[
                                    "txt", "md", "markdown", "pdf", "docx", "epub", "html", "htm",
                                    "csv", "json",
                                ],
                            )
                            .add_filter(
                                "Audio",
                                &[
                                    "mp3", "wav", "m4a", "aac", "flac", "ogg", "oga", "opus",
                                    "webm",
                                ],
                            )
                            .pick_file()
                    {
                        self.source_file_path = path.display().to_string();
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut self.source_file_path)
                            .hint_text("file path")
                            .desired_width(280.0),
                    );
                    if ui.button(tr(self.lang(), "Import file")).clicked()
                        && !self.source_file_path.trim().is_empty()
                    {
                        let path = PathBuf::from(self.source_file_path.trim());
                        if is_audio_path(&path) {
                            self.start_audio_transcription(
                                ui.ctx(),
                                Some(notebook_id.clone()),
                                path,
                            );
                            self.source_file_path.clear();
                        } else {
                            match extract_file(&path) {
                                Ok((title, text)) => {
                                    let source = Source::new(
                                        title,
                                        text,
                                        Some(crate::model::Asset {
                                            kind: crate::model::AssetKind::File,
                                            uri: self.source_file_path.trim().to_string(),
                                        }),
                                        Some(notebook_id.clone()),
                                    );
                                    self.insert_source_or_flag_duplicate_with(
                                        ui.ctx(),
                                        source,
                                        "File imported",
                                    );
                                    self.source_file_path.clear();
                                }
                                Err(error) => {
                                    self.status = format!("File import failed: {error:#}")
                                }
                            }
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(tr(self.lang(), "URL"));
                    ui.add(
                        egui::TextEdit::singleline(&mut self.source_url)
                            .hint_text("https://example.com/article")
                            .desired_width(360.0),
                    );
                    if ui.button(tr(self.lang(), "Fetch URL")).clicked()
                        && !self.source_url.trim().is_empty()
                    {
                        let url = self.source_url.trim().to_string();
                        self.start_url_import(ui.ctx(), Some(notebook_id.clone()), url);
                        self.source_url.clear();
                    }
                });
            });

        ui.separator();
        let sources = self
            .store
            .data
            .sources
            .values()
            .filter(|source| source.notebook_ids.iter().any(|id| id == &notebook_id))
            .cloned()
            .collect::<Vec<_>>();
        let notes = self
            .store
            .data
            .notes
            .values()
            .filter(|note| note.notebook_id.as_ref() == Some(&notebook_id))
            .cloned()
            .collect::<Vec<_>>();

        ui.heading(format!("Sources ({})", sources.len()));
        for source in sources {
            let is_selected = self.selected_source.as_ref() == Some(&source.id);
            let title = format!("{} — {} chars", source.title, source.full_text.len());
            egui::CollapsingHeader::new(title)
                .id_salt(format!("source-{}", source.id))
                .default_open(is_selected)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button(tr(self.lang(), "Select")).clicked() {
                            self.selected_source = Some(source.id.clone());
                        }
                        if ui.button(tr(self.lang(), "Remove from notebook")).clicked() {
                            if let Some(stored) = self.store.data.sources.get_mut(&source.id) {
                                stored.notebook_ids.retain(|id| id != &notebook_id);
                                stored.updated_at = now();
                            }
                            self.save("Source unlinked");
                        }
                        if ui.button(tr(self.lang(), "Delete source")).clicked() {
                            self.delete_source_cascade(&source.id);
                            self.save("Source deleted");
                        }
                        ui.label(format!("{} chunks", source.chunks.len()));
                    });
                    let insights = self
                        .store
                        .data
                        .source_insights
                        .values()
                        .filter(|insight| insight.source_id == source.id)
                        .cloned()
                        .collect::<Vec<_>>();
                    if !insights.is_empty() {
                        ui.label(RichText::new("Insights").strong());
                        for insight in insights {
                            egui::CollapsingHeader::new(&insight.insight_type)
                                .id_salt(format!("insight-{}", insight.id))
                                .show(ui, |ui| {
                                    ui.label(&insight.content);
                                    self.render_citation_buttons(ui, &insight.content);
                                    if ui.button(tr(self.lang(), "Save insight as note")).clicked()
                                    {
                                        let note = Note::new(
                                            insight.insight_type.clone(),
                                            insight.content.clone(),
                                            NoteType::Ai,
                                            Some(notebook_id.clone()),
                                        );
                                        self.selected_note = Some(note.id.clone());
                                        let note_id = note.id.clone();
                                        self.store.data.notes.insert(note.id.clone(), note);
                                        self.save("Insight saved as note");
                                        self.auto_embed_item(
                                            ui.ctx(),
                                            AutoEmbedItem::Note(note_id),
                                        );
                                    }
                                });
                        }
                    }
                    egui::ScrollArea::vertical()
                        .id_salt(format!("source-text-{}", source.id))
                        .max_height(180.0)
                        .show(ui, |ui| {
                            ui.label(truncate_chars(&source.full_text, 12_000));
                        });
                });
        }

        ui.separator();
        ui.heading(format!("Notes ({})", notes.len()));
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Title"));
            ui.add(egui::TextEdit::singleline(&mut self.note_title).desired_width(280.0));
        });
        ui.add(
            egui::TextEdit::multiline(&mut self.note_content)
                .hint_text("Write or paste a note")
                .desired_rows(4)
                .desired_width(f32::INFINITY),
        );
        ui.horizontal(|ui| {
            if ui.button(tr(self.lang(), "Save note")).clicked()
                && !self.note_content.trim().is_empty()
            {
                let title = if self.note_title.trim().is_empty() {
                    "Untitled note".to_string()
                } else {
                    self.note_title.trim().to_string()
                };
                let embed_note_id = if let Some(editing_id) = self.selected_note.clone() {
                    if let Some(note) = self.store.data.notes.get_mut(&editing_id) {
                        note.title = title;
                        note.content = self.note_content.trim().to_string();
                        note.updated_at = now();
                    }
                    Some(editing_id)
                } else {
                    let note = Note::new(
                        title,
                        self.note_content.trim().to_string(),
                        NoteType::Human,
                        Some(notebook_id.clone()),
                    );
                    self.selected_note = Some(note.id.clone());
                    let note_id = note.id.clone();
                    self.store.data.notes.insert(note.id.clone(), note);
                    Some(note_id)
                };
                self.note_title.clear();
                self.note_content.clear();
                self.selected_note = None;
                self.save("Note saved");
                if let Some(note_id) = embed_note_id {
                    self.auto_embed_item(ui.ctx(), AutoEmbedItem::Note(note_id));
                }
            }
            if ui.button(tr(self.lang(), "Clear editor")).clicked() {
                self.selected_note = None;
                self.note_title.clear();
                self.note_content.clear();
            }
        });
        for note in notes {
            egui::CollapsingHeader::new(&note.title)
                .id_salt(format!("note-{}", note.id))
                .default_open(self.selected_note.as_ref() == Some(&note.id))
                .show(ui, |ui| {
                    ui.label(&note.content);
                    self.render_citation_buttons(ui, &note.content);
                    ui.horizontal(|ui| {
                        if ui.button(tr(self.lang(), "Edit")).clicked() {
                            self.selected_note = Some(note.id.clone());
                            self.note_title = note.title.clone();
                            self.note_content = note.content.clone();
                        }
                        if ui.button(tr(self.lang(), "Delete")).clicked() {
                            self.store.data.notes.remove(&note.id);
                            if self.selected_note.as_ref() == Some(&note.id) {
                                self.selected_note = None;
                            }
                            self.save("Note deleted");
                        }
                    });
                });
        }
    }

    fn render_citation_buttons(&mut self, ui: &mut egui::Ui, text: &str) {
        let actions = extract_citations(text)
            .into_iter()
            .filter_map(|citation| {
                let target = resolve_citation(&self.store.data, &citation)?;
                let label = match &target {
                    CitationTarget::Source(id) => self
                        .store
                        .data
                        .sources
                        .get(id)
                        .map(|source| format!("source: {}", source.title)),
                    CitationTarget::Note(id) => self
                        .store
                        .data
                        .notes
                        .get(id)
                        .map(|note| format!("note: {}", note.title)),
                    CitationTarget::Insight(id) => self
                        .store
                        .data
                        .source_insights
                        .get(id)
                        .map(|insight| format!("insight: {}", insight.insight_type)),
                }?;
                Some((target, truncate_chars(&label, 42)))
            })
            .collect::<Vec<_>>();
        if actions.is_empty() {
            return;
        }
        ui.horizontal_wrapped(|ui| {
            ui.weak(tr(self.lang(), "Citations"));
            for (target, label) in actions {
                if ui.small_button(label).clicked() {
                    self.open_citation_target(&target);
                }
            }
        });
    }

    fn open_citation_target(&mut self, target: &CitationTarget) {
        match target {
            CitationTarget::Source(source_id) => {
                if let Some(source) = self.store.data.sources.get(source_id)
                    && let Some(notebook_id) = source.notebook_ids.first()
                {
                    self.selected_notebook = Some(notebook_id.clone());
                }
                self.selected_source = Some(source_id.clone());
                self.tab = Tab::Notebook;
            }
            CitationTarget::Note(note_id) => {
                if let Some(note) = self.store.data.notes.get(note_id).cloned() {
                    if let Some(notebook_id) = note.notebook_id {
                        self.selected_notebook = Some(notebook_id);
                    }
                    self.selected_note = Some(note.id.clone());
                    self.note_title = note.title;
                    self.note_content = note.content;
                    self.tab = Tab::Notebook;
                }
            }
            CitationTarget::Insight(insight_id) => {
                if let Some(insight) = self.store.data.source_insights.get(insight_id) {
                    let source_id = insight.source_id.clone();
                    if let Some(source) = self.store.data.sources.get(&source_id)
                        && let Some(notebook_id) = source.notebook_ids.first()
                    {
                        self.selected_notebook = Some(notebook_id.clone());
                    }
                    self.selected_source = Some(source_id);
                    self.tab = Tab::Notebook;
                }
            }
        }
    }

    fn render_search_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Search"));
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.search_query)
                    .hint_text("Search sources, notes and insights")
                    .desired_width(420.0),
            );
            if ui.button(tr(self.lang(), "Lexical search")).clicked() {
                self.search_results = lexical_search(&self.store.data, &self.search_query, 30);
                if self.search_current_notebook_only
                    && let Some(notebook_id) = self.selected_notebook.as_ref()
                {
                    self.search_results
                        .retain(|result| result_in_notebook(&self.store.data, result, notebook_id));
                }
                self.status = format!(
                    "Lexical search returned {} results",
                    self.search_results.len()
                );
            }
            if ui.button(tr(self.lang(), "Vector search")).clicked() {
                self.start_vector_search(ui.ctx());
            }
            if ui.button(tr(self.lang(), "Ask with model")).clicked() {
                self.start_ask(ui.ctx());
            }
            ui.checkbox(
                &mut self.search_current_notebook_only,
                "only selected notebook",
            );
        });
        ui.label(tr(self.lang(), "Lexical search is always local. Vector search uses the configured embedding model and only searches indexed content. Ask grounds the configured chat model in the current results."));
        ui.separator();
        if !self.search_answer.is_empty() {
            ui.group(|ui| {
                ui.label(RichText::new("Answer").strong());
                ui.label(&self.search_answer);
                self.render_citation_buttons(ui, &self.search_answer.clone());
                if ui.button(tr(self.lang(), "Save answer as note")).clicked() {
                    if let Some(notebook_id) = self.selected_notebook.clone() {
                        let title = format!("Answer: {}", self.search_query.trim());
                        let note = Note::new(
                            title,
                            self.search_answer.clone(),
                            NoteType::Ai,
                            Some(notebook_id),
                        );
                        let note_id = note.id.clone();
                        self.store.data.notes.insert(note.id.clone(), note);
                        self.save("Answer saved as note");
                        self.auto_embed_item(ui.ctx(), AutoEmbedItem::Note(note_id));
                    } else {
                        self.status = "Select a notebook before saving the answer".to_string();
                    }
                }
            });
            ui.separator();
        }
        let results = self.search_results.clone();
        egui::ScrollArea::vertical().show(ui, |ui| {
            for result in results {
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        if ui.link(RichText::new(&result.title).strong()).clicked() {
                            match result.kind {
                                crate::search::SearchResultKind::Source => {
                                    self.selected_source = Some(result.item_id.clone());
                                    self.tab = Tab::Notebook;
                                }
                                crate::search::SearchResultKind::Note => {
                                    if let Some(note) =
                                        self.store.data.notes.get(&result.item_id).cloned()
                                    {
                                        self.selected_note = Some(note.id.clone());
                                        self.note_title = note.title;
                                        self.note_content = note.content;
                                        self.tab = Tab::Notebook;
                                    }
                                }
                                crate::search::SearchResultKind::Insight => {
                                    if let Some(insight) =
                                        self.store.data.source_insights.get(&result.item_id)
                                    {
                                        self.selected_source = Some(insight.source_id.clone());
                                        self.tab = Tab::Notebook;
                                    }
                                }
                            }
                        }
                        ui.weak(format!("{:?} · score {:.3}", result.kind, result.score));
                    });
                    ui.label(&result.snippet);
                });
            }
        });
    }

    fn render_chat_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Chat"));
        ui.horizontal(|ui| {
            if ui.button(tr(self.lang(), "New notebook chat")).clicked() {
                let title = format!("Chat {}", self.store.data.chat_sessions.len() + 1);
                let session = ChatSession::new(title, self.selected_notebook.clone(), None);
                self.selected_chat = Some(session.id.clone());
                self.store
                    .data
                    .chat_sessions
                    .insert(session.id.clone(), session);
                self.save("Chat session created");
            }
            if let Some(source_id) = self.selected_source.clone()
                && ui.button(tr(self.lang(), "New source chat")).clicked()
            {
                let title = self
                    .store
                    .data
                    .sources
                    .get(&source_id)
                    .map(|source| format!("Chat: {}", source.title))
                    .unwrap_or_else(|| "Source chat".to_string());
                let session = ChatSession::new(title, None, Some(source_id));
                self.selected_chat = Some(session.id.clone());
                self.store
                    .data
                    .chat_sessions
                    .insert(session.id.clone(), session);
                self.save("Source chat created");
            }
        });

        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Session"));
            let selected_title = self
                .selected_chat
                .as_ref()
                .and_then(|id| self.store.data.chat_sessions.get(id))
                .map(|session| session.title.clone())
                .unwrap_or_else(|| "Select".to_string());
            egui::ComboBox::from_id_salt("chat-session-picker")
                .selected_text(selected_title)
                .show_ui(ui, |ui| {
                    let sessions = self
                        .store
                        .data
                        .chat_sessions
                        .values()
                        .cloned()
                        .collect::<Vec<_>>();
                    for session in sessions {
                        if ui
                            .selectable_label(
                                self.selected_chat.as_ref() == Some(&session.id),
                                &session.title,
                            )
                            .clicked()
                        {
                            self.selected_chat = Some(session.id.clone());
                        }
                    }
                });

            if let Some(chat_id) = self.selected_chat.clone()
                && ui.small_button("Delete chat").clicked()
            {
                self.store.data.chat_sessions.remove(&chat_id);
                self.selected_chat = None;
                self.save("Chat session deleted");
                return;
            }
            if let Some(chat_id) = self.selected_chat.clone() {
                let current_model_id = self
                    .store
                    .data
                    .chat_sessions
                    .get(&chat_id)
                    .and_then(|session| session.model_id.clone());
                let current_model_label = current_model_id
                    .as_ref()
                    .and_then(|id| self.store.data.models.get(id))
                    .map(|model| model.name.clone())
                    .unwrap_or_else(|| "Default".to_string());
                ui.label(tr(self.lang(), "Model"));
                let mut model_selection = None;
                egui::ComboBox::from_id_salt("chat-model-picker")
                    .selected_text(current_model_label)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(
                                current_model_id.is_none(),
                                tr(self.lang(), "Default"),
                            )
                            .clicked()
                        {
                            model_selection = Some(None);
                        }
                        let models = self
                            .store
                            .data
                            .models
                            .values()
                            .filter(|model| {
                                matches!(
                                    model.model_type,
                                    ModelType::Chat | ModelType::Transformation
                                )
                            })
                            .cloned()
                            .collect::<Vec<_>>();
                        for model in models {
                            if ui
                                .selectable_label(
                                    current_model_id.as_ref() == Some(&model.id),
                                    &model.name,
                                )
                                .clicked()
                            {
                                model_selection = Some(Some(model.id.clone()));
                            }
                        }
                    });
                if let Some(selection) = model_selection
                    && let Some(session) = self.store.data.chat_sessions.get_mut(&chat_id)
                {
                    session.model_id = selection;
                    session.updated_at = now();
                    self.save("Chat model override updated");
                }
            }
        });
        ui.separator();

        let Some(session_id) = self.selected_chat.clone() else {
            ui.label(tr(self.lang(), "Create or select a chat session."));
            return;
        };
        let Some(session) = self.store.data.chat_sessions.get(&session_id).cloned() else {
            return;
        };
        let height = ui.available_height() - 110.0;
        egui::ScrollArea::vertical()
            .id_salt("chat-messages")
            .max_height(height.max(180.0))
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for message in &session.messages {
                    let (label, color) = match message.role.as_str() {
                        "user" => ("You", Color32::from_rgb(80, 130, 220)),
                        "assistant" => ("Assistant", Color32::from_rgb(90, 170, 110)),
                        _ => ("System", Color32::GRAY),
                    };
                    ui.vertical(|ui| {
                        ui.colored_label(color, RichText::new(label).strong());
                        ui.label(&message.content);
                        if message.role == "assistant" {
                            self.render_citation_buttons(ui, &message.content);
                        }
                        ui.add_space(8.0);
                    });
                }
                if let Some(partial) = self.streaming_chats.get(&session_id).cloned() {
                    ui.vertical(|ui| {
                        ui.colored_label(
                            Color32::from_rgb(90, 170, 110),
                            RichText::new("Assistant · streaming").strong(),
                        );
                        ui.label(&partial);
                        self.render_citation_buttons(ui, &partial);
                        ui.add_space(8.0);
                    });
                }
            });
        ui.separator();
        ui.add(
            egui::TextEdit::multiline(&mut self.chat_input)
                .hint_text("Ask about this notebook or source")
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        );
        // The cancel flag exists from job spawn until the final event, so it
        // also covers the wait for the first token.
        let is_streaming = self.chat_cancel.contains_key(&session_id);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!is_streaming, egui::Button::new("Send"))
                .clicked()
                && !self.chat_input.trim().is_empty()
            {
                let content = self.chat_input.trim().to_string();
                self.chat_input.clear();
                if let Some(session) = self.store.data.chat_sessions.get_mut(&session_id) {
                    session.messages.push(ChatMessage::new("user", content));
                    session.updated_at = now();
                }
                self.save("Message added");
                self.start_chat_completion(ui.ctx(), session_id.clone());
            }
            // Mirroring upstream: stopping keeps the partial answer in the turn.
            if is_streaming
                && ui.button(tr(self.lang(), "Stop")).clicked()
                && let Some(flag) = self.chat_cancel.get(&session_id)
            {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
    }

    fn render_transformations_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Transformations"));
        ui.label(
            "Transformations are reusable prompts that convert sources into structured insights.",
        );
        ui.separator();
        ui.heading(tr(self.lang(), "Run"));
        let transformations = self
            .store
            .data
            .transformations
            .values()
            .cloned()
            .collect::<Vec<_>>();
        let sources = self
            .store
            .data
            .sources
            .values()
            .cloned()
            .collect::<Vec<_>>();
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Transformation"));
            let selected = self
                .selected_transformation
                .as_ref()
                .and_then(|id| self.store.data.transformations.get(id))
                .map(|transformation| transformation.title.clone())
                .unwrap_or_else(|| "Select".to_string());
            egui::ComboBox::from_id_salt("transformation-picker")
                .selected_text(selected)
                .show_ui(ui, |ui| {
                    for transformation in &transformations {
                        if ui
                            .selectable_label(
                                self.selected_transformation.as_ref() == Some(&transformation.id),
                                &transformation.title,
                            )
                            .clicked()
                        {
                            self.selected_transformation = Some(transformation.id.clone());
                        }
                    }
                });
            ui.label(tr(self.lang(), "Source"));
            let selected_source_title = self
                .selected_source
                .as_ref()
                .and_then(|id| self.store.data.sources.get(id))
                .map(|source| source.title.clone())
                .unwrap_or_else(|| "Select".to_string());
            egui::ComboBox::from_id_salt("source-picker")
                .selected_text(selected_source_title)
                .show_ui(ui, |ui| {
                    for source in &sources {
                        if ui
                            .selectable_label(
                                self.selected_source.as_ref() == Some(&source.id),
                                &source.title,
                            )
                            .clicked()
                        {
                            self.selected_source = Some(source.id.clone());
                        }
                    }
                });
            if ui.button(tr(self.lang(), "Run transformation")).clicked() {
                if let (Some(transformation_id), Some(source_id)) = (
                    self.selected_transformation.clone(),
                    self.selected_source.clone(),
                ) {
                    self.start_transformation(ui.ctx(), transformation_id, source_id);
                } else {
                    self.status = "Select a transformation and a source first".to_string();
                }
            }
        });
        ui.separator();
        for transformation in transformations {
            egui::CollapsingHeader::new(&transformation.title)
                .id_salt(format!("transformation-{}", transformation.id))
                .show(ui, |ui| {
                    ui.label(&transformation.description);
                    ui.label(RichText::new("Prompt").strong());
                    ui.label(&transformation.prompt);
                    ui.horizontal(|ui| {
                        let mut apply_default = transformation.apply_default;
                        if ui
                            .checkbox(&mut apply_default, tr(self.lang(), "apply to new sources"))
                            .changed()
                        {
                            if let Some(stored) =
                                self.store.data.transformations.get_mut(&transformation.id)
                            {
                                stored.apply_default = apply_default;
                                stored.updated_at = now();
                            }
                            let _ = self.store.save();
                        }
                        if ui.button(tr(self.lang(), "Delete")).clicked() {
                            self.store.data.transformations.remove(&transformation.id);
                            if self.selected_transformation.as_ref() == Some(&transformation.id) {
                                self.selected_transformation = None;
                            }
                            self.save("Transformation deleted");
                        }
                    });
                });
        }
        ui.separator();
        ui.heading(tr(self.lang(), "Create transformation"));
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Name"));
            ui.add(egui::TextEdit::singleline(&mut self.transformation_name).desired_width(160.0));
            ui.label(tr(self.lang(), "Title"));
            ui.add(egui::TextEdit::singleline(&mut self.transformation_title).desired_width(180.0));
        });
        ui.add(
            egui::TextEdit::singleline(&mut self.transformation_description)
                .hint_text("Description")
                .desired_width(f32::INFINITY),
        );
        ui.add(
            egui::TextEdit::multiline(&mut self.transformation_prompt)
                .hint_text("Prompt template")
                .desired_rows(4)
                .desired_width(f32::INFINITY),
        );
        if ui
            .button(tr(self.lang(), "Create transformation"))
            .clicked()
            && !self.transformation_name.trim().is_empty()
            && !self.transformation_prompt.trim().is_empty()
        {
            let transformation = Transformation::new(
                self.transformation_name.trim().to_string(),
                if self.transformation_title.trim().is_empty() {
                    self.transformation_name.trim().to_string()
                } else {
                    self.transformation_title.trim().to_string()
                },
                self.transformation_description.trim().to_string(),
                self.transformation_prompt.trim().to_string(),
                false,
            );
            self.store
                .data
                .transformations
                .insert(transformation.id.clone(), transformation);
            self.transformation_name.clear();
            self.transformation_title.clear();
            self.transformation_description.clear();
            self.transformation_prompt.clear();
            self.save("Transformation created");
        }
    }

    fn render_models_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Models and credentials"));
        ui.label(tr(self.lang(), "API keys are stored in the operating-system keyring, never in the workspace JSON. OpenAI-compatible endpoints cover providers such as OpenRouter, LM Studio, DeepSeek, xAI, Groq and many self-hosted gateways."));
        ui.separator();
        ui.heading(tr(self.lang(), "Add credential"));
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Name"));
            ui.add(egui::TextEdit::singleline(&mut self.credential_name).desired_width(180.0));
            ui.label(tr(self.lang(), "Provider"));
            egui::ComboBox::from_id_salt("credential-provider")
                .selected_text(self.credential_provider.label())
                .show_ui(ui, |ui| {
                    for provider in ProviderKind::all() {
                        ui.selectable_value(
                            &mut self.credential_provider,
                            provider,
                            provider.label(),
                        );
                    }
                });
        });
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Base URL"));
            ui.add(
                egui::TextEdit::singleline(&mut self.credential_base_url)
                    .hint_text(if self.credential_provider.default_base_url().is_empty() {
                        "required for this provider"
                    } else {
                        self.credential_provider.default_base_url()
                    })
                    .desired_width(380.0),
            );
        });
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "API key"));
            ui.add(
                egui::TextEdit::singleline(&mut self.credential_api_key)
                    .password(true)
                    .desired_width(380.0),
            );
        });
        if let Some(note) = self.credential_provider.implementation_note() {
            ui.weak(note);
        }
        if ui.button(tr(self.lang(), "Save credential")).clicked()
            && !self.credential_name.trim().is_empty()
        {
            if self.credential_provider.default_base_url().is_empty()
                && self.credential_base_url.trim().is_empty()
            {
                self.status = format!(
                    "{} requires a base URL in the Rust port",
                    self.credential_provider.label()
                );
                return;
            }
            let credential = Credential::new(
                self.credential_name.trim().to_string(),
                self.credential_provider,
                self.credential_base_url.trim().to_string(),
                !self.credential_api_key.trim().is_empty(),
            );
            let id = credential.id.clone();
            if !self.credential_api_key.trim().is_empty()
                && let Err(error) = ai::store_api_key(&id, self.credential_api_key.trim())
            {
                self.status =
                    format!("Credential was not saved because keyring storage failed: {error:#}");
                return;
            }
            self.store.data.credentials.insert(id, credential);
            self.credential_name.clear();
            self.credential_base_url.clear();
            self.credential_api_key.clear();
            self.save("Credential saved");
        }
        ui.separator();
        ui.heading(tr(self.lang(), "Add model"));
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Display name"));
            ui.add(egui::TextEdit::singleline(&mut self.model_name).desired_width(170.0));
            ui.label(tr(self.lang(), "Model"));
            ui.add(
                egui::TextEdit::singleline(&mut self.model_identifier)
                    .hint_text("gpt-4o-mini, llama3.1, ...")
                    .desired_width(220.0),
            );
        });
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Provider"));
            egui::ComboBox::from_id_salt("model-provider")
                .selected_text(self.model_provider.label())
                .show_ui(ui, |ui| {
                    for provider in ProviderKind::all() {
                        ui.selectable_value(&mut self.model_provider, provider, provider.label());
                    }
                });
            ui.label(tr(self.lang(), "Type"));
            egui::ComboBox::from_id_salt("model-type")
                .selected_text(self.model_type.label())
                .show_ui(ui, |ui| {
                    for model_type in ModelType::all() {
                        ui.selectable_value(&mut self.model_type, model_type, model_type.label());
                    }
                });
            ui.label(tr(self.lang(), "Credential"));
            let credential_label = self
                .model_credential_id
                .as_ref()
                .and_then(|id| self.store.data.credentials.get(id))
                .map(|credential| credential.name.clone())
                .unwrap_or_else(|| "None".to_string());
            egui::ComboBox::from_id_salt("model-credential")
                .selected_text(credential_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(
                            self.model_credential_id.is_none(),
                            tr(self.lang(), "None"),
                        )
                        .clicked()
                    {
                        self.model_credential_id = None;
                    }
                    let credentials = self
                        .store
                        .data
                        .credentials
                        .values()
                        .cloned()
                        .collect::<Vec<_>>();
                    for credential in credentials {
                        if credential.provider == self.model_provider
                            && ui
                                .selectable_label(
                                    self.model_credential_id.as_ref() == Some(&credential.id),
                                    &credential.name,
                                )
                                .clicked()
                        {
                            self.model_credential_id = Some(credential.id.clone());
                        }
                    }
                });
        });
        if let Some(note) = self.model_provider.implementation_note() {
            ui.weak(note);
        }
        if ui.button(tr(self.lang(), "Save model")).clicked()
            && !self.model_name.trim().is_empty()
            && !self.model_identifier.trim().is_empty()
        {
            let supported = match self.model_type {
                ModelType::Chat | ModelType::Transformation => self.model_provider.supports_chat(),
                ModelType::Embedding => self.model_provider.supports_embeddings(),
                ModelType::TextToSpeech => self.model_provider.supports_text_to_speech(),
                ModelType::SpeechToText => self.model_provider.supports_speech_to_text(),
            };
            if !supported {
                self.status = format!(
                    "{} does not currently support {} models in the Rust port",
                    self.model_provider.label(),
                    self.model_type.label()
                );
                return;
            }
            let model = ModelConfig::new(
                self.model_name.trim().to_string(),
                self.model_provider,
                self.model_identifier.trim().to_string(),
                self.model_type,
                self.model_credential_id.clone(),
            );
            let id = model.id.clone();
            self.store.data.models.insert(id.clone(), model);
            match self.model_type {
                ModelType::Chat if self.store.data.settings.default_chat_model.is_none() => {
                    self.store.data.settings.default_chat_model = Some(id.clone())
                }
                ModelType::Transformation
                    if self
                        .store
                        .data
                        .settings
                        .default_transformation_model
                        .is_none() =>
                {
                    self.store.data.settings.default_transformation_model = Some(id.clone())
                }
                ModelType::Embedding
                    if self.store.data.settings.default_embedding_model.is_none() =>
                {
                    self.store.data.settings.default_embedding_model = Some(id.clone())
                }
                ModelType::TextToSpeech
                    if self
                        .store
                        .data
                        .settings
                        .default_text_to_speech_model
                        .is_none() =>
                {
                    self.store.data.settings.default_text_to_speech_model = Some(id.clone())
                }
                ModelType::SpeechToText
                    if self
                        .store
                        .data
                        .settings
                        .default_speech_to_text_model
                        .is_none() =>
                {
                    self.store.data.settings.default_speech_to_text_model = Some(id.clone())
                }
                _ => {}
            }
            self.model_name.clear();
            self.model_identifier.clear();
            self.save("Model saved");
        }
        ui.separator();
        ui.heading(tr(self.lang(), "Configured models"));
        let models = self.store.data.models.values().cloned().collect::<Vec<_>>();
        for model in models {
            ui.group(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&model.name).strong());
                    ui.weak(format!(
                        "{} · {} · {}",
                        model.provider.label(),
                        model.model_type.label(),
                        model.model
                    ));
                    if ui.button(tr(self.lang(), "Test")).clicked() {
                        self.start_model_test(ui.ctx(), model.id.clone());
                    }
                    if ui.button(tr(self.lang(), "Delete")).clicked() {
                        self.delete_model_cascade(&model.id);
                        self.save("Model deleted");
                    }
                    match model.model_type {
                        ModelType::Chat => {
                            if ui.button(tr(self.lang(), "Make chat default")).clicked() {
                                self.store.data.settings.default_chat_model =
                                    Some(model.id.clone());
                                self.save("Default chat model updated");
                            }
                        }
                        ModelType::Transformation => {
                            if ui
                                .button(tr(self.lang(), "Make transformation default"))
                                .clicked()
                            {
                                self.store.data.settings.default_transformation_model =
                                    Some(model.id.clone());
                                self.save("Default transformation model updated");
                            }
                        }
                        ModelType::Embedding
                            if ui
                                .button(tr(self.lang(), "Make embedding default"))
                                .clicked() =>
                        {
                            self.store.data.settings.default_embedding_model =
                                Some(model.id.clone());
                            self.save("Default embedding model updated");
                        }
                        ModelType::TextToSpeech
                            if ui
                                .button(tr(self.lang(), "Make text-to-speech default"))
                                .clicked() =>
                        {
                            self.store.data.settings.default_text_to_speech_model =
                                Some(model.id.clone());
                            self.save("Default text-to-speech model updated");
                        }
                        ModelType::SpeechToText
                            if ui
                                .button(tr(self.lang(), "Make speech-to-text default"))
                                .clicked() =>
                        {
                            self.store.data.settings.default_speech_to_text_model =
                                Some(model.id.clone());
                            self.save("Default speech-to-text model updated");
                        }
                        _ => {}
                    }
                });
            });
        }
        ui.separator();
        ui.heading(tr(self.lang(), "Credentials"));
        let credentials = self
            .store
            .data
            .credentials
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for credential in credentials {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&credential.name).strong());
                ui.weak(format!(
                    "{} · key {}",
                    credential.provider.label(),
                    if credential.has_api_key {
                        "stored"
                    } else {
                        "not stored"
                    }
                ));
                if ui.button(tr(self.lang(), "Discover models")).clicked() {
                    self.start_model_discovery(ui.ctx(), credential.clone());
                }
                if ui.button(tr(self.lang(), "Delete")).clicked() {
                    let in_use = self
                        .store
                        .data
                        .models
                        .values()
                        .any(|model| model.credential_id.as_ref() == Some(&credential.id));
                    if in_use {
                        self.status = "Credential is still linked to a model".to_string();
                    } else {
                        if let Err(error) = ai::delete_api_key(&credential.id) {
                            self.status = format!("Failed to delete keyring secret: {error:#}");
                        }
                        self.store.data.credentials.remove(&credential.id);
                        self.save("Credential deleted");
                    }
                }
            });
        }
    }

    fn render_podcasts_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Podcasts"));
        ui.label(tr(self.lang(), "Episodes are generated in two stages (outline, then per-segment transcript) through the configured chat model and synthesized to MP3 with each speaker's voice and voice model."));
        ui.separator();
        ui.heading(tr(self.lang(), "Speaker profiles"));
        let speakers = self
            .store
            .data
            .speaker_profiles
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for speaker in &speakers {
            ui.horizontal(|ui| {
                ui.label(RichText::new(&speaker.name).strong());
                ui.weak(format!(
                    "voice: {} · {}",
                    speaker.voice, speaker.personality
                ));
                let voice_model_label = speaker
                    .voice_model_id
                    .as_ref()
                    .and_then(|id| self.store.data.models.get(id))
                    .map(|model| model.name.clone())
                    .unwrap_or_else(|| "default TTS".to_string());
                let mut voice_model_selection = None;
                egui::ComboBox::from_id_salt(format!("voice-model-{}", speaker.id))
                    .selected_text(voice_model_label)
                    .show_ui(ui, |ui| {
                        if ui
                            .selectable_label(
                                speaker.voice_model_id.is_none(),
                                tr(self.lang(), "default TTS"),
                            )
                            .clicked()
                        {
                            voice_model_selection = Some(None);
                        }
                        for model in self
                            .store
                            .data
                            .models
                            .values()
                            .filter(|model| model.model_type == ModelType::TextToSpeech)
                        {
                            if ui
                                .selectable_label(
                                    speaker.voice_model_id.as_ref() == Some(&model.id),
                                    &model.name,
                                )
                                .clicked()
                            {
                                voice_model_selection = Some(Some(model.id.clone()));
                            }
                        }
                    });
                if let Some(selection) = voice_model_selection {
                    if let Some(stored) = self.store.data.speaker_profiles.get_mut(&speaker.id) {
                        stored.voice_model_id = selection;
                        stored.updated_at = now();
                    }
                    let _ = self.store.save();
                }
                if ui.button(tr(self.lang(), "Delete")).clicked() {
                    self.delete_speaker_cascade(&speaker.id);
                    self.save("Speaker profile deleted");
                }
            });
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.speaker_name)
                    .hint_text("Speaker name")
                    .desired_width(140.0),
            );
            ui.add(
                egui::TextEdit::singleline(&mut self.speaker_voice)
                    .hint_text("Voice")
                    .desired_width(120.0),
            );
            ui.add(
                egui::TextEdit::singleline(&mut self.speaker_personality)
                    .hint_text("Personality")
                    .desired_width(280.0),
            );
            if ui.button(tr(self.lang(), "Add speaker")).clicked()
                && !self.speaker_name.trim().is_empty()
            {
                let speaker = SpeakerProfile::new(
                    self.speaker_name.trim().to_string(),
                    self.speaker_voice.trim().to_string(),
                    self.speaker_personality.trim().to_string(),
                );
                self.store
                    .data
                    .speaker_profiles
                    .insert(speaker.id.clone(), speaker);
                self.speaker_name.clear();
                self.speaker_voice.clear();
                self.speaker_personality.clear();
                self.save("Speaker profile saved");
            }
        });
        ui.separator();
        ui.heading(tr(self.lang(), "Episode profiles"));
        let profiles = self
            .store
            .data
            .episode_profiles
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for profile in &profiles {
            egui::CollapsingHeader::new(&profile.name)
                .id_salt(format!("episode-profile-{}", profile.id))
                .show(ui, |ui| {
                    ui.label(&profile.description);
                    ui.label(format!("{} segments", profile.num_segments));
                    ui.label(&profile.prompt);
                    if ui.button(tr(self.lang(), "Delete profile")).clicked() {
                        self.store.data.episode_profiles.remove(&profile.id);
                        for episode in self.store.data.podcast_episodes.values_mut() {
                            if episode.episode_profile_id.as_ref() == Some(&profile.id) {
                                episode.episode_profile_id = None;
                                episode.updated_at = now();
                            }
                        }
                        if self.selected_episode_profile.as_ref() == Some(&profile.id) {
                            self.selected_episode_profile = None;
                        }
                        self.save("Episode profile deleted");
                    }
                });
        }
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.episode_profile_name)
                    .hint_text("Profile name")
                    .desired_width(160.0),
            );
            ui.add(
                egui::TextEdit::singleline(&mut self.episode_profile_description)
                    .hint_text("Description")
                    .desired_width(240.0),
            );
        });
        ui.add(
            egui::TextEdit::multiline(&mut self.episode_profile_prompt)
                .hint_text("Podcast briefing")
                .desired_rows(3)
                .desired_width(f32::INFINITY),
        );
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Segments"));
            ui.add(egui::DragValue::new(&mut self.episode_profile_num_segments).range(1..=20));
            ui.label(tr(self.lang(), "Language"));
            ui.add(
                egui::TextEdit::singleline(&mut self.episode_profile_language)
                    .hint_text("en")
                    .desired_width(80.0),
            );
        });
        if ui.button(tr(self.lang(), "Add episode profile")).clicked()
            && !self.episode_profile_name.trim().is_empty()
        {
            let speaker_ids = self
                .store
                .data
                .speaker_profiles
                .keys()
                .take(2)
                .cloned()
                .collect::<Vec<_>>();
            let mut profile = EpisodeProfile::new(
                self.episode_profile_name.trim().to_string(),
                self.episode_profile_description.trim().to_string(),
                speaker_ids,
                self.episode_profile_prompt.trim().to_string(),
            );
            profile.num_segments = self.episode_profile_num_segments.clamp(1, 20);
            let language = self.episode_profile_language.trim();
            profile.language = if language.is_empty() || language == "en" {
                None
            } else {
                Some(language.to_string())
            };
            self.store
                .data
                .episode_profiles
                .insert(profile.id.clone(), profile);
            self.episode_profile_name.clear();
            self.episode_profile_description.clear();
            self.episode_profile_prompt.clear();
            self.episode_profile_language.clear();
            self.save("Episode profile saved");
        }
        ui.separator();
        ui.heading(tr(self.lang(), "Generate script"));
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.episode_title)
                    .hint_text("Episode title")
                    .desired_width(240.0),
            );
            let profile_label = self
                .selected_episode_profile
                .as_ref()
                .and_then(|id| self.store.data.episode_profiles.get(id))
                .map(|profile| profile.name.clone())
                .unwrap_or_else(|| "Select profile".to_string());
            egui::ComboBox::from_id_salt("episode-profile-picker")
                .selected_text(profile_label)
                .show_ui(ui, |ui| {
                    for profile in &profiles {
                        if ui
                            .selectable_label(
                                self.selected_episode_profile.as_ref() == Some(&profile.id),
                                &profile.name,
                            )
                            .clicked()
                        {
                            self.selected_episode_profile = Some(profile.id.clone());
                        }
                    }
                });
            if ui.button(tr(self.lang(), "Generate")).clicked() {
                if let Some(notebook_id) = self.selected_notebook.clone() {
                    self.start_podcast_script(ui.ctx(), notebook_id);
                } else {
                    self.status = "Select a notebook first".to_string();
                }
            }
        });
        ui.separator();
        ui.heading(tr(self.lang(), "Episodes"));
        let episodes = self
            .store
            .data
            .podcast_episodes
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for episode in episodes {
            egui::CollapsingHeader::new(format!("{} · {:?}", episode.title, episode.status))
                .id_salt(format!("episode-{}", episode.id))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button(tr(self.lang(), "Generate audio")).clicked() {
                            self.start_podcast_audio(ui.ctx(), episode.id.clone());
                        }
                        if matches!(episode.status, EpisodeStatus::Failed(_))
                            && ui.button(tr(self.lang(), "Retry generation")).clicked()
                        {
                            self.retry_episode(ui.ctx(), episode.id.clone());
                        }
                        if ui.button(tr(self.lang(), "Delete episode")).clicked() {
                            self.store.data.podcast_episodes.remove(&episode.id);
                            self.save("Episode deleted");
                        }
                        if let Some(path) = &episode.audio_path {
                            ui.weak(format!("audio: {path}"));
                        }
                    });
                    egui::ScrollArea::vertical()
                        .id_salt(format!("episode-script-{}", episode.id))
                        .max_height(260.0)
                        .show(ui, |ui| {
                            ui.label(&episode.script);
                        });
                });
        }
    }

    fn render_settings_tab(&mut self, ui: &mut egui::Ui) {
        ui.heading(tr(self.lang(), "Settings"));
        ui.label(format!("Workspace file: {}", self.store.path().display()));
        ui.label(tr(self.lang(), "Credentials are stored in the operating-system keyring and therefore do not travel with the workspace file."));
        ui.separator();
        let mut chunk_size = self.store.data.settings.chunk_size as u32;
        let mut chunk_overlap = self.store.data.settings.chunk_overlap as u32;
        let mut context_budget = self.store.data.settings.context_token_budget as u32;
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Chunk size (characters)"));
            ui.add(egui::DragValue::new(&mut chunk_size).range(200..=20_000));
            ui.label(tr(self.lang(), "Overlap"));
            ui.add(egui::DragValue::new(&mut chunk_overlap).range(0..=5_000));
            ui.label(tr(self.lang(), "Context budget"));
            ui.add(egui::DragValue::new(&mut context_budget).range(2_000..=500_000));
        });
        if chunk_size as usize != self.store.data.settings.chunk_size
            || chunk_overlap as usize != self.store.data.settings.chunk_overlap
            || context_budget as usize != self.store.data.settings.context_token_budget
        {
            self.store.data.settings.chunk_size = chunk_size as usize;
            self.store.data.settings.chunk_overlap = chunk_overlap as usize;
            self.store.data.settings.context_token_budget = context_budget as usize;
            self.save("Settings updated");
        }
        let mut auto_embed = self.store.data.settings.auto_embed;
        if ui
            .checkbox(
                &mut auto_embed,
                tr(
                    self.lang(),
                    "Automatically embed new sources, notes, and insights in the background",
                ),
            )
            .changed()
        {
            self.store.data.settings.auto_embed = auto_embed;
            self.save("Settings updated");
        }
        let current_language = self.lang();
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Language"));
            egui::ComboBox::from_id_salt("interface-language")
                .selected_text(current_language.label())
                .show_ui(ui, |ui| {
                    for language in crate::i18n::Language::all() {
                        if ui
                            .selectable_label(language == current_language, language.label())
                            .clicked()
                        {
                            self.store.data.settings.language = language.code().to_string();
                            self.save("Settings updated");
                        }
                    }
                });
        });
        ui.separator();
        ui.heading(tr(self.lang(), "Default models"));
        self.model_default_picker(ui, "Chat", ModelType::Chat);
        self.model_default_picker(ui, "Transformation", ModelType::Transformation);
        self.model_default_picker(ui, "Embedding", ModelType::Embedding);
        self.model_default_picker(ui, "Text to speech", ModelType::TextToSpeech);
        self.model_default_picker(ui, "Speech to text", ModelType::SpeechToText);
        // Large-context upgrades apply to content over 105,000 tokens,
        // mirroring upstream's provision_langchain_model precedence.
        let large_current = self.store.data.settings.large_context_model.clone();
        let large_label = large_current
            .as_ref()
            .and_then(|id| self.store.data.models.get(id))
            .map(|model| model.name.clone())
            .unwrap_or_else(|| tr(self.lang(), "None").to_string());
        ui.horizontal(|ui| {
            ui.label(tr(self.lang(), "Large context model"));
            egui::ComboBox::from_id_salt("default-large-context")
                .selected_text(large_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(large_current.is_none(), tr(self.lang(), "None"))
                        .clicked()
                    {
                        self.store.data.settings.large_context_model = None;
                        self.save("Large context model cleared");
                    }
                    let models = self
                        .store
                        .data
                        .models
                        .values()
                        .filter(|model| {
                            matches!(
                                model.model_type,
                                ModelType::Chat | ModelType::Transformation
                            )
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    for model in models {
                        if ui
                            .selectable_label(
                                large_current.as_ref() == Some(&model.id),
                                &model.name,
                            )
                            .clicked()
                        {
                            self.store.data.settings.large_context_model = Some(model.id.clone());
                            self.save("Large context model updated");
                        }
                    }
                });
        });
        ui.separator();
        ui.heading(tr(self.lang(), "Workspace transfer"));
        ui.horizontal(|ui| {
            if ui
                .button(tr(self.lang(), "Export workspace JSON"))
                .clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .set_file_name("open-notebook-workspace.json")
                    .save_file()
            {
                match std::fs::copy(self.store.path(), &path) {
                    Ok(_) => self.status = format!("Workspace exported to {}", path.display()),
                    Err(error) => self.status = format!("Workspace export failed: {error}"),
                }
            }
            if ui
                .button(tr(self.lang(), "Import workspace JSON"))
                .clicked()
            {
                if self.confirm_workspace_import {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Workspace JSON", &["json"])
                        .pick_file()
                    {
                        let imported =
                            std::fs::read(&path)
                                .map_err(anyhow::Error::from)
                                .and_then(|bytes| {
                                    serde_json::from_slice::<crate::model::Workspace>(&bytes)
                                        .map_err(anyhow::Error::from)
                                });
                        match imported {
                            Ok(mut workspace) => {
                                workspace.seed_defaults();
                                self.store.data = workspace;
                                self.selected_notebook =
                                    self.store.data.notebooks.keys().next().cloned();
                                self.selected_source = None;
                                self.selected_note = None;
                                self.selected_chat = None;
                                self.confirm_workspace_import = false;
                                self.save(format!("Workspace imported from {}", path.display()));
                            }
                            Err(error) => {
                                self.status = format!("Workspace import failed: {error:#}")
                            }
                        }
                    }
                } else {
                    self.status = "Confirm replacement before importing a workspace".to_string();
                }
            }
            ui.checkbox(
                &mut self.confirm_workspace_import,
                "replace current workspace",
            );
        });
        ui.horizontal(|ui| {
            if ui.button(tr(self.lang(), "Import legacy SurrealDB dump")).clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("SurrealDB dump", &["surql", "sql", "txt"])
                    .pick_file()
            {
                match std::fs::read_to_string(&path) {
                    Ok(dump) => match crate::legacy::import_surreal_dump(&mut self.store.data, &dump) {
                        Ok(summary) => {
                            let mut message = summary.message();
                            if !summary.warnings.is_empty() {
                                message.push_str(&format!(
                                    " — {} warning(s), including: {}",
                                    summary.warnings.len(),
                                    summary.warnings[0]
                                ));
                            }
                            self.save(message);
                        }
                        Err(error) => {
                            self.status = format!("Legacy import failed: {error:#}");
                        }
                    },
                    Err(error) => {
                        self.status = format!("Could not read legacy dump: {error}");
                    }
                }
            }
            ui.weak(tr(self.lang(), "Merges notebooks, sources, notes, embeddings, models, profiles, and episodes from a .surql export."));
        });
        ui.horizontal(|ui| {
            if ui.button(tr(self.lang(), "Import legacy chat checkpoints")).clicked()
                && let Some(path) = rfd::FileDialog::new()
                    .add_filter("LangGraph checkpoints", &["sqlite", "sqlite3", "db"])
                    .pick_file()
            {
                match crate::legacy_chat::import_checkpoint_db(&mut self.store.data, &path) {
                    Ok(summary) => {
                        let mut message = summary.message();
                        if !summary.warnings.is_empty() {
                            message.push_str(&format!(
                                " — {} warning(s), including: {}",
                                summary.warnings.len(),
                                summary.warnings[0]
                            ));
                        }
                        self.save(message);
                    }
                    Err(error) => {
                        self.status = format!("Checkpoint import failed: {error:#}");
                    }
                }
            }
            ui.weak(tr(self.lang(), "Imports messages from the upstream data/sqlite-db/checkpoints.sqlite file. Import the .surql dump first to preserve titles and notebook/source links."));
        });
        ui.label(tr(self.lang(), "Export/import copies content and settings, but not API keys: those remain in each machine's operating-system keyring."));
        ui.separator();
        ui.heading(tr(self.lang(), "Migration status"));
        ui.label(tr(self.lang(), "Implemented now: notebooks, sources, notes, insights, transformations, streaming chat with citations, model/credential configuration, notebook-scoped lexical and vector search, PDF/DOCX/EPUB/text/URL/YouTube/audio ingestion, Azure OpenAI deployments, Vertex AI service-account OAuth, speaker/episode profiles, two-stage podcast generation with multi-speaker audio, per-chat model overrides, insight-to-note actions, automatic background embedding with rebuild modes, retry classification for provider errors, cascading delete/rename operations, automatic transformations on ingestion, per-speaker voice models, failed-episode retry, provider model discovery with automatic registration, MiniMax native speech synthesis, interface internationalization in the upstream locale set, automatic large-context model upgrades for long content, podcast output-language directives, duplicate-source warnings with confirm-or-cancel choice, streaming chat stop that keeps partial answers, legacy SurrealDB dump import, and SQLite chat checkpoint import."));
        ui.label(tr(self.lang(), "Not yet implemented: exact upstream background job queue semantics, content extraction engines (Docling), and the original Next.js UI information architecture. CJK interface translations cover shared vocabulary, with English fallback elsewhere."));
    }

    fn model_default_picker(&mut self, ui: &mut egui::Ui, label: &str, model_type: ModelType) {
        let current = match model_type {
            ModelType::Chat => self.store.data.settings.default_chat_model.clone(),
            ModelType::Transformation => self
                .store
                .data
                .settings
                .default_transformation_model
                .clone(),
            ModelType::Embedding => self.store.data.settings.default_embedding_model.clone(),
            ModelType::TextToSpeech => self
                .store
                .data
                .settings
                .default_text_to_speech_model
                .clone(),
            ModelType::SpeechToText => self
                .store
                .data
                .settings
                .default_speech_to_text_model
                .clone(),
        };
        let current_label = current
            .as_ref()
            .and_then(|id| self.store.data.models.get(id))
            .map(|model| model.name.clone())
            .unwrap_or_else(|| "None".to_string());
        ui.horizontal(|ui| {
            ui.label(format!("{label} model"));
            egui::ComboBox::from_id_salt(format!("default-{label}"))
                .selected_text(current_label)
                .show_ui(ui, |ui| {
                    let models = self
                        .store
                        .data
                        .models
                        .values()
                        .filter(|model| model.model_type == model_type)
                        .cloned()
                        .collect::<Vec<_>>();
                    for model in models {
                        if ui
                            .selectable_label(current.as_ref() == Some(&model.id), &model.name)
                            .clicked()
                        {
                            match model_type {
                                ModelType::Chat => {
                                    self.store.data.settings.default_chat_model =
                                        Some(model.id.clone())
                                }
                                ModelType::Transformation => {
                                    self.store.data.settings.default_transformation_model =
                                        Some(model.id.clone())
                                }
                                ModelType::Embedding => {
                                    self.store.data.settings.default_embedding_model =
                                        Some(model.id.clone())
                                }
                                ModelType::TextToSpeech => {
                                    self.store.data.settings.default_text_to_speech_model =
                                        Some(model.id.clone())
                                }
                                ModelType::SpeechToText => {
                                    self.store.data.settings.default_speech_to_text_model =
                                        Some(model.id.clone())
                                }
                            }
                            self.save(format!("Default {label} model updated"));
                        }
                    }
                });
        });
    }

    fn start_url_import(&mut self, ctx: &Context, notebook_id: Option<Id>, url: String) {
        let thread_url = url.clone();
        self.spawn_with_context(ctx, format!("fetching {url}"), move |tx| {
            let result = fetch_url(&thread_url).map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::UrlImport {
                notebook_id,
                url,
                result,
            });
        });
    }

    fn start_audio_transcription(&mut self, ctx: &Context, notebook_id: Option<Id>, path: PathBuf) {
        let Some((model, credential)) = self.selected_model(ModelType::SpeechToText) else {
            self.status = "Configure a default speech-to-text model first".to_string();
            return;
        };
        let path_string = path.display().to_string();
        let label = format!("transcribing {path_string}");
        self.spawn_with_context(ctx, label, move |tx| {
            let result = ai::speech_to_text(&model, credential.as_ref(), &path)
                .map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::AudioTranscription {
                notebook_id,
                path: path_string,
                result,
            });
        });
    }

    fn start_chat_completion(&mut self, ctx: &Context, session_id: Id) {
        let Some(session) = self.store.data.chat_sessions.get(&session_id).cloned() else {
            return;
        };
        let context = if let Some(source_id) = session.source_id.as_ref() {
            self.store
                .data
                .sources
                .get(source_id)
                .map(|source| {
                    format!(
                        "# Source: {}\nCitation: [source:{}]\n\n{}",
                        source.title,
                        citation_key(&source.id),
                        source.full_text
                    )
                })
                .unwrap_or_default()
        } else if let Some(notebook_id) = session.notebook_id.as_ref() {
            build_notebook_context(
                &self.store.data,
                notebook_id,
                self.store.data.settings.context_token_budget,
            )
        } else {
            String::new()
        };
        let mut messages = vec![(
            "system".to_string(),
            format!(
                "You are Open Notebook, a precise research assistant. Answer using the supplied context when relevant. Cite important claims with the exact citation markers supplied in the context, such as [source:abc], [note:abc], or [insight:abc]. If the context is insufficient, say what is missing.\n\nContext:\n{}",
                truncate_chars(&context, self.store.data.settings.context_token_budget)
            ),
        )];
        messages.extend(
            session
                .messages
                .iter()
                .map(|message| (message.role.clone(), message.content.clone())),
        );
        let total_content: String = messages
            .iter()
            .map(|(_, content)| content.as_str())
            .collect();
        let Some((model, credential)) = self.provisioned_model(
            &total_content,
            self.model_override_pair(session.model_id.as_ref(), ModelType::Chat),
            ModelType::Chat,
        ) else {
            self.status = "Configure a default chat model first".to_string();
            return;
        };
        let repaint = ctx.clone();
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.chat_cancel.insert(session_id.clone(), cancel.clone());
        self.spawn_with_context(ctx, "streaming chat completion", move |tx| {
            let delta_tx = tx.clone();
            let delta_session_id = session_id.clone();
            let mut forward_delta = move |delta: &str| {
                let _ = delta_tx.send(BackgroundEvent::ChatDelta {
                    session_id: delta_session_id.clone(),
                    delta: delta.to_string(),
                });
                repaint.request_repaint();
                !cancel.load(std::sync::atomic::Ordering::Relaxed)
            };
            let result = ai::chat_completion_stream(
                &model,
                credential.as_ref(),
                &messages,
                &mut forward_delta,
            )
            .map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::Chat { session_id, result });
        });
    }

    fn start_transformation(&mut self, ctx: &Context, transformation_id: Id, source_id: Id) {
        let Some(transformation) = self
            .store
            .data
            .transformations
            .get(&transformation_id)
            .cloned()
        else {
            return;
        };
        let Some(source) = self.store.data.sources.get(&source_id).cloned() else {
            return;
        };
        let messages = vec![
            ("system".to_string(), "You are a careful research transformation engine. Follow the user's transformation instructions exactly.".to_string()),
            (
                "user".to_string(),
                format!(
                    "Transformation: {}\n\nInstructions:\n{}\n\nSource title: {}\n\nSource content:\n{}",
                    transformation.title,
                    transformation.prompt,
                    source.title,
                    truncate_chars(&source.full_text, self.store.data.settings.context_token_budget)
                ),
            ),
        ];
        let explicit = transformation.model_id.as_ref().and_then(|model_id| {
            let override_model = self.store.data.models.get(model_id)?.clone();
            let override_credential = override_model
                .credential_id
                .as_ref()
                .and_then(|id| self.store.data.credentials.get(id))
                .cloned();
            Some((override_model, override_credential))
        });
        let total_content: String = messages
            .iter()
            .map(|(_, content)| content.as_str())
            .collect();
        let Some((model, credential)) =
            self.provisioned_model(&total_content, explicit, ModelType::Transformation)
        else {
            self.status = "Configure a transformation or chat model first".to_string();
            return;
        };
        self.spawn_with_context(
            ctx,
            format!("running {}", transformation.title),
            move |tx| {
                let result = ai::chat_completion(&model, credential.as_ref(), &messages)
                    .map_err(|error| format!("{error:#}"));
                let _ = tx.send(BackgroundEvent::Transformation {
                    source_id,
                    transformation_id,
                    result,
                });
            },
        );
    }

    /// Set a freshly registered model as the workspace default for its type
    /// when no default is configured yet, mirroring upstream's discovery
    /// auto-registration behavior.
    fn set_default_model_if_missing(&mut self, model: &ModelConfig) {
        let settings = &mut self.store.data.settings;
        match model.model_type {
            ModelType::Chat if settings.default_chat_model.is_none() => {
                settings.default_chat_model = Some(model.id.clone());
            }
            ModelType::Transformation if settings.default_transformation_model.is_none() => {
                settings.default_transformation_model = Some(model.id.clone());
            }
            ModelType::Embedding if settings.default_embedding_model.is_none() => {
                settings.default_embedding_model = Some(model.id.clone());
            }
            ModelType::TextToSpeech if settings.default_text_to_speech_model.is_none() => {
                settings.default_text_to_speech_model = Some(model.id.clone());
            }
            ModelType::SpeechToText if settings.default_speech_to_text_model.is_none() => {
                settings.default_speech_to_text_model = Some(model.id.clone());
            }
            _ => {}
        }
    }

    /// Fetch the provider's model catalog in the background and register any
    /// models that are not already configured, mirroring upstream's model
    /// discovery endpoint.
    fn start_model_discovery(&mut self, ctx: &Context, credential: Credential) {
        let credential_name = credential.name.clone();
        let provider = credential.provider;
        let base_url = if credential.base_url.trim().is_empty() {
            provider.default_base_url().to_string()
        } else {
            credential.base_url.clone()
        };
        let api_key = match ai::get_api_key(&credential.id) {
            Ok(Some(key)) => key,
            _ if matches!(
                provider,
                crate::model::ProviderKind::Ollama | crate::model::ProviderKind::Omlx
            ) =>
            {
                String::new()
            }
            _ => {
                self.status = format!("No API key stored for {credential_name}");
                return;
            }
        };
        let existing: std::collections::HashSet<(String, String)> = self
            .store
            .data
            .models
            .values()
            .filter(|model| model.provider == provider)
            .map(|model| (model.model.clone(), model.model_type.label().to_string()))
            .collect();
        self.spawn_with_context(
            ctx,
            format!("discovering {credential_name} models"),
            move |tx| {
                let result = discovery::discover_models(provider, &base_url, &api_key)
                    .map_err(|error| format!("{error:#}"))
                    .map(|discovered| {
                        discovered
                            .into_iter()
                            .map(|model| {
                                (model.name, provider.label().to_string(), model.model_type)
                            })
                            .collect()
                    });
                let _ = tx.send(BackgroundEvent::ModelDiscovery {
                    credential_name,
                    result,
                });
            },
        );
        let _ = existing; // filtering happens in the event handler, which owns the store
    }

    fn start_model_test(&mut self, ctx: &Context, model_id: Id) {
        let Some(model) = self.store.data.models.get(&model_id).cloned() else {
            return;
        };
        let credential = model
            .credential_id
            .as_ref()
            .and_then(|id| self.store.data.credentials.get(id))
            .cloned();
        let model_name = model.name.clone();
        self.spawn_with_context(ctx, format!("testing {model_name}"), move |tx| {
            let result = ai::test_model_connection(&model, credential.as_ref())
                .map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::TestModel { model_name, result });
        });
    }

    /// Normalize a link for duplicate comparison the way upstream's
    /// duplicate-warning does: case-insensitive, ignoring the scheme, a
    /// leading `www.`, trailing slashes, fragments, and tracking parameters.
    fn normalize_link_for_duplicates(link: &str) -> String {
        let mut trimmed = link.trim().to_lowercase();
        for prefix in ["https://", "http://"] {
            if let Some(rest) = trimmed.strip_prefix(prefix) {
                trimmed = rest.to_string();
                break;
            }
        }
        if let Some(rest) = trimmed.strip_prefix("www.") {
            trimmed = rest.to_string();
        }
        if let Some(index) = trimmed.find('#') {
            trimmed.truncate(index);
        }
        const TRACKING_PARAMS: &[&str] = &[
            "ref", "ref_src", "fbclid", "gclid", "dclid", "si", "feature", "igshid", "mc_cid",
            "mc_eid",
        ];
        if let Some(query_start) = trimmed.find('?') {
            let (base, query) = trimmed.split_at(query_start);
            let filtered: Vec<&str> = query[1..]
                .split('&')
                .filter(|pair| {
                    let key = pair.split('=').next().unwrap_or("");
                    !key.starts_with("utm_") && !TRACKING_PARAMS.contains(&key)
                })
                .collect();
            trimmed = if filtered.is_empty() {
                base.to_string()
            } else {
                format!("{base}?{}", filtered.join("&"))
            };
        }
        trimmed.trim_end_matches('/').to_string()
    }

    /// Find existing sources that look like the candidate, mirroring
    /// upstream's duplicate-source warning: the same normalized link, the
    /// same pasted text, or the same file name or title.
    fn find_duplicate_sources(&self, candidate: &Source) -> Vec<String> {
        let mut matches = Vec::new();
        let candidate_link = candidate.asset.as_ref().and_then(|asset| {
            (asset.kind != crate::model::AssetKind::Text)
                .then(|| Self::normalize_link_for_duplicates(&asset.uri))
        });
        let candidate_text = candidate.full_text.trim();
        let candidate_title = candidate.title.trim().to_lowercase();
        for existing in self.store.data.sources.values() {
            let same_link = candidate_link.as_ref().is_some_and(|link| {
                !link.is_empty()
                    && existing.asset.as_ref().is_some_and(|asset| {
                        Self::normalize_link_for_duplicates(&asset.uri) == *link
                    })
            });
            let same_text = !candidate_text.is_empty()
                && candidate_text.len() > 40
                && existing.full_text.trim() == candidate_text;
            let same_title = !candidate_title.is_empty()
                && existing.title.trim().to_lowercase() == candidate_title;
            if same_link || same_text || same_title {
                let reason = if same_link {
                    "same link"
                } else if same_text {
                    "same text"
                } else {
                    "same name"
                };
                matches.push(format!("{} ({reason})", existing.title));
            }
        }
        matches
    }

    /// Insert a freshly created source, or hold it for confirmation when it
    /// duplicates an existing one — upstream never blocks the add silently.
    fn insert_source_or_flag_duplicate(&mut self, ctx: &Context, source: Source) {
        self.insert_source_or_flag_duplicate_with(ctx, source, "Source added");
    }

    fn insert_source_or_flag_duplicate_with(
        &mut self,
        ctx: &Context,
        source: Source,
        success_message: &str,
    ) {
        let duplicates = self.find_duplicate_sources(&source);
        if duplicates.is_empty() {
            self.insert_source(ctx, source, success_message);
        } else {
            self.status = format!(
                "Possible duplicate of {} — confirm below",
                duplicates.join(", ")
            );
            self.pending_duplicates.push((source, duplicates));
        }
    }

    /// Insert a source and run the post-ingestion pipeline (selection,
    /// auto-embedding, automatic transformations).
    fn insert_source(&mut self, ctx: &Context, source: Source, success_message: &str) {
        self.selected_source = Some(source.id.clone());
        let source_id = source.id.clone();
        self.store.data.sources.insert(source.id.clone(), source);
        self.save(success_message);
        self.auto_embed_item(ctx, AutoEmbedItem::Source(source_id.clone()));
        self.auto_transform_source(ctx, source_id);
    }

    /// Embed a single source, note, or insight in the background when
    /// auto-embed is enabled and a default embedding model is configured.
    /// Silently does nothing otherwise, mirroring upstream's fire-and-forget
    /// vectorization.
    fn auto_embed_item(&mut self, ctx: &Context, item: AutoEmbedItem) {
        if !self.store.data.settings.auto_embed {
            return;
        }
        let Some((model, credential)) = self.selected_model(ModelType::Embedding) else {
            return;
        };
        let chunk_size = self.store.data.settings.chunk_size;
        let overlap = self.store.data.settings.chunk_overlap;
        let prepared = match &item {
            AutoEmbedItem::Source(id) => self.store.data.sources.get(id).map(|source| {
                (
                    source.id.clone(),
                    chunk_text(&source.full_text, chunk_size, overlap),
                )
            }),
            AutoEmbedItem::Note(id) => self
                .store
                .data
                .notes
                .get(id)
                .map(|note| (note.id.clone(), vec![note.content.clone()])),
            AutoEmbedItem::Insight(id) => self
                .store
                .data
                .source_insights
                .get(id)
                .map(|insight| (insight.id.clone(), vec![insight.content.clone()])),
        };
        let Some((item_id, texts)) = prepared else {
            return;
        };
        if texts.iter().all(|text| text.trim().is_empty()) {
            return;
        }
        self.spawn_with_context(ctx, "embedding new item", move |tx| {
            let result = (|| {
                let mut embeddings = Vec::new();
                for text in &texts {
                    embeddings.push(
                        ai::embedding(&model, credential.as_ref(), text)
                            .map_err(|error| format!("{error:#}"))?,
                    );
                }
                Ok(match item {
                    AutoEmbedItem::Source(_) => vec![EmbeddingUpdate::Source {
                        id: item_id,
                        chunks: texts
                            .into_iter()
                            .zip(embeddings)
                            .enumerate()
                            .map(|(order, (content, embedding))| (order, content, embedding))
                            .collect(),
                    }],
                    AutoEmbedItem::Note(_) => vec![EmbeddingUpdate::Note {
                        id: item_id,
                        embedding: embeddings.into_iter().next().unwrap_or_default(),
                    }],
                    AutoEmbedItem::Insight(_) => vec![EmbeddingUpdate::Insight {
                        id: item_id,
                        embedding: embeddings.into_iter().next().unwrap_or_default(),
                    }],
                })
            })();
            let _ = tx.send(BackgroundEvent::VectorIndex { result });
        });
    }

    fn start_vector_index(&mut self, ctx: &Context) {
        let Some(notebook_id) = self.selected_notebook.clone() else {
            return;
        };
        let Some((model, credential)) = self.selected_model(ModelType::Embedding) else {
            self.status = "Configure a default embedding model first".to_string();
            return;
        };
        let mode = self.rebuild_mode;
        let chunk_size = self.store.data.settings.chunk_size;
        let overlap = self.store.data.settings.chunk_overlap;
        let source_keep = |source: &Source| match mode {
            RebuildMode::All => true,
            RebuildMode::Missing => source.chunks.is_empty(),
            RebuildMode::Existing => !source.chunks.is_empty(),
        };
        let note_keep = |note: &Note| match mode {
            RebuildMode::All => true,
            RebuildMode::Missing => note.embedding.is_empty(),
            RebuildMode::Existing => !note.embedding.is_empty(),
        };
        let insight_keep = |insight: &SourceInsight| match mode {
            RebuildMode::All => true,
            RebuildMode::Missing => insight.embedding.is_empty(),
            RebuildMode::Existing => !insight.embedding.is_empty(),
        };
        let notebook_source_ids = self
            .store
            .data
            .sources
            .values()
            .filter(|source| source.notebook_ids.iter().any(|id| id == &notebook_id))
            .map(|source| source.id.clone())
            .collect::<Vec<_>>();
        let sources = self
            .store
            .data
            .sources
            .values()
            .filter(|source| source.notebook_ids.iter().any(|id| id == &notebook_id))
            .filter(|source| source_keep(source))
            .cloned()
            .collect::<Vec<_>>();
        let source_ids = notebook_source_ids;
        let notes = self
            .store
            .data
            .notes
            .values()
            .filter(|note| note.notebook_id.as_ref() == Some(&notebook_id))
            .filter(|note| note_keep(note))
            .cloned()
            .collect::<Vec<_>>();
        let insights = self
            .store
            .data
            .source_insights
            .values()
            .filter(|insight| {
                source_ids
                    .iter()
                    .any(|source_id| source_id == &insight.source_id)
            })
            .filter(|insight| insight_keep(insight))
            .cloned()
            .collect::<Vec<_>>();
        let label = format!("embedding notebook ({})", mode.label());
        self.spawn_with_context(ctx, label, move |tx| {
            let result = (|| {
                let mut updates = Vec::new();
                for source in sources {
                    let chunks = chunk_text(&source.full_text, chunk_size, overlap);
                    let mut embedded = Vec::new();
                    for (order, chunk) in chunks.into_iter().enumerate() {
                        let embedding = ai::embedding(&model, credential.as_ref(), &chunk)
                            .map_err(|error| format!("{error:#}"))?;
                        embedded.push((order, chunk, embedding));
                    }
                    updates.push(EmbeddingUpdate::Source {
                        id: source.id,
                        chunks: embedded,
                    });
                }
                for note in notes {
                    let embedding = ai::embedding(&model, credential.as_ref(), &note.content)
                        .map_err(|error| format!("{error:#}"))?;
                    updates.push(EmbeddingUpdate::Note {
                        id: note.id,
                        embedding,
                    });
                }
                for insight in insights {
                    let embedding = ai::embedding(&model, credential.as_ref(), &insight.content)
                        .map_err(|error| format!("{error:#}"))?;
                    updates.push(EmbeddingUpdate::Insight {
                        id: insight.id,
                        embedding,
                    });
                }
                Ok(updates)
            })();
            let _ = tx.send(BackgroundEvent::VectorIndex { result });
        });
    }

    fn start_ask(&mut self, ctx: &Context) {
        if self.search_results.is_empty() {
            self.search_results = lexical_search(&self.store.data, &self.search_query, 30);
        }
        if self.search_results.is_empty() {
            self.status = "No search results are available to answer from".to_string();
            return;
        }
        let query = self.search_query.clone();
        let context = build_search_context(
            &self.store.data,
            &self.search_results,
            self.store.data.settings.context_token_budget,
        );
        let messages = vec![
            (
                "system".to_string(),
                "You are Open Notebook's research answer engine. Answer only from the supplied search context when possible. Cite important claims with the exact citation markers supplied in the context. Distinguish evidence from inference and state when the context is insufficient.".to_string(),
            ),
            (
                "user".to_string(),
                format!("Question: {query}\n\nSearch context:\n{context}"),
            ),
        ];
        let total_content: String = messages
            .iter()
            .map(|(_, content)| content.as_str())
            .collect();
        let Some((model, credential)) =
            self.provisioned_model(&total_content, None, ModelType::Chat)
        else {
            self.status = "Configure a default chat model first".to_string();
            return;
        };
        self.spawn_with_context(ctx, "answering search query", move |tx| {
            let result = ai::chat_completion(&model, credential.as_ref(), &messages)
                .map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::Ask { result });
        });
    }

    fn start_vector_search(&mut self, ctx: &Context) {
        let Some((model, credential)) = self.selected_model(ModelType::Embedding) else {
            self.status = "Configure a default embedding model first".to_string();
            return;
        };
        let query = self.search_query.clone();
        if query.trim().is_empty() {
            self.status = "Enter a search query first".to_string();
            return;
        }
        self.spawn_with_context(ctx, "embedding query", move |tx| {
            let result = ai::embedding(&model, credential.as_ref(), &query)
                .map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::VectorSearch { result });
        });
    }

    fn start_podcast_script(&mut self, ctx: &Context, notebook_id: Id) {
        if self.selected_model(ModelType::Chat).is_none() {
            self.status = "Configure a default chat model first".to_string();
            return;
        }
        let title = if self.episode_title.trim().is_empty() {
            format!("Episode {}", self.store.data.podcast_episodes.len() + 1)
        } else {
            self.episode_title.trim().to_string()
        };
        let profile_id = self
            .selected_episode_profile
            .clone()
            .or_else(|| self.store.data.episode_profiles.keys().next().cloned());
        let mut episode = PodcastEpisode::new(notebook_id.clone(), profile_id.clone(), title);
        episode.status = EpisodeStatus::Draft;
        let episode_id = episode.id.clone();
        self.store
            .data
            .podcast_episodes
            .insert(episode_id.clone(), episode);
        self.episode_title.clear();
        self.save("Podcast episode queued");
        self.spawn_script_job(ctx, episode_id, notebook_id, profile_id);
    }

    /// Spawn the two-stage generation pipeline for an existing episode,
    /// resolving speakers, briefing, and segment count from its profile.
    fn spawn_script_job(
        &mut self,
        ctx: &Context,
        episode_id: Id,
        notebook_id: Id,
        profile_id: Option<Id>,
    ) {
        let profile = profile_id
            .as_ref()
            .and_then(|id| self.store.data.episode_profiles.get(id));
        let language = profile.and_then(|profile| profile.language.clone());
        let briefing = profile
            .map(|profile| profile.prompt.clone())
            .unwrap_or_else(|| "Create a concise two-speaker podcast script.".to_string());
        let speakers: Vec<SpeakerProfile> = profile
            .map(|profile| {
                profile
                    .speaker_profile_ids
                    .iter()
                    .filter_map(|id| self.store.data.speaker_profiles.get(id).cloned())
                    .collect()
            })
            .unwrap_or_default();
        let speakers = if speakers.is_empty() {
            self.store.data.speaker_profiles.values().cloned().collect()
        } else {
            speakers
        };
        let speakers = if speakers.is_empty() {
            vec![
                SpeakerProfile::new(
                    "Host".to_string(),
                    "default".to_string(),
                    "Curious, concise, and good at synthesizing research.".to_string(),
                ),
                SpeakerProfile::new(
                    "Expert".to_string(),
                    "default".to_string(),
                    "Precise, evidence-oriented, and careful about uncertainty.".to_string(),
                ),
            ]
        } else {
            speakers
        };
        let num_segments = profile.map(|profile| profile.num_segments).unwrap_or(5);
        let context = build_notebook_context(
            &self.store.data,
            &notebook_id,
            self.store.data.settings.context_token_budget,
        );
        let context = truncate_chars(&context, self.store.data.settings.context_token_budget);
        let Some((model, credential)) = self.provisioned_model(&context, None, ModelType::Chat)
        else {
            self.status = "Configure a default chat model first".to_string();
            return;
        };
        self.spawn_with_context(ctx, "generating podcast script", move |tx| {
            let result = crate::podcast::generate_episode_script(
                &model,
                credential.as_ref(),
                &briefing,
                &context,
                &speakers,
                num_segments,
                language.as_deref(),
            )
            .map_err(|error| format!("{error:#}"));
            let _ = tx.send(BackgroundEvent::PodcastScript { episode_id, result });
        });
    }

    /// Regenerate the script of a failed episode in place, mirroring
    /// upstream's explicit retry endpoint (rather than silent job retries,
    /// which upstream disables for podcasts to avoid duplicate episodes).
    fn retry_episode(&mut self, ctx: &Context, episode_id: Id) {
        let Some(episode) = self.store.data.podcast_episodes.get(&episode_id).cloned() else {
            return;
        };
        if let Some(stored) = self.store.data.podcast_episodes.get_mut(&episode_id) {
            stored.status = EpisodeStatus::Draft;
            stored.updated_at = now();
        }
        let _ = self.store.save();
        self.spawn_script_job(
            ctx,
            episode_id,
            episode.notebook_id,
            episode.episode_profile_id,
        );
    }

    fn start_podcast_audio(&mut self, ctx: &Context, episode_id: Id) {
        let Some(episode) = self.store.data.podcast_episodes.get(&episode_id).cloned() else {
            return;
        };
        if episode.script.trim().is_empty() {
            self.status = "Generate a podcast script before synthesizing audio".to_string();
            return;
        }
        let Some((model, credential)) = self.selected_model(ModelType::TextToSpeech) else {
            self.status = "Configure a default text-to-speech model first".to_string();
            return;
        };
        let profile = episode
            .episode_profile_id
            .as_ref()
            .and_then(|profile_id| self.store.data.episode_profiles.get(profile_id));
        let speakers: Vec<crate::model::SpeakerProfile> = profile
            .map(|profile| {
                profile
                    .speaker_profile_ids
                    .iter()
                    .filter_map(|id| self.store.data.speaker_profiles.get(id).cloned())
                    .collect()
            })
            .unwrap_or_default();
        let speakers = if speakers.is_empty() {
            self.store.data.speaker_profiles.values().cloned().collect()
        } else {
            speakers
        };
        let speaker_names: Vec<String> = speakers
            .iter()
            .map(|speaker| speaker.name.clone())
            .collect();
        // Resolve each speaker's voice model: the speaker profile override
        // wins, then the workspace default text-to-speech model, matching
        // upstream's pick_voice_model.
        let mut configs = Vec::new();
        for speaker in &speakers {
            let resolved = speaker
                .voice_model_id
                .as_ref()
                .and_then(|model_id| {
                    let voice_model = self.store.data.models.get(model_id)?.clone();
                    let voice_credential = voice_model
                        .credential_id
                        .as_ref()
                        .and_then(|id| self.store.data.credentials.get(id))
                        .cloned();
                    Some((voice_model, voice_credential))
                })
                .unwrap_or_else(|| (model.clone(), credential.clone()));
            configs.push(crate::podcast::SpeakerVoiceConfig {
                name: speaker.name.clone(),
                voice: if speaker.voice.trim().is_empty() {
                    "alloy".to_string()
                } else {
                    speaker.voice.clone()
                },
                model: resolved.0,
                credential: resolved.1,
            });
        }
        if configs.is_empty() {
            configs.push(crate::podcast::SpeakerVoiceConfig {
                name: "Host".to_string(),
                voice: "alloy".to_string(),
                model: model.clone(),
                credential: credential.clone(),
            });
        }
        let turns = crate::podcast::merge_consecutive_turns(crate::podcast::parse_speaker_turns(
            &episode.script,
            &speaker_names,
        ));
        let filename = format!("{}.mp3", sanitize_file_stem(&episode.title));
        let Some(output_path) = rfd::FileDialog::new()
            .set_file_name(filename)
            .add_filter("MP3 audio", &["mp3"])
            .save_file()
        else {
            return;
        };
        let output_string = output_path.display().to_string();
        self.spawn_with_context(ctx, "synthesizing podcast audio", move |tx| {
            let result = crate::podcast::synthesize_multi_speaker(&turns, &configs)
                .map_err(|error| format!("{error:#}"))
                .and_then(|audio| {
                    std::fs::write(&output_path, audio)
                        .map_err(|error| format!("failed to write audio: {error}"))
                });
            let _ = tx.send(BackgroundEvent::PodcastAudio {
                episode_id,
                path: output_string,
                result,
            });
        });
    }
}

impl eframe::App for OpenNotebookApp {
    fn logic(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.drain_events(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        egui::Panel::top("top-bar").show(ui, |ui| self.render_top_bar(ui));
        egui::Panel::left("notebooks")
            .default_size(250.0)
            .show(ui, |ui| self.render_notebook_sidebar(ui));
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| match self.tab {
                Tab::Notebook => self.render_notebook_tab(ui),
                Tab::Search => self.render_search_tab(ui),
                Tab::Chat => self.render_chat_tab(ui),
                Tab::Transformations => self.render_transformations_tab(ui),
                Tab::Models => self.render_models_tab(ui),
                Tab::Podcasts => self.render_podcasts_tab(ui),
                Tab::Settings => self.render_settings_tab(ui),
            });
        });
    }
}

fn is_audio_path(path: &std::path::Path) -> bool {
    matches!(
        path.extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default()
            .to_lowercase()
            .as_str(),
        "mp3" | "wav" | "m4a" | "aac" | "flac" | "ogg" | "oga" | "opus" | "webm"
    )
}

fn sanitize_file_stem(title: &str) -> String {
    let sanitized = title
        .chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string();
    if sanitized.is_empty() {
        "podcast-episode".to_string()
    } else {
        sanitized
    }
}

fn result_in_notebook(workspace: &Workspace, result: &SearchResult, notebook_id: &Id) -> bool {
    match result.kind {
        crate::search::SearchResultKind::Source => workspace
            .sources
            .get(&result.item_id)
            .is_some_and(|source| source.notebook_ids.iter().any(|id| id == notebook_id)),
        crate::search::SearchResultKind::Note => workspace
            .notes
            .get(&result.item_id)
            .is_some_and(|note| note.notebook_id.as_ref() == Some(notebook_id)),
        crate::search::SearchResultKind::Insight => workspace
            .source_insights
            .get(&result.item_id)
            .and_then(|insight| workspace.sources.get(&insight.source_id))
            .is_some_and(|source| source.notebook_ids.iter().any(|id| id == notebook_id)),
    }
}

fn build_search_context(
    workspace: &Workspace,
    results: &[SearchResult],
    budget_chars: usize,
) -> String {
    let mut sections = Vec::new();
    for result in results.iter().take(8) {
        match result.kind {
            crate::search::SearchResultKind::Source => {
                if let Some(source) = workspace.sources.get(&result.item_id) {
                    sections.push(format!(
                        "## Source: {}
Citation: [source:{}]

{}",
                        source.title,
                        citation_key(&source.id),
                        source.full_text
                    ));
                }
            }
            crate::search::SearchResultKind::Note => {
                if let Some(note) = workspace.notes.get(&result.item_id) {
                    sections.push(format!(
                        "## Note: {}
Citation: [note:{}]

{}",
                        note.title,
                        citation_key(&note.id),
                        note.content
                    ));
                }
            }
            crate::search::SearchResultKind::Insight => {
                if let Some(insight) = workspace.source_insights.get(&result.item_id) {
                    sections.push(format!(
                        "## Insight: {}
Citation: [insight:{}]

{}",
                        result.title,
                        citation_key(&insight.id),
                        insight.content
                    ));
                }
            }
        }
    }
    truncate_chars(
        &sections.join(
            "

",
        ),
        budget_chars,
    )
}

fn build_notebook_context(workspace: &Workspace, notebook_id: &Id, budget_chars: usize) -> String {
    let mut sections = Vec::new();
    for source in workspace
        .sources
        .values()
        .filter(|source| source.notebook_ids.iter().any(|id| id == notebook_id))
    {
        let mut section = format!(
            "## Source: {}\nCitation: [source:{}]\n\n{}",
            source.title,
            citation_key(&source.id),
            source.full_text
        );
        let insights = workspace
            .source_insights
            .values()
            .filter(|insight| insight.source_id == source.id)
            .map(|insight| {
                format!(
                    "- {} [insight:{}]: {}",
                    insight.insight_type,
                    citation_key(&insight.id),
                    insight.content
                )
            })
            .collect::<Vec<_>>();
        if !insights.is_empty() {
            section.push_str("\n\nInsights:\n");
            section.push_str(&insights.join("\n"));
        }
        sections.push(section);
    }
    for note in workspace
        .notes
        .values()
        .filter(|note| note.notebook_id.as_ref() == Some(notebook_id))
    {
        sections.push(format!(
            "## Note: {}\nCitation: [note:{}]\n\n{}",
            note.title,
            citation_key(&note.id),
            note.content
        ));
    }
    truncate_chars(&sections.join("\n\n"), budget_chars)
}

#[cfg(test)]
mod tests {
    use super::OpenNotebookApp;

    #[test]
    fn duplicate_link_normalization_strips_scheme_www_tracking_and_fragments() {
        assert_eq!(
            OpenNotebookApp::normalize_link_for_duplicates(
                "https://www.Example.com/article?utm_source=newsletter&ref=homepage#comments"
            ),
            "example.com/article"
        );
        assert_eq!(
            OpenNotebookApp::normalize_link_for_duplicates("http://example.com/article?page=2"),
            "example.com/article?page=2"
        );
        assert_eq!(
            OpenNotebookApp::normalize_link_for_duplicates("https://youtu.be/abc?si=track"),
            "youtu.be/abc"
        );
    }
}
