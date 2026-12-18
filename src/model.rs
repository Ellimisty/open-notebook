use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use uuid::Uuid;

pub type Id = String;

pub fn new_id() -> Id {
    Uuid::new_v4().simple().to_string()
}

pub fn now() -> DateTime<Utc> {
    Utc::now()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Notebook {
    pub id: Id,
    pub name: String,
    pub description: String,
    pub archived: bool,
    pub last_viewed_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Notebook {
    pub fn new(name: String, description: String) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            name,
            description,
            archived: false,
            last_viewed_at: None,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AssetKind {
    File,
    Url,
    Text,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Asset {
    pub kind: AssetKind,
    pub uri: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ProcessingStatus {
    #[default]
    Ready,
    Queued,
    Processing,
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingChunk {
    pub order: usize,
    pub content: String,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Source {
    pub id: Id,
    pub asset: Option<Asset>,
    pub title: String,
    pub topics: Vec<String>,
    pub full_text: String,
    pub notebook_ids: Vec<Id>,
    pub status: ProcessingStatus,
    pub chunks: Vec<EmbeddingChunk>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Source {
    pub fn new(
        title: String,
        full_text: String,
        asset: Option<Asset>,
        notebook_id: Option<Id>,
    ) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            asset,
            title,
            topics: Vec::new(),
            full_text,
            notebook_ids: notebook_id.into_iter().collect(),
            status: ProcessingStatus::Ready,
            chunks: Vec::new(),
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceInsight {
    pub id: Id,
    pub source_id: Id,
    pub insight_type: String,
    pub content: String,
    pub embedding: Vec<f32>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl SourceInsight {
    pub fn new(source_id: Id, insight_type: String, content: String) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            source_id,
            insight_type,
            content,
            embedding: Vec::new(),
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum NoteType {
    Human,
    Ai,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Note {
    pub id: Id,
    pub title: String,
    pub note_type: NoteType,
    pub content: String,
    pub notebook_id: Option<Id>,
    pub embedding: Vec<f32>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Note {
    pub fn new(
        title: String,
        content: String,
        note_type: NoteType,
        notebook_id: Option<Id>,
    ) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            title,
            note_type,
            content,
            notebook_id,
            embedding: Vec::new(),
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub created_at: DateTime<Utc>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            created_at: now(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatSession {
    pub id: Id,
    pub title: String,
    pub notebook_id: Option<Id>,
    pub source_id: Option<Id>,
    pub model_id: Option<Id>,
    pub messages: Vec<ChatMessage>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl ChatSession {
    pub fn new(title: String, notebook_id: Option<Id>, source_id: Option<Id>) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            title,
            notebook_id,
            source_id,
            model_id: None,
            messages: Vec::new(),
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transformation {
    pub id: Id,
    pub name: String,
    pub title: String,
    pub description: String,
    pub prompt: String,
    pub apply_default: bool,
    pub model_id: Option<Id>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Transformation {
    pub fn new(
        name: String,
        title: String,
        description: String,
        prompt: String,
        apply_default: bool,
    ) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            name,
            title,
            description,
            prompt,
            apply_default,
            model_id: None,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProviderKind {
    OpenAi,
    OpenAiCompatible,
    Anthropic,
    AnthropicCompatible,
    Ollama,
    Omlx,
    Google,
    Groq,
    Mistral,
    DeepSeek,
    Xai,
    OpenRouter,
    Dashscope,
    MiniMax,
    Novita,
    SiliconFlow,
    Zai,
    Ppq,
    Cohere,
    Voyage,
    ElevenLabs,
    Deepgram,
    Azure,
    Vertex,
}

impl ProviderKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::OpenAi => "OpenAI",
            Self::OpenAiCompatible => "OpenAI-compatible",
            Self::Anthropic => "Anthropic",
            Self::AnthropicCompatible => "Anthropic-compatible",
            Self::Ollama => "Ollama",
            Self::Omlx => "OMLX",
            Self::Google => "Google Gemini",
            Self::Groq => "Groq",
            Self::Mistral => "Mistral",
            Self::DeepSeek => "DeepSeek",
            Self::Xai => "xAI",
            Self::OpenRouter => "OpenRouter",
            Self::Dashscope => "DashScope",
            Self::MiniMax => "MiniMax",
            Self::Novita => "Novita",
            Self::SiliconFlow => "SiliconFlow",
            Self::Zai => "Z.ai",
            Self::Ppq => "PPQ",
            Self::Cohere => "Cohere",
            Self::Voyage => "Voyage",
            Self::ElevenLabs => "ElevenLabs",
            Self::Deepgram => "Deepgram",
            Self::Azure => "Azure OpenAI",
            Self::Vertex => "Google Vertex AI",
        }
    }

    pub fn all() -> Vec<Self> {
        vec![
            Self::OpenAi,
            Self::Ollama,
            Self::OpenAiCompatible,
            Self::Anthropic,
            Self::AnthropicCompatible,
            Self::Google,
            Self::Groq,
            Self::Mistral,
            Self::DeepSeek,
            Self::Xai,
            Self::OpenRouter,
            Self::Dashscope,
            Self::MiniMax,
            Self::Novita,
            Self::SiliconFlow,
            Self::Zai,
            Self::Ppq,
            Self::Cohere,
            Self::Voyage,
            Self::ElevenLabs,
            Self::Deepgram,
            Self::Omlx,
            Self::Azure,
            Self::Vertex,
        ]
    }

    pub fn uses_openai_protocol(&self) -> bool {
        matches!(
            self,
            Self::OpenAi
                | Self::OpenAiCompatible
                | Self::Omlx
                | Self::Google
                | Self::Groq
                | Self::Mistral
                | Self::DeepSeek
                | Self::Xai
                | Self::OpenRouter
                | Self::Dashscope
                | Self::MiniMax
                | Self::Novita
                | Self::SiliconFlow
                | Self::Zai
                | Self::Ppq
                | Self::Azure
                | Self::Vertex
        )
    }

    pub fn uses_anthropic_protocol(&self) -> bool {
        matches!(self, Self::Anthropic | Self::AnthropicCompatible)
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::OpenAi => "https://api.openai.com/v1",
            Self::OpenAiCompatible => "",
            Self::Anthropic => "https://api.anthropic.com",
            Self::AnthropicCompatible => "",
            Self::Ollama => "http://127.0.0.1:11434",
            Self::Omlx => "http://127.0.0.1:11435/v1",
            Self::Google => "https://generativelanguage.googleapis.com/v1beta/openai",
            Self::Groq => "https://api.groq.com/openai/v1",
            Self::Mistral => "https://api.mistral.ai/v1",
            Self::DeepSeek => "https://api.deepseek.com/v1",
            Self::Xai => "https://api.x.ai/v1",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::Dashscope => "https://dashscope.aliyuncs.com/compatible-mode/v1",
            Self::MiniMax => "https://api.minimax.io/v1",
            Self::Novita => "https://api.novita.ai/v3/openai",
            Self::SiliconFlow => "https://api.siliconflow.com/v1",
            Self::Zai => "https://api.z.ai/api/paas/v4",
            Self::Ppq => "https://api.ppq.ai/v1",
            Self::Cohere => "https://api.cohere.ai",
            Self::Voyage => "https://api.voyageai.com/v1",
            Self::ElevenLabs => "https://api.elevenlabs.io/v1",
            Self::Deepgram => "https://api.deepgram.com/v1",
            Self::Azure => "",
            Self::Vertex => "",
        }
    }

    pub fn supports_chat(&self) -> bool {
        self.uses_openai_protocol()
            || self.uses_anthropic_protocol()
            || matches!(self, Self::Ollama | Self::Cohere)
    }

    pub fn supports_embeddings(&self) -> bool {
        matches!(self, Self::Ollama | Self::Voyage | Self::Cohere) || self.uses_openai_protocol()
    }

    pub fn supports_text_to_speech(&self) -> bool {
        matches!(
            self,
            Self::OpenAi
                | Self::OpenAiCompatible
                | Self::Ppq
                | Self::ElevenLabs
                | Self::Deepgram
                | Self::MiniMax
        )
    }

    pub fn supports_speech_to_text(&self) -> bool {
        matches!(
            self,
            Self::OpenAi | Self::OpenAiCompatible | Self::Ppq | Self::Deepgram
        )
    }

    pub fn implementation_note(&self) -> Option<&'static str> {
        match self {
            Self::Azure => Some(
                "Azure OpenAI uses deployment endpoints. Set the credential base URL to https://<resource>.openai.azure.com (optionally including /openai/deployments/<deployment> and ?api-version=...) and use the deployment name as the model identifier.",
            ),
            Self::Vertex => Some(
                "Vertex AI uses service-account OAuth. Paste the full service-account JSON key into the credential API-key field, use publisher model names such as google/gemini-2.5-flash or google/text-embedding-005, and optionally set the base URL to a location (default us-central1).",
            ),
            Self::Voyage => Some("Voyage is embeddings-only."),
            Self::MiniMax => Some(
                "MiniMax chat uses its OpenAI-compatible endpoint; speech synthesis uses the native t2a_v2 API with the group ID read from the JWT API key.",
            ),
            Self::ElevenLabs => Some("ElevenLabs is audio-only in this port."),
            Self::Deepgram => Some("Deepgram is audio-only in this port."),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum ModelType {
    Chat,
    Transformation,
    Embedding,
    TextToSpeech,
    SpeechToText,
}

impl ModelType {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Chat => "Chat",
            Self::Transformation => "Transformation",
            Self::Embedding => "Embedding",
            Self::TextToSpeech => "Text to speech",
            Self::SpeechToText => "Speech to text",
        }
    }

    pub fn all() -> [Self; 5] {
        [
            Self::Chat,
            Self::Transformation,
            Self::Embedding,
            Self::TextToSpeech,
            Self::SpeechToText,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Credential {
    pub id: Id,
    pub name: String,
    pub provider: ProviderKind,
    pub base_url: String,
    pub has_api_key: bool,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl Credential {
    pub fn new(name: String, provider: ProviderKind, base_url: String, has_api_key: bool) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            name,
            provider,
            base_url,
            has_api_key,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub id: Id,
    pub name: String,
    pub provider: ProviderKind,
    pub model: String,
    pub model_type: ModelType,
    pub credential_id: Option<Id>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl ModelConfig {
    pub fn new(
        name: String,
        provider: ProviderKind,
        model: String,
        model_type: ModelType,
        credential_id: Option<Id>,
    ) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            name,
            provider,
            model,
            model_type,
            credential_id,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    pub default_chat_model: Option<Id>,
    pub default_transformation_model: Option<Id>,
    pub default_embedding_model: Option<Id>,
    pub default_podcast_model: Option<Id>,
    #[serde(default)]
    pub default_text_to_speech_model: Option<Id>,
    #[serde(default)]
    pub default_speech_to_text_model: Option<Id>,
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub context_token_budget: usize,
    #[serde(default = "default_auto_embed")]
    pub auto_embed: bool,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default)]
    pub large_context_model: Option<Id>,
}

fn default_language() -> String {
    "en-US".to_string()
}

fn default_auto_embed() -> bool {
    true
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            default_chat_model: None,
            default_transformation_model: None,
            default_embedding_model: None,
            default_podcast_model: None,
            default_text_to_speech_model: None,
            default_speech_to_text_model: None,
            chunk_size: 1600,
            chunk_overlap: 240,
            context_token_budget: 24_000,
            auto_embed: true,
            language: default_language(),
            large_context_model: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerProfile {
    pub id: Id,
    pub name: String,
    pub voice: String,
    pub personality: String,
    #[serde(default)]
    pub voice_model_id: Option<Id>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl SpeakerProfile {
    pub fn new(name: String, voice: String, personality: String) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            name,
            voice,
            personality,
            voice_model_id: None,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeProfile {
    pub id: Id,
    pub name: String,
    pub description: String,
    pub speaker_profile_ids: Vec<Id>,
    pub prompt: String,
    #[serde(default = "default_num_segments")]
    pub num_segments: usize,
    #[serde(default)]
    pub language: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

fn default_num_segments() -> usize {
    5
}

impl EpisodeProfile {
    pub fn new(
        name: String,
        description: String,
        speaker_profile_ids: Vec<Id>,
        prompt: String,
    ) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            name,
            description,
            speaker_profile_ids,
            prompt,
            num_segments: default_num_segments(),
            language: None,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EpisodeStatus {
    Draft,
    ScriptReady,
    AudioReady,
    AudioUnavailable,
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PodcastEpisode {
    pub id: Id,
    pub notebook_id: Id,
    pub episode_profile_id: Option<Id>,
    pub title: String,
    pub script: String,
    pub audio_path: Option<String>,
    pub status: EpisodeStatus,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

impl PodcastEpisode {
    pub fn new(notebook_id: Id, episode_profile_id: Option<Id>, title: String) -> Self {
        let timestamp = now();
        Self {
            id: new_id(),
            notebook_id,
            episode_profile_id,
            title,
            script: String::new(),
            audio_path: None,
            status: EpisodeStatus::Draft,
            created_at: timestamp,
            updated_at: timestamp,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Workspace {
    pub schema_version: u32,
    pub notebooks: BTreeMap<Id, Notebook>,
    pub sources: BTreeMap<Id, Source>,
    pub source_insights: BTreeMap<Id, SourceInsight>,
    pub notes: BTreeMap<Id, Note>,
    pub chat_sessions: BTreeMap<Id, ChatSession>,
    pub transformations: BTreeMap<Id, Transformation>,
    pub credentials: BTreeMap<Id, Credential>,
    pub models: BTreeMap<Id, ModelConfig>,
    pub speaker_profiles: BTreeMap<Id, SpeakerProfile>,
    pub episode_profiles: BTreeMap<Id, EpisodeProfile>,
    pub podcast_episodes: BTreeMap<Id, PodcastEpisode>,
    pub settings: Settings,
}

impl Default for Workspace {
    fn default() -> Self {
        let mut workspace = Self {
            schema_version: 1,
            notebooks: BTreeMap::new(),
            sources: BTreeMap::new(),
            source_insights: BTreeMap::new(),
            notes: BTreeMap::new(),
            chat_sessions: BTreeMap::new(),
            transformations: BTreeMap::new(),
            credentials: BTreeMap::new(),
            models: BTreeMap::new(),
            speaker_profiles: BTreeMap::new(),
            episode_profiles: BTreeMap::new(),
            podcast_episodes: BTreeMap::new(),
            settings: Settings::default(),
        };
        workspace.seed_defaults();
        workspace
    }
}

impl Workspace {
    pub fn seed_defaults(&mut self) {
        if self.transformations.is_empty() {
            for (name, title, description, prompt) in default_transformations() {
                let transformation = Transformation::new(name, title, description, prompt, true);
                self.transformations
                    .insert(transformation.id.clone(), transformation);
            }
        }
        if self.speaker_profiles.is_empty() {
            let host = SpeakerProfile::new(
                "Host".to_string(),
                "default".to_string(),
                "Curious, concise, and good at synthesizing research.".to_string(),
            );
            let expert = SpeakerProfile::new(
                "Expert".to_string(),
                "default".to_string(),
                "Precise, evidence-oriented, and careful about uncertainty.".to_string(),
            );
            let host_id = host.id.clone();
            let expert_id = expert.id.clone();
            self.speaker_profiles.insert(host_id.clone(), host);
            self.speaker_profiles.insert(expert_id.clone(), expert);
            let profile = EpisodeProfile::new(
                "Deep dive".to_string(),
                "A concise two-speaker discussion of the notebook.".to_string(),
                vec![host_id, expert_id],
                "Create an engaging podcast script that explains the key ideas, evidence, tensions, and open questions in the supplied research context. Use speaker labels.".to_string(),
            );
            self.episode_profiles.insert(profile.id.clone(), profile);
        }
    }
}

fn default_transformations() -> Vec<(String, String, String, String)> {
    vec![
        (
            "summary".to_string(),
            "Summary".to_string(),
            "Concise summary of the source.".to_string(),
            "Summarize the following source. Capture the central claims, important evidence, limitations, and actionable takeaways.".to_string(),
        ),
        (
            "key-insights".to_string(),
            "Key insights".to_string(),
            "Bulleted insights and implications.".to_string(),
            "Extract the key insights from the following source as concise bullets. Include why each insight matters.".to_string(),
        ),
        (
            "study-guide".to_string(),
            "Study guide".to_string(),
            "Questions and answers for learning.".to_string(),
            "Turn the following source into a compact study guide with key concepts, questions, answers, and memory hooks.".to_string(),
        ),
    ]
}
