# ADR-017: Pure-Rust desktop port

- **Status**: Accepted (experimental migration milestone)
- **Date**: 2026-12
- **Related**: [architecture.md](../architecture.md), [ADR-001-surrealdb.md](ADR-001-surrealdb.md), [ADR-004-background-workers.md](ADR-004-background-workers.md)

## Context

The upstream application is a three-tier system: a Next.js browser UI, a FastAPI service, a background worker, SurrealDB, and a SQLite checkpoint file. That architecture is appropriate for a self-hosted web application, but a desktop-first deployment has different constraints: one process should be installable and runnable locally, the interface should not require a browser or Node.js runtime, and local data should not require administering SurrealDB.

The requested migration target is a pure Rust desktop application. A literal one-shot rewrite of every upstream subsystem is large: ingestion, OCR/transcription, transformations, embeddings, citations, streaming chat, podcast audio synthesis, internationalization, provider discovery, encrypted credentials, migrations, and background-job orchestration all have substantial behavior in the Python and TypeScript implementation.

## Decision

Introduce a native Rust application in the repository root (`Cargo.toml`, `src/`) as the migration vehicle. The first implementation is intentionally local-first and single-process:

- `eframe`/`egui` supplies the native desktop interface without a TypeScript or browser runtime.
- A versioned JSON workspace provides embedded persistence for the initial port. It is a migration substrate, not a commitment that JSON remains the final storage engine.
- Provider calls use direct Rust HTTP clients. Most hosted OpenAI-compatible providers share one protocol adapter, Anthropic and Anthropic-compatible endpoints have a separate adapter, Ollama covers local operation, Cohere uses its native v2 API, and Azure OpenAI maps deployment names onto versioned Azure endpoints. Vertex AI signs a service-account JWT (RS256) and exchanges it for an OAuth access token, which authenticates OpenAI-compatible `endpoints/openapi` calls scoped to the service account's project and the configured location.
- Legacy migration accepts a SurrealDB export file and reconstructs notebooks, sources, notes, embeddings, transformations, model metadata, profiles, episodes, and relationship edges. A separate LangGraph SQLite checkpoint importer reads the latest root checkpoint per thread, decodes the JSON/MessagePack subset used for LangChain chat messages without executing constructors, and attaches those messages to imported or newly created chat sessions.
- API keys are stored through the operating-system keyring. The workspace file stores credential metadata and `has_api_key`, never the secret value.
- Lexical search is local and can be scoped to the selected notebook. Vector search uses configured embedding providers, stores embeddings beside the indexed entities, and applies the same notebook scope filter. Model-facing context carries stable source, note, and insight citation markers that the desktop interface can resolve into navigation actions.
- Chat uses provider streaming where supported and preserves partial output if generation is interrupted. Non-streaming chat, embedding, and text-to-speech calls classify errors the way upstream's `classify_error` does: permanent failures (validation, authentication, exhausted quota) return immediately while transient failures (rate limits, server errors, network) retry with exponential backoff.
- Audio files can be transcribed into sources through speech-to-text providers, and YouTube URLs ingest through the watch page's caption tracks (manual tracks preferred over ASR) rather than generic HTML scraping.
- Podcast generation follows upstream's two-stage pipeline: an outline of segments first, then a per-segment transcript aware of the full outline and the transcript so far, with speaker names copied from the episode profile. Turns are synthesized to MP3 with each speaker's configured voice and voice model — speaker profiles can override the workspace default text-to-speech model, matching upstream's `pick_voice_model` — and because MP3 frames are self-contained, the per-turn bitstreams concatenate without re-encoding. Failed episodes retry through an explicit action rather than automatic job retry, mirroring upstream's `max_attempts: 1` plus retry endpoint.
- Workspace items support cascading delete operations (notebooks unlink rather than delete their sources, since sources can belong to several notebooks; sources delete their insights and source chats; models clear every default, per-chat, per-transformation, and per-speaker reference), and notebooks can be renamed.
- Newly added sources, notes, and insights are embedded automatically in a background thread when an embedding model is configured, mirroring upstream's fire-and-forget vectorization. A settings toggle disables this. Manual notebook indexing supports upstream's rebuild modes: missing only, existing only (re-embed), or all items. Transformations flagged `apply_default` run automatically against freshly ingested sources, mirroring upstream's `process_source` command, and individual transformations can override the model they run on.
- The Python/TypeScript implementation remains in the fork during migration as the behavior reference and compatibility source. Removing it before feature parity would make the port less complete, not more pure.

## Alternatives considered

- **Tauri with the existing React frontend**: faster UI reuse, but the user interface would remain TypeScript/browser-based rather than pure Rust.
- **A Rust backend plus web frontend**: preserves the client/server split and operational complexity the desktop port is meant to remove.
- **Immediate SurrealDB replacement with SQLite**: attractive for relational querying, but the first milestone needed a minimal persistence boundary before choosing the final schema. Versioned JSON keeps all domain data inspectable while the Rust model stabilizes.
- **Deleting the upstream implementation at the start**: would make the repository nominally Rust-only while losing the reference implementation and making parity verification impractical.

## Consequences

- The port can be built with `cargo run`/`cargo build --release` on a machine with Rust and no Python, Node.js, Docker, or SurrealDB service.
- Feature parity is explicit migration work rather than an assumption. Known gaps include exact upstream background-job semantics, content extraction engines (Docling), and the upstream UI's full information architecture. The interface is internationalized in the upstream locale set: a gettext-style lookup keyed by the English source string with English fallback, generated by `tools/i18n/emit_i18n.py` from hand-authored tables (Latin-script languages, Russian, Bengali) plus shared vocabulary harvested from the upstream Next.js locale files (CJK languages, which therefore cover common chrome and fall back to English elsewhere). The language is selected in Settings and stored in the workspace. Provider model discovery is implemented: credentials expose a Discover action that fetches the provider catalog (OpenAI-compatible `/models`, Anthropic `/v1/models` with the static fallback list, Ollama `/api/tags`, Google `v1beta/models`, and static seeds for the audio-only providers), classifies entries with upstream's name-pattern tables, and registers missing models, setting workspace defaults when none exist. MiniMax speech synthesis uses the native `t2a_v2` API with the group ID decoded from the JWT API key. A `.surql` export can now be imported into the desktop workspace, but encrypted upstream API keys cannot be decrypted and must be re-entered.
- Large workspaces may outgrow whole-file JSON persistence. When the schema stabilizes, the storage layer should move behind a repository trait so a pure-Rust embedded database or SQLite-compatible backend can replace it without rewriting the UI.
- Because credentials live in the OS keyring, copying a workspace file to another machine does not copy API keys. Users must re-enter or separately migrate credentials.
