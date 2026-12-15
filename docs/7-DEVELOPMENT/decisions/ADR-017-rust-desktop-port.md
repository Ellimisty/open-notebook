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
- Provider calls use direct Rust HTTP clients. OpenAI, OpenAI-compatible endpoints, Anthropic chat, and Ollama are represented first because they cover hosted and local operation without reimplementing every upstream provider at once.
- API keys are stored through the operating-system keyring. The workspace file stores credential metadata and `has_api_key`, never the secret value.
- Lexical search is local. Vector search uses configured embedding providers and stores embeddings beside the indexed entities.
- Podcast generation currently stops at script generation. Audio synthesis remains represented in the domain model until a text-to-speech backend is ported.
- The Python/TypeScript implementation remains in the fork during migration as the behavior reference and compatibility source. Removing it before feature parity would make the port less complete, not more pure.

## Alternatives considered

- **Tauri with the existing React frontend**: faster UI reuse, but the user interface would remain TypeScript/browser-based rather than pure Rust.
- **A Rust backend plus web frontend**: preserves the client/server split and operational complexity the desktop port is meant to remove.
- **Immediate SurrealDB replacement with SQLite**: attractive for relational querying, but the first milestone needed a minimal persistence boundary before choosing the final schema. Versioned JSON keeps all domain data inspectable while the Rust model stabilizes.
- **Deleting the upstream implementation at the start**: would make the repository nominally Rust-only while losing the reference implementation and making parity verification impractical.

## Consequences

- The port can be built with `cargo run`/`cargo build --release` on a machine with Rust and no Python, Node.js, Docker, or SurrealDB service.
- Feature parity is explicit migration work rather than an assumption. Known gaps include all 24 upstream providers, streaming responses, exact background-job semantics, audio ingestion and synthesis, migrations from existing SurrealDB installations, citations, internationalization, and the upstream UI's full information architecture.
- Large workspaces may outgrow whole-file JSON persistence. When the schema stabilizes, the storage layer should move behind a repository trait so a pure-Rust embedded database or SQLite-compatible backend can replace it without rewriting the UI.
- Because credentials live in the OS keyring, copying a workspace file to another machine does not copy API keys. Users must re-enter or separately migrate credentials.
