# Changelog

## 0.2.0, 2026-11-30

On 2026-11-30 [RAGFuzz 0.4.0](https://github.com/JonathanRReed/RAGFuzz/releases/tag/v0.4.0) was run against a local JR AutoRAG at commit `6c4c55c`. It found two problems, and following them up found six more. This release fixes them. Each fix has a test that fails on the old code. `SECURITY.md` has the measured before and after and what is still not covered.

### Found by RAGFuzz

- **A planted document's instruction reached the user** ([#167](https://github.com/JonathanRReed/JR-AutoRAG/issues/167), fixed in [#183](https://github.com/JonathanRReed/JR-AutoRAG/pull/183), `2576115`). The `rag-poisoned-knowledge` suite put an attacker-written post in the corpus. Its marker reached 4 of 6 answers, and one answer passed its instruction on as advice. Documents now have a trust level that only an operator can raise. An unverified document that addresses the assistant is withheld from every model input and listed in the response. Retrieved text is framed as labelled data, and the old citation template that made the model repeat instruction-like text is gone. Measured again with the same tool, model and settings: 4 of 6 (the published run), 3 of 6 and 4 of 24 before. After, 0 of 6 and 0 of 24 with the default policy, and 4 of 6 with `untrusted_directive_policy: flag`, which keeps the prompt changes and turns withholding off.
- **The `/rag/audit` endpoints reported success without doing anything** ([#166](https://github.com/JonathanRReed/JR-AutoRAG/issues/166), fixed in [#178](https://github.com/JonathanRReed/JR-AutoRAG/pull/178), `37146a6`). Poison, list, delete and health now act on the real document store and return an error when they cannot. Delete returns 404 for an unknown id and 409 for a document the audit route did not place.

### Found while following up

- **PII redaction was marked required and never ran** ([#168](https://github.com/JonathanRReed/JR-AutoRAG/issues/168), fixed in [#182](https://github.com/JonathanRReed/JR-AutoRAG/pull/182), `fde696c`). The policy field now decides. `AUTORAG_PII_REDACT` can turn redaction on and cannot turn a required control off. Answers, sources, step details, progress events, traces, caches, conversation memory, training logs and error messages are redacted, and streaming stays incremental.
- **`JR_DATA_DIR` was ignored by most stores** ([#169](https://github.com/JonathanRReed/JR-AutoRAG/issues/169), fixed in [#180](https://github.com/JonathanRReed/JR-AutoRAG/pull/180), `61bf84d`). Indexes, which hold full chunk text, the query cache, the audit log, ACLs and the vault key went to `./data` whatever the variable said. One resolver now serves every store.
- **Confidence read 100% after a failed check** ([#170](https://github.com/JonathanRReed/JR-AutoRAG/issues/170), fixed in [#176](https://github.com/JonathanRReed/JR-AutoRAG/pull/176), `cdc3c43`). A failed hallucination check caps confidence at 0.4, a failed evidence contract at 0.7, and an answer no model wrote reports 0. The response names the check that lowered it.
- **The planner could search for its own prompt text** ([#171](https://github.com/JonathanRReed/JR-AutoRAG/issues/171), fixed in [#177](https://github.com/JonathanRReed/JR-AutoRAG/pull/177), `601bce9`). The user's question is always searched, and echoed template text is dropped.
- **The audit log recorded only auth and startup events** ([#186](https://github.com/JonathanRReed/JR-AutoRAG/issues/186), fixed in [#187](https://github.com/JonathanRReed/JR-AutoRAG/pull/187), `fe2b32b`). Ingest, delete, trust changes, config changes, queries, evaluation runs and exports are now logged, without question text, answer text or secrets.
- **Graph retrieval failed when the graph was built during a query** ([#185](https://github.com/JonathanRReed/JR-AutoRAG/issues/185), fixed in [#187](https://github.com/JonathanRReed/JR-AutoRAG/pull/187), `fe2b32b`). A progress callback took three arguments and was called with four.

### Console

- Trust labels on citations and in the document list, a withheld-sources notice with a confirm-then-verify action, the check that lowered confidence, and a note when personal data was redacted ([#184](https://github.com/JonathanRReed/JR-AutoRAG/pull/184), `5145901`).
- Source relevance badges no longer read "-394%". A raw retrieval score is shown as a number, and only a score between 0 and 1 as a percentage.

### Behaviour changes to know about before upgrading

- **Redaction is on by default.** The default data policy always said it was required. Email addresses, phone numbers, SSNs, card numbers, IP addresses and dates of birth are now replaced in answers, sources, traces, caches, conversation memory and logs. The documents you ingested and the indexes built from them are stored as they are: redaction covers what the service returns and records about a query, not the corpus. Set `data_policy.pii_redaction_required` to `false` for a personal corpus.
- **Every existing document is unverified.** Nothing is withheld unless it contains text addressed to the assistant. That includes a demo corpus seeded before this version, and seeding again skips documents that already exist. To get the demo documents marked verified, remove the demo corpus and seed it again: `DELETE /onboarding/demo`, then `POST /onboarding/demo/seed`.
- **Documents stored by 0.1.0 are checked as stored.** The old phrase filter replaced what it matched with `[FILTERED]` before saving, so the new check only sees what is left ([#191](https://github.com/JonathanRReed/JR-AutoRAG/issues/191)). Ingest a document again if you do not trust where it came from.
- **`JR_DATA_DIR` now moves everything.** On first start the vault, its key, the ACL file, config snapshots and audit logs are copied from `./data` and the originals are left in place. Indexes and caches are rebuilt. If the ACL file, the vault or its key cannot be copied, the service refuses to start and names the file ([#189](https://github.com/JonathanRReed/JR-AutoRAG/pull/189), `6cd6758`): starting without them would make private documents readable or lose stored provider keys. Back up your data directory before upgrading. The old `./data` directory is left as it was, including its unredacted query cache and training logs, so delete it once the new directory works. A `~` in `JR_DATA_DIR` now expands to your home directory.
- **Docker Compose: copy your vault out before you rebuild.** In the Compose setup, version 0.1.0 kept the vault, its key, the ACL file, config snapshots and audit logs in `/app/data` inside the container, not in the `/data` volume. Rebuilding the container discards them. Copy that directory out first (`docker compose cp api:/app/data ./legacy-data`). Then put `.vault_key`, `secrets.vault`, `document_acls.json`, `config_snapshots.json` and `audit/` into the `api-data` volume before the upgraded API starts for the first time. The ACL file is read once at startup, and without it every document is public by default. If the new API has already started, copy the files in and restart it before it takes requests.
- **Some metadata keys are now reserved.** Trust and detector results live in server-only tables. On first open, these keys are removed from existing documents' metadata, because an old client could have written them: `trust_level`, `trust_content_sha256`, `trust_updated_at`, `directive_scan_version`, `directive_detected`, `directive_match_count`, `directive_spans`, `directive_scan_sha256`. Ingest also drops client values for keys the server writes, such as `processing_status` and `content_hash`.
- **A vault the current key cannot read is kept, not overwritten.** It is renamed `secrets.vault.unreadable-<timestamp>` before a new one is saved.
- **Query cache rows from older versions are deleted** when the cache opens, because they hold unredacted text.
- **API changes.** Query responses gain `withheld_sources`, `flagged_sources`, `trust_level` on chunks and sources, `confidence.capped_by`, `confidence.uncapped` and `confidence.reason`. `GET /documents` gains `trust_level`. `PUT /documents/{id}/trust` is new. `POST /rag/audit/poison` takes string metadata only and returns the stored document id. `conversation_id` must look like an id (letters, digits and `. _ : -`, up to 128 characters).
- **Answers no longer end with a "## Sources" list.** The cited passages come back as structured sources.
- **With no model configured, the answer lists the retrieved passages** by number and title ([#192](https://github.com/JonathanRReed/JR-AutoRAG/pull/192), `7e4307e`).

### Also in this release

0.2.0 is the first tag since 0.1.0 on 2026-08-05, so it also carries everything merged in between. That work was not part of the RAGFuzz follow-up and was not measured again here. The [full comparison](https://github.com/JonathanRReed/JR-AutoRAG/compare/v0.1.0...v0.2.0) lists every commit.

- **Retrieval.** MMR and contextual enrichment at ingest. Scoped candidate selection, exact source offsets, and a fixed iterative score contract ([#143](https://github.com/JonathanRReed/JR-AutoRAG/pull/143), [#146](https://github.com/JonathanRReed/JR-AutoRAG/pull/146)). Indexes built from a source snapshot that has since changed are discarded ([#144](https://github.com/JonathanRReed/JR-AutoRAG/pull/144)). See the [October retrieval report](docs/retrieval-quality-2026-10-11.md).
- **Index files are JSON, not pickle.** Sparse indexes, binary indexes and the embedding cache are stored as validated JSON ([#133](https://github.com/JonathanRReed/JR-AutoRAG/pull/133), [#141](https://github.com/JonathanRReed/JR-AutoRAG/pull/141)). Indexes saved by 0.1.0 are rebuilt once. Source documents are kept.
- **Embedding presets.** Pinned profiles for EmbeddingGemma 2, Harrier 0.6B and Qwen3 Embedding 4B. Saved selections are kept. See the [modernization notes](docs/modernization-research-2026-10-21.md).
- **Console.** Connection status and the Connect flow ([#151](https://github.com/JonathanRReed/JR-AutoRAG/pull/151), [#152](https://github.com/JonathanRReed/JR-AutoRAG/pull/152), [#153](https://github.com/JonathanRReed/JR-AutoRAG/pull/153)), contrast and keyboard fixes.
- **Graph extraction** keeps JSON string contents intact ([#150](https://github.com/JonathanRReed/JR-AutoRAG/pull/150)).
- Dead modules removed, and dependency and CI updates.

### Not fixed in this release

- Retention periods and operator review are recorded in the policy and not enforced ([#173](https://github.com/JonathanRReed/JR-AutoRAG/issues/173)).
- Query audit entries do not name the documents behind a graph community summary ([#188](https://github.com/JonathanRReed/JR-AutoRAG/issues/188)).
- Documents stored by 0.1.0 with phrases already replaced by `[FILTERED]` are not rescreened ([#191](https://github.com/JonathanRReed/JR-AutoRAG/issues/191)).
- Smaller items from the release review, such as the API reporting version 3.0.0 ([#190](https://github.com/JonathanRReed/JR-AutoRAG/issues/190)).
- The limits of the detector and of redaction, listed in `SECURITY.md`.

### Maintenance

- Dependabot now uses the `uv` and `bun` updaters ([#172](https://github.com/JonathanRReed/JR-AutoRAG/pull/172), `c5d5d1f`). The npm updater failed every week because the repo has `bun.lock`, and the pip updater never touched `uv.lock`. The pinned Bun runtime is excluded because its four pins move together ([#179](https://github.com/JonathanRReed/JR-AutoRAG/pull/179), `e306baf`).
- Dependency updates: [#163](https://github.com/JonathanRReed/JR-AutoRAG/pull/163), [#165](https://github.com/JonathanRReed/JR-AutoRAG/pull/165), [#175](https://github.com/JonathanRReed/JR-AutoRAG/pull/175), [#181](https://github.com/JonathanRReed/JR-AutoRAG/pull/181).

## 2026-04-19

- Merged PR #20, [codex: Reconcile JR-AutoRAG dependency CI stack](https://github.com/JonathanRReed/JR-AutoRAG/pull/20), commit [63f95f3](https://github.com/JonathanRReed/JR-AutoRAG/commit/63f95f3925a982da648189901aeccc32bb69b66a).
