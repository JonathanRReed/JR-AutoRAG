export type ProviderConfig = {
    name: string;
    base_url: string;
    planner_model?: string;
    gatherer_model?: string;
    generator_model?: string;
    api_key?: string;
};

export type ApiClientSettings = {
    baseUrl: string;
    apiKey?: string;
};

export type ProviderProfile = {
    name: string;
    provider: ProviderConfig;
};

export type DeploymentProfile = "local_only" | "client_safe" | "hybrid" | "cloud_accelerated";
export type BackendMode = "local" | "hybrid" | "cloud";
export type CapabilityClass = "low" | "medium" | "high";
export type SubsystemType =
    | "document_parser"
    | "ocr"
    | "embedding"
    | "reranker"
    | "vector_store"
    | "sparse_index"
    | "graph_store"
    | "llm"
    | "memory"
    | "eval"
    | "telemetry";

export type BackendCapabilities = {
    mode: BackendMode;
    requires_network: boolean;
    supports_batching: boolean;
    supports_streaming: boolean;
    supports_multimodal: boolean;
    estimated_latency_class: CapabilityClass;
    estimated_memory_class: CapabilityClass;
};

export type SubsystemBackendConfig = {
    subsystem: SubsystemType;
    backend_id: string;
    label: string;
    enabled: boolean;
    capabilities: BackendCapabilities;
    settings: Record<string, string | number | boolean>;
};

export type FallbackConfig = {
    enabled: boolean;
    order: string[];
    on_failure: "error" | "fallback";
};

export type OCRPolicy = "off" | "auto" | "vision_model" | "dedicated_ocr" | "hybrid";

export type OCRSettings = {
    policy: OCRPolicy;
    /** Missing when the API is older than this setting. */
    scan_reader?: "tesseract" | "darkline";
    extractable_text_threshold: number;
    min_characters: number;
    allow_cloud_fallback: boolean;
    preferred_backends: string[];
    dual_merge_strategy: "highest_confidence" | "prefer_text_parser";
};

export type IngestSettings = {
    ocr: OCRSettings;
    parsing_stack: string[];
    attach_processing_trace: boolean;
};

export type RetrievalDefaults = {
    hybrid: boolean;
    dense_k: number;
    sparse_k: number;
    dense_weight?: number;
    sparse_weight?: number;
    rerank_pool: number;
    top_n: number;
    compression: boolean;
    target_tokens: number;
    raptor: boolean;
    graph: boolean;
    coverage_target: number;
    max_context_tokens: number;
    // New hybrid retrieval options
    chunking_strategy: "fixed" | "semantic" | "recursive";
    embedding_model: string;
    reranker_model: string;
    use_reranking: boolean;
    use_colbert?: boolean;
    colbert_model?: string;
    colbert_top_k?: number;
    chunk_size: number;
    chunk_overlap: number;
    planner_mode: "simple" | "smart";
    flare_generation?: boolean;
    enforce_evidence_contract?: boolean;
    multi_resolution?: boolean;
    recency_weight?: number;
    recency_half_life_days?: number;
    title_boost?: number;
    heading_boost?: number;
    proximity_weight?: number;
    diversity?: number;
    use_hyde?: boolean;
    abstain_when_unverified?: boolean;
    self_rag_critic?: boolean;
    // v2 Binary Quantization settings
    retrieval_mode?: "float32" | "binary";
    bq_enabled?: boolean;
    bq_normalize?: boolean;
    bq_rule?: string;
    bq_two_stage?: boolean;
    bq_stage1_candidates?: number;
    bq_fallback_enabled?: boolean;
    bq_fallback_threshold?: number;
    milvus_host?: string;
    milvus_port?: number;
    milvus_collection?: string;
    milvus_index_type?: "BIN_FLAT" | "BIN_IVF_FLAT";
    milvus_metric?: "HAMMING" | string;
    milvus_nlist?: number;
    milvus_nprobe?: number;
    langextract_enabled?: boolean;
    langextract_profile_default?: string;
    langextract_model_source?: "planner" | "gatherer" | "generator";
    langextract_timeout_sec?: number;
    langextract_max_chars?: number;
    langextract_max_synthetic_facts?: number;
    preset_id?: string;
    // Pass 2 frontier retrieval and safety controls
    fusion_mode?: "rrf" | "cc_dbsf";
    bq_hybrid_shortlist?: boolean;
    thinking_outline_mode?: "off" | "async" | "sync";
    datamark_unverified_evidence?: boolean;
    corpus_poisoning_guard?: "off" | "flag" | "dedupe_cluster";
};

// 3.0: Stage budget configuration
export type StageBudgets = {
    planner_timeout_ms: number;
    gatherer_timeout_ms: number;
    rerank_timeout_ms: number;
    compression_timeout_ms: number;
    generation_timeout_ms: number;
    verification_timeout_ms: number;
    total_timeout_ms: number;
    retrieval_token_budget: number;
    rerank_pool_budget: number;
    compression_token_budget: number;
    answer_token_budget: number;
};

// 3.0: Query mode types
export type QueryMode = "grounded" | "open_domain";

// api/app/schemas/config.py ClientDataPolicy. The console edits only
// pii_redaction_required and show_original_pages and sends the rest back as it came.
export type ClientDataPolicy = {
    pii_redaction_required: boolean;
    show_original_pages?: boolean | null;
    [field: string]: unknown;
};

// GET /config/policy `pii_redaction`: what is running, which can differ from
// the saved setting because AUTORAG_PII_REDACT can turn redaction on.
export type PIIRedactionState = {
    required: boolean;
    env_enabled: boolean;
    active: boolean;
    reason: string;
};

// GET /config/policy `original_pages`: whether the server serves original PDF
// pages and why (setting, API keys, or AUTORAG_PII_REDACT).
export type OriginalPagesState = {
    allowed: boolean;
    setting: boolean | null;
    auth_required: boolean;
    forced_off: boolean;
    reason: string;
};

export type AppConfig = {
    profile: string;
    deployment_profile: DeploymentProfile;
    data_policy?: ClientDataPolicy;
    provider?: ProviderConfig;
    provider_profiles: ProviderProfile[];
    retrieval: RetrievalDefaults;
    ingest: IngestSettings;
    backends: Record<string, SubsystemBackendConfig>;
    fallbacks: Record<string, FallbackConfig>;
    // 3.0: Query mode and stage budgets
    query_mode?: QueryMode;
    stage_budgets?: StageBudgets;
};

export type SecurityCheckStatus = "pass" | "warn" | "fail";
export type SecurityPostureLevel = "local_only" | "client_ready" | "needs_attention" | "unsafe";

export type SecurityPostureCheck = {
    id: string;
    status: SecurityCheckStatus;
    message: string;
    detail?: string | null;
    remediation?: string | null;
};

export type SecurityPostureResponse = {
    level: SecurityPostureLevel;
    summary: string;
    settings: {
        auth_enabled: boolean;
        api_keys_configured: boolean;
        exposed_mode: boolean;
        rate_limit_enabled: boolean;
        allowed_origin_count: number;
        wildcard_cors: boolean;
        docs_public: boolean;
        pii_redaction_required?: boolean | null;
        pii_redaction_active?: boolean | null;
        original_pages_allowed?: boolean | null;
    };
    checks: SecurityPostureCheck[];
    recommendations: string[];
};

export type InstallReportStatus = "ready" | "warn" | "blocked";

export type InstallReportResponse = {
    schema_version: "install_report_v1";
    generated_at: string;
    product: string;
    status: InstallReportStatus;
    summary: string;
    readiness: {
        ready: boolean;
        level: "ready" | "degraded" | "not_ready";
        checks: Record<string, {
            status: "ok" | "warn" | "fail";
            message?: string | null;
            details: Record<string, unknown>;
        }>;
    };
    security: SecurityPostureResponse;
    policy: Record<string, unknown>;
    corpus: {
        document_count: number;
        chunk_count: number;
        fingerprint?: string | null;
        parser_counts: Record<string, number>;
        low_confidence_documents: number;
        processing_errors: number;
    };
    evaluations: Record<string, unknown>[];
    artifacts: Record<string, unknown>;
    evidence: {
        id: string;
        title: string;
        status: "present" | "missing" | "warn";
        detail: string;
        endpoint?: string | null;
        artifact_path?: string | null;
        sha256?: string | null;
    }[];
    actions: {
        id: string;
        title: string;
        priority: "high" | "medium" | "low";
        detail: string;
        command?: string | null;
        endpoint?: string | null;
    }[];
    redaction: Record<string, string>;
};

export type ModelState = "installed" | "missing" | "needs_extra" | "unavailable" | "unknown" | "error";

export type ModelStatus = {
    embedding: ModelState;
    reranker: ModelState;
    embedding_message?: string;
    reranker_message?: string;
    deployment_profile?: DeploymentProfile;
    local_only_ready?: boolean;
};

// Server-owned. Absent on APIs older than document trust.
export type TrustLevel = "verified" | "unverified";

export type DocumentOut = {
    id: string;
    title: string;
    text: string;
    metadata: Record<string, string>;
    trust_level?: TrustLevel;
    content_sha256?: string;
    citation_version?: string;
    created_at?: string;
    chunk_count?: number | null;
    processing_status?: string;
    processing_error?: string;
};

export type ParsedBlock = {
    type: string;
    text: string;
    page?: number | null;
    heading_level?: number | null;
    confidence: number;
    metadata: Record<string, unknown>;
};

export type ParsedPage = {
    number: number;
    text: string;
    confidence: number;
    metadata: Record<string, unknown>;
    blocks: ParsedBlock[];
};

export type DocumentPreview = {
    document_id: string;
    title: string;
    parser_provider: string;
    parser_engine: string;
    confidence: number;
    used_ocr: boolean;
    page_count: number;
    block_count: number;
    warnings: string[];
    blocks: ParsedBlock[];
    pages: ParsedPage[];
};

export type EvalMetricResult = {
    name: string;
    value: number;
    provider: string;
    direction: string;
    details: Record<string, unknown>;
};

export type ExperimentConfig = {
    name: string;
    description?: string;
    parser?: string[];
    chunker?: string[];
    embedding?: string[];
    dense_weight?: number[];
    sparse_weight?: number[];
    reranker?: boolean[];
    graph?: boolean[];
    raptor?: boolean[];
    ocr_policy?: string[];
    questions?: string[];
};

export type SearchExample = { expected_answer_points?: string[]; question: string; document_id: string; validation: boolean };

export type RankingTrial = {
    ranking: { fusion_mode: "rrf" | "cc_dbsf"; dense_weight: number; sparse_weight: number };
    tuning_ranks: (number | null)[];
    validation_ranks: (number | null)[];
    duration_ms: number;
};

export type ExperimentRun = {
    trials?: RankingTrial[];
    eligible?: boolean;
    finalist?: number | null;
    rolled_back_at?: string | null;
    id: string;
    config: ExperimentConfig;
    status: string;
    created_at: string;
    completed_at?: string | null;
    metrics: EvalMetricResult[];
    winning_preset?: string | null;
    config_snapshot: Record<string, unknown>;
    traces: string[];
    promoted_at?: string | null;
};

export type EvalRunSummary = {
    run_id: string;
    golden_set_name: string;
    timestamp: string;
    retrieval_metrics: {
        recall_at_k: number;
        mrr: number;
        ndcg: number;
        citation_coverage: number;
    };
    answer_metrics: {
        faithfulness: number;
        completeness: number;
        refusal_accuracy: number;
        coherence: number;
    };
    duration_ms: number;
    audit?: Record<string, unknown>;
    report_path?: string;
    report_sha256?: string;
};

export type QualityRecommendation = {
    id: string;
    title: string;
    priority: "high" | "medium" | "low" | string;
    detail: string;
    action: string;
};

export type QualityRecommendations = {
    deployment_profile: DeploymentProfile;
    document_count: number;
    parser_counts: Record<string, number>;
    low_confidence_documents: number;
    processing_errors: number;
    active_features: Record<string, boolean>;
    recommendations: QualityRecommendation[];
};

export type IngestResponse = {
    document_id: string;
    title: string;
    chunk_count: number;
};

// A file the server reads in the background. An API before 0.3.3 answers an upload with IngestResponse instead.
export type UploadStatus = {
    upload_id: string;
    title: string;
    status: "reading" | "stored" | "failed";
    document_id?: string | null;
    chunk_count?: number | null;
    error?: string | null;
};

// One user-initiated multi-file upload. It captures the applied connection once,
// when the user picks the files. Every upload request and ready-poll in the batch
// uses that scope, nothing is sent once it has been replaced, and `isCurrent`
// lets the caller stop the rest of the batch without inspecting errors.
export type UploadBatch = Readonly<{
    isCurrent: () => boolean;
    // `reading` is called while the server reads the file, with the whole minutes so far.
    upload: (file: File, reading?: (minutes: number) => void) => Promise<IngestResponse>;
    waitUntilReady: (upload: IngestResponse, label?: string) => Promise<void>;
}>;

export type ChunkOut = {
    id: string;
    title: string;
    snippet: string;
    score: number;
    trust_level?: TrustLevel;
};

// A retrieved document that source screening withheld from the answer or kept
// and flagged. `matched_spans` is document text and may be attacker-written:
// render it as plain text only.
export type ScreenedSource = {
    document_id: string;
    title: string;
    trust_level: TrustLevel;
    reason: string;
    detector: string;
    matched_spans: string[];
    content_sha256?: string | null;
};

export type ConfidenceCap = "hallucination_check" | "hallucination_check_error" | "evidence_contract" | "no_generator";

export type PipelineStep = {
    name: string;
    duration_ms: number;
    details: Record<string, unknown>;
    status: string;
    started_at?: string;
    completed_at?: string;
};

// 3.0: Grounding info for answers
export type GroundingInfo = {
    grounded: boolean;
    docs_used: number;
    citations_kept: number;
    chunks_dropped: number;
    mode?: QueryMode;
    no_evidence_response?: {
        found_evidence: boolean;
        message: string;
        suggested_actions: Array<{
            label: string;
            description: string;
            action_type: string;
        }>;
    };
};

// 3.0: Cache event for tracing
export type CacheEvent = {
    hit: boolean;
    key: string;
    reason?: string; // "not_found" | "expired" | "version_mismatch"
    corpus_version: string;
    retrieval_mode: number;
    preset_id: string;
};

export type DocumentSpanResponse = {
    document_id: string;
    title: string;
    start_char: number;
    end_char: number;
    window_start: number;
    window_end: number;
    before: string;
    text: string;
    after: string;
    total_length: number;
    trust_level?: TrustLevel;
    pii_redacted?: boolean;
};

export type ConflictPair = {
    claim_a: string;
    claim_b: string;
    chunk_id_a?: string;
    chunk_id_b?: string;
    doc_id_a?: string;
    doc_id_b?: string;
    title_a?: string;
    title_b?: string;
    trust_level_a?: TrustLevel;
    trust_level_b?: TrustLevel;
    conflict_type: string;
};

export type ClaimVerification = {
    semantic_verdict?: "supported" | "insufficient" | "contradicted" | "conflicting" | null;
    claim: string;
    status: "supported" | "unsupported" | "invalid_citation";
    cited_source_ids: string[];
    cited_doc_ids?: string[];
    term_overlap?: number;
    numeric_consistent?: boolean;
    polarity_consistent?: boolean;
    has_citation?: boolean;
};

export type WatcherRootSummary = {
    id?: string;
    path: string;
    resolved_path?: string | null;
    directory?: string;
    status?: "ok" | "unavailable" | "pending" | string;
    active?: boolean;
    enabled?: boolean;
    tracked_files?: number;
    file_count?: number;
    pending_stable_files?: number;
    dead_letter_count?: number;
    last_warning?: string | null;
    last_scan_at?: string | null;
    last_scan?: string | null;
};

export type WatcherDeadLetterFile = {
    root?: string;
    relative_path?: string;
    path?: string;
    last_error?: string;
    error?: string;
    reason?: string;
    last_failed_at?: string;
    failed_at?: string;
    attempts?: number;
};

export type WatcherConfigUpdatePayload = {
    interval_seconds?: number;
    stability_seconds?: number;
    recursive?: boolean;
    max_file_bytes?: number;
};

export type WatcherStatusPayload = {
    enabled: boolean;
    running: boolean;
    healthy: boolean;
    watch_dirs: string[];
    interval_seconds?: number;
    stability_seconds?: number;
    recursive?: boolean;
    max_file_bytes?: number;
    tracked_files: number;
    pending_stable_files: number;
    dead_letter_count: number;
    dead_letter_files?: Array<string | WatcherDeadLetterFile>;
    last_scan_at?: string | null;
    last_scan_summary?: Record<string, unknown> | null;
    warnings?: string[];
    roots?: WatcherRootSummary[];
};

export type MonitoringSnapshot = {
    timestamp?: string;
    status?: string;
    readiness?: Record<string, unknown>;
    corpus_health?: {
        overall_status?: string;
        status?: string;
        summary?: string;
        stats?: {
            document_count?: number;
            chunk_count?: number;
            avg_chunk_size?: number;
            embedding_status?: string;
            index_status?: string;
            duplicate_chunks?: number;
            failed_count?: number;
        };
    };
    watchers?: WatcherStatusPayload;
    artifacts?: {
        graph_rag?: Record<string, unknown>;
        raptor?: Record<string, unknown>;
        graph_rag_status?: string;
        raptor_status?: string;
        graph_build_progress?: number;
        raptor_build_progress?: number;
        graph_version?: string;
        raptor_version?: string;
        corpus_version?: string;
    };
    trigger?: string;
};

export type QueryResponse = {
    answer: string;
    not_ready?: { ready: boolean; step?: "words" | "meaning"; done?: number; total?: number; percent?: number } | null;
    chunks: ChunkOut[];
    sources?: Array<{
        id: string;
        document_id?: string;
        chunk_id?: string;
        title: string;
        snippet_preview?: string;
        citation_number?: number;
        score?: number;
        trust_level?: TrustLevel;
        start_char?: number;
        end_char?: number;
    }>;
    trace_id: string;
    metrics: Record<string, number | string | boolean>;
    steps: PipelineStep[];
    confidence?: {
        overall: number;
        // False when nobody measured how often this model is right at that score.
        measured?: boolean;
        factors?: {
            retrieval?: number;
            generation?: number;
            citation?: number;
        };
        // null means the check did not run.
        hallucination_pass?: boolean | null;
        evidence_contract_pass?: boolean | null;
        // Checks that lowered `overall` below `uncapped`.
        capped_by?: Array<ConfidenceCap | string>;
        uncapped?: number;
        // Present when no model produced the answer.
        reason?: string;
    };
    withheld_sources?: ScreenedSource[];
    flagged_sources?: ScreenedSource[];
    // Sent back with this answer in history. Null when screening changed during the request.
    screening_proof?: string | null;
    // Indexes into the request's history of the answers the server could not verify and did not send.
    history_turns_withheld?: number[];
    // False when the request carried earlier turns and no model call received them. Null without history.
    history_sent?: boolean | null;
    // Why, when history_sent is false.
    history_not_sent_reason?: HistoryNotSentReason | null;
    trace_bundle_available?: boolean;
    needs_clarification?: boolean;
    // 3.0: New grounding and cache fields
    grounding?: GroundingInfo;
    from_cache?: boolean;
    cache_event?: CacheEvent;
    conflicts?: ConflictPair[];
    claim_verifications?: ClaimVerification[];
};

export type TraceOut = {
    id: string;
    prompt: string;
    answer: string;
    metrics: Record<string, number | string>;
    steps: PipelineStep[];
};

export type CacheStats = {
    embeddings?: { hits: number; misses: number; size: number };
    queries?: { hits: number; misses: number; size: number };
};

export type ProviderKind = "ollama" | "ollama_cloud" | "lmstudio" | "openai" | "openrouter";

export type LocalProviderInfo = {
    kind: ProviderKind;
    name: string;
    base_url: string;
    models: string[];
    running: string[];
    version?: string;
    status?: string;
    error_message?: string;
};

export type RoleSelection = {
    planner: string;
    gatherer: string;
    generator: string;
};

export type OpenRouterStatus = {
    available: boolean;
    api_key_configured: boolean;
    default_model: string;
    error_message?: string;
};

export type OpenRouterModel = {
    id: string;
    name: string;
    context_length?: number;
    pricing?: Record<string, unknown>;
};

export type RAGFuzzStatus = {
    status: string;
    ragfuzz_enabled: boolean;
    corpus_size: number;
    providers_available: string[];
    version: string;
};

// One saved chat turn. An answer keeps the screening_proof it came with; the
// server sends it to the model again only if the proof still verifies.
// not_sent marks an answer the server reported it did not send.
// history_not_sent marks an answer given without the earlier turns, with the reason.
// not_searched marks the notice of an index that was being rebuilt. The server never sends it to the model.
export type ChatTurn = {
    role: string;
    content: string;
    screening_proof?: string | null;
    not_sent?: boolean;
    history_not_sent?: HistoryNotSentReason;
    not_searched?: boolean;
};

export type HistoryNotSentReason = "flare_generation" | "screening" | "no_generation_call";

export type ChatQueryFailure = {
    question: string;
    error: string;
};

export type ChatSession = {
    id: string;
    title: string;
    history: ChatTurn[];
    queryResult: QueryResponse | null;
    createdAt: string;
    lastFailure?: ChatQueryFailure | null;
};

export type OnboardingSampleDocument = {
    title: string;
    tags: string[];
    demo_question: string;
};

export type OnboardingExampleQuery = {
    query: string;
    category: string;
    expected_docs: string[];
};

export type OnboardingState = {
    flow: {
        steps: Array<{
            id: string;
            title: string;
            description: string;
            action: string;
            completed: boolean;
        }>;
        current_step: number;
        progress: number;
        is_complete: boolean;
    };
    demo_mode: boolean;
    demo_seeded: boolean;
    document_count: number;
    demo_document_count: number;
    sample_documents: OnboardingSampleDocument[];
    example_queries: OnboardingExampleQuery[];
};

export type DemoSeedResponse = {
    seeded: Array<{ id: string; title: string }>;
    skipped: Array<{ id: string; title: string }>;
    document_count: number;
    example_queries: OnboardingExampleQuery[];
    demo_mode: boolean;
};

export type PresetLevel = "turbo" | "fast" | "balanced" | "thorough" | "ultra_accurate";

export type PresetInfo = {
    level: PresetLevel;
    name: string;
    description: string;
    features: string[];
};

export const PRESET_DEFINITIONS: PresetInfo[] = [
    {
        level: "turbo",
        name: "Turbo",
        description: "Fastest responses",
        features: ["Basic retrieval", "No reranking"],
    },
    {
        level: "fast",
        name: "Fast",
        description: "Fast with reranking",
        features: ["Reranking"],
    },
    {
        level: "balanced",
        name: "Balanced",
        description: "Speed and accuracy",
        features: ["Reranking", "Multi-resolution"],
    },
    {
        level: "thorough",
        name: "Thorough",
        description: "Slower answers with extra evidence checks",
        features: ["FLARE", "RAPTOR", "Iterative"],
    },
    {
        level: "ultra_accurate",
        name: "Ultra Accurate",
        description: "Maximum accuracy",
        features: ["Full verification stack", "Evidence contract", "GraphRAG"],
    },
];
