from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from ..core import retention
from ..core.secrets_vault import rollback_key_changes
from ..core.audit import AuditAction
from ..core.auth import get_auth
from ..core.darkline import scan_reader_installed
from ..core.document_acl import get_acl_enforcer, resolve_acl_defaults
from .. import model_store
from ..core.document_view import search_masking
from ..core.local_first import current_original_pages_state
from ..embedding_profiles import EMBEDDING_PROFILES
from ..core.providers import ProviderError, discover_models
from ..schemas.config import (
    RETRIEVAL_PRESETS,
    AppConfig,
    ModelDownloadRequest,
    ModelStatusRequest,
    ModelStatusResponse,
    ProviderConfig,
    RetrievalDefaults,
    SavedProviderKey,
)
from ..services import ServiceContainer, get_container
from .settings_write import settings_write
from . import audit_trail

router = APIRouter()


def _model_revision(model_id: str) -> dict[str, str]:
    profile = EMBEDDING_PROFILES.get(model_id)
    return {"revision": profile.revision} if profile else {}


def _check_model_cached(model_id: str) -> tuple[str, str | None]:
    light = model_store.LIGHT_MODELS.get(model_id)
    if light is not None:
        if not model_store._runtime_available():
            return "unavailable", model_store.NEEDS_RUNTIME
        if model_store.installed(model_id):
            return "installed", None
        return "missing", f"Not on this computer. The download is {light.size / 1e6:.0f} MB."
    if importlib.util.find_spec("sentence_transformers") is None:
        return "needs_extra", model_store.NEEDS_EXTRA
    try:
        from huggingface_hub import scan_cache_dir, snapshot_download
    except Exception as exc:
        return "unknown", f"Cache check unavailable: {exc}"
    try:
        snapshot_download(repo_id=model_id, local_files_only=True, **_model_revision(model_id))
        return "installed", None
    except Exception as exc:
        if model_id in EMBEDDING_PROFILES:
            return "missing", str(exc)
        try:
            cache_info = scan_cache_dir()
            if any(repo.repo_id == model_id for repo in cache_info.repos):
                return "installed", None
        except Exception:
            pass
        return "missing", str(exc)


def _download_model(model_id: str) -> None:
    if model_id in model_store.LIGHT_MODELS:
        try:
            model_store.fetch(model_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return
    if importlib.util.find_spec("sentence_transformers") is None:
        raise HTTPException(status_code=409, detail=model_store.NEEDS_EXTRA)
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Download unavailable: {exc}") from exc
    try:
        snapshot_download(repo_id=model_id, local_files_only=False, **_model_revision(model_id))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Download failed: {exc}") from exc


def _delete_model_cache(model_id: str) -> None:
    if model_id in model_store.LIGHT_MODELS:
        model_store.remove(model_id)
        return
    try:
        from huggingface_hub import constants
        from huggingface_hub.file_download import repo_folder_name
        from huggingface_hub.utils import validate_repo_id
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Delete unavailable: {exc}") from exc
    try:
        # The model's own folder, whole or half downloaded. Two names of one model can share a revision,
        # so deleting by revision could take the other one.
        validate_repo_id(model_id)
        folder = Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=model_id, repo_type="model")
        if folder.exists():
            shutil.rmtree(folder)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Delete failed: {exc}") from exc


def _resolve_managed_model(payload: ModelDownloadRequest, container: ServiceContainer) -> str:
    kind = payload.kind.lower().strip()
    if kind not in {"embedding", "reranker"}:
        raise HTTPException(status_code=400, detail="kind must be 'embedding' or 'reranker'")

    model = payload.model.strip()
    if not model:
        raise HTTPException(status_code=400, detail="model is required")

    cfg = container.config_store.read()
    expected_model = (
        cfg.retrieval.embedding_model
        if kind == "embedding"
        else cfg.retrieval.reranker_model
    )
    # The light models are a fixed, pinned list, and one must be here before it can be chosen.
    if model != expected_model and model not in model_store.LIGHT_MODELS:
        raise HTTPException(
            status_code=403,
            detail=f"{kind} model management is limited to the configured model",
        )
    return model


@router.get("", response_model=AppConfig)
def read_config(container: ServiceContainer = Depends(get_container)):
    return container.config_store.read()


def _save_settings(container: ServiceContainer, cfg: AppConfig) -> AppConfig:
    with rollback_key_changes():
        sanitized = container.prepare_config_for_storage(cfg)
        return container.apply_config(sanitized, persist=lambda: container.config_store.write(sanitized))


def _keep_what_is_left_out(cfg: AppConfig, before: AppConfig) -> None:
    """A client that doesn't know the setting for original pages leaves it out. That must not
    turn pages back on; only an explicit null means "not chosen"."""
    if "data_policy" not in cfg.model_fields_set or "show_original_pages" not in cfg.data_policy.model_fields_set:
        cfg.data_policy.show_original_pages = before.data_policy.show_original_pages


def _reads_other_texts(cfg: AppConfig, container: ServiceContainer) -> bool:
    config = getattr(getattr(container, "retrieval_engine", None), "_config", None)
    if not isinstance(getattr(config, "masking", None), str):
        return False
    asked = cfg.model_copy(deep=True)
    _keep_what_is_left_out(asked, container.config_store.read())
    return search_masking(asked) != config.masking


@router.put("", response_model=AppConfig)
def update_config(
    cfg: AppConfig,
    request: Request,
    container: ServiceContainer = Depends(get_container),
    active_profile: str | None = Query(default=None, description="Optional provider profile to activate"),
):
    with settings_write(container, lambda: _reads_other_texts(cfg, container)):
        try:
            before = container.config_store.read()
            _keep_what_is_left_out(cfg, before)
            if active_profile and cfg.provider_profiles:
                profile = next((p for p in cfg.provider_profiles if p.name == active_profile), None)
                if not profile:
                    raise HTTPException(status_code=404, detail=f"Profile '{active_profile}' not found")
                cfg.provider = profile.provider
                cfg = AppConfig.model_validate(cfg.model_dump())
            stored = _save_settings(container, cfg)
        except Exception as e:
            audit_trail.record_config_failure(request, "put_config", e)
            raise HTTPException(status_code=400, detail=str(e)) from e
    audit_trail.record(
        request, AuditAction.CONFIG_CHANGE, audit_trail.config_change_details(before, stored, "put_config")
    )
    return stored


@router.get("/provider-keys", response_model=list[SavedProviderKey])
def list_provider_keys(container: ServiceContainer = Depends(get_container)):
    return container.provider_keys()


@router.delete("/provider-keys/{name}", response_model=list[SavedProviderKey])
def remove_provider_key(name: str, request: Request, container: ServiceContainer = Depends(get_container)):
    """Delete a saved provider key. A key in an environment variable is the owner's to remove."""
    with settings_write(container):
        try:
            with rollback_key_changes():
                removed = container.remove_provider_key(name)
        except Exception as e:
            audit_trail.record_config_failure(request, "remove_provider_key", e)
            raise HTTPException(status_code=500, detail=f"The key could not be removed: {e}") from e
    if not removed:
        raise HTTPException(status_code=404, detail="No saved key with that name")
    audit_trail.record(request, AuditAction.CONFIG_CHANGE, {"source": "remove_provider_key", "key_name": name})
    return container.provider_keys()


@router.post("/models", response_model=list[str])
async def list_models(
    payload: ProviderConfig,
    container: ServiceContainer = Depends(get_container),
):
    try:
        cfg = container.config_store.read()
        models = await discover_models(payload, deployment_profile=cfg.deployment_profile)
        return models
    except ProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/models/status", response_model=ModelStatusResponse)
def model_status(payload: ModelStatusRequest, container: ServiceContainer = Depends(get_container)):
    embedding_status = "unknown"
    reranker_status = "unknown"
    embedding_message = None
    reranker_message = None
    cfg = container.config_store.read()

    if payload.embedding_model:
        embedding_status, embedding_message = _check_model_cached(payload.embedding_model)
    if payload.reranker_model:
        reranker_status, reranker_message = _check_model_cached(payload.reranker_model)

    return ModelStatusResponse(
        embedding=embedding_status,
        reranker=reranker_status,
        embedding_message=embedding_message,
        reranker_message=reranker_message,
        deployment_profile=cfg.deployment_profile,
        local_only_ready=cfg.deployment_profile != "local_only"
        or (
            cfg.provider is None
            or str(cfg.provider.base_url).startswith(("http://localhost", "http://127.0.0.1", "http://0.0.0.0"))
        ),
    )


@router.get("/scan-reader")
def scan_reader() -> dict[str, bool]:
    """Say whether darkline and its models for scanned pages are on this computer."""
    return {"installed": scan_reader_installed()}


@router.get("/policy")
def local_first_policy(container: ServiceContainer = Depends(get_container)):
    # Redaction state comes from the orchestrator, which is what answers
    # queries, not from the registry, which a failed update can leave ahead.
    pii_redaction = container.orchestrator.pii_redaction_state()
    return container.local_first.describe(
        pii_redaction=pii_redaction,
        original_pages=current_original_pages_state(container),
        retention=retention.status(container),
    )


@router.get("/recommendations")
def quality_recommendations(
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    cfg = container.config_store.read()
    docs = container.document_store.list()
    auth_enabled = get_auth().require_auth()
    scopes = getattr(request.state, "scopes", [])
    if auth_enabled and "admin" not in scopes:
        default_public, _ = resolve_acl_defaults(auth_enabled)
        enforcer = get_acl_enforcer(default_public=default_public)
        user_id = getattr(request.state, "user_id", None)
        docs = [
            doc
            for doc in docs
            if enforcer.check_access(doc.id, user_id, "read")[0]
        ]
    parser_counts: dict[str, int] = {}
    low_confidence = 0
    processing_errors = 0
    for doc in docs:
        parser = doc.metadata.get("parser_provider", "native")
        parser_counts[parser] = parser_counts.get(parser, 0) + 1
        try:
            confidence = float(doc.metadata.get("parser_confidence", "1") or 1)
        except ValueError:
            confidence = 1.0
        if confidence < 0.7:
            low_confidence += 1
        if doc.metadata.get("processing_status") == "error":
            processing_errors += 1

    retrieval = cfg.retrieval
    recommendations: list[dict[str, object]] = []
    if not docs:
        recommendations.append({
            "id": "ingest-corpus",
            "title": "Ingest a mixed benchmark corpus",
            "priority": "high",
            "detail": "Add PDFs, DOCX files, Markdown, and scanned material before promoting retrieval presets.",
            "action": "documents",
        })
    if parser_counts.get("docling", 0) == 0:
        recommendations.append({
            "id": "enable-docling",
            "title": "Install Docling for structured parsing",
            "priority": "high",
            "detail": (
                "The parser adapter is ready and will prefer Docling when the package is installed locally. "
                f"Install it with: {model_store.EXTRA_COMMAND}"
            ),
            "action": "parser",
        })
    if low_confidence:
        recommendations.append({
            "id": "review-low-confidence",
            "title": "Review low-confidence extractions",
            "priority": "medium",
            "detail": f"{low_confidence} document(s) have parser confidence below 0.70.",
            "action": "preview",
        })
    if not getattr(retrieval, "use_reranking", False):
        recommendations.append({
            "id": "enable-reranker",
            "title": "Enable reranking for expert answers",
            "priority": "medium",
            "detail": "Reranking usually improves context precision when enough local compute is available.",
            "action": "config",
        })
    if not getattr(retrieval, "enforce_evidence_contract", False):
        recommendations.append({
            "id": "evidence-contract",
            "title": "Turn on evidence contract checks",
            "priority": "medium",
            "detail": "Evidence contracts make answer generation stricter and easier to audit.",
            "action": "config",
        })
    if processing_errors:
        recommendations.append({
            "id": "processing-errors",
            "title": "Fix ingestion errors",
            "priority": "high",
            "detail": f"{processing_errors} document(s) failed background indexing.",
            "action": "documents",
        })

    return {
        "deployment_profile": cfg.deployment_profile,
        "document_count": len(docs),
        "parser_counts": parser_counts,
        "low_confidence_documents": low_confidence,
        "processing_errors": processing_errors,
        "active_features": {
            "reranking": getattr(retrieval, "use_reranking", False),
            "graph": getattr(retrieval, "graph", False),
            "raptor": getattr(retrieval, "raptor", False),
            "evidence_contract": getattr(retrieval, "enforce_evidence_contract", False),
            "local_only": cfg.deployment_profile.value == "local_only",
        },
        "recommendations": recommendations,
    }


@router.post("/models/download")
def download_model(
    payload: ModelDownloadRequest,
    container: ServiceContainer = Depends(get_container),
):
    model = _resolve_managed_model(payload, container)
    _download_model(model)
    # Search has been using keywords only. Load the new model and add the vectors.
    container.retrieval_engine.start_loading(
        retry=True, on_index_changed=container.orchestrator.sync_derived_from_retriever)
    return {"status": "ok", "model": model}


@router.post("/models/delete")
def delete_model(
    payload: ModelDownloadRequest,
    container: ServiceContainer = Depends(get_container),
):
    model = _resolve_managed_model(payload, container)
    _delete_model_cache(model)
    return {"status": "ok", "model": model}


@router.get("/presets", response_model=dict[str, RetrievalDefaults])
def list_presets():
    """List available retrieval presets (turbo, fast, balanced, thorough, ultra_accurate)."""
    return RETRIEVAL_PRESETS


@router.get("/presets/active")
def get_active_preset(container: ServiceContainer = Depends(get_container)):
    """Determine which preset the current config most closely matches."""
    cfg = container.config_store.read()
    current = cfg.retrieval

    best_match = "balanced"
    best_score = 0

    for name, preset in RETRIEVAL_PRESETS.items():
        score = 0
        if current.dense_k == preset.dense_k:
            score += 2
        elif abs(current.dense_k - preset.dense_k) <= 2:
            score += 1
        if current.use_reranking == preset.use_reranking:
            score += 1
        if current.raptor == preset.raptor:
            score += 1
        if current.graph == preset.graph:
            score += 1
        if current.flare_generation == preset.flare_generation:
            score += 1
        if current.enforce_evidence_contract == preset.enforce_evidence_contract:
            score += 1

        if score > best_score:
            best_score = score
            best_match = name

    return {
        "level": best_match,
        "features": {
            "reranking": current.use_reranking,
            "raptor": current.raptor,
            "graph": current.graph,
            "flare": current.flare_generation,
            "evidence_contract": current.enforce_evidence_contract,
        }
    }


@router.post("/presets/{preset_name}", response_model=AppConfig)
def apply_preset(
    preset_name: str,
    request: Request,
    container: ServiceContainer = Depends(get_container),
):
    """Apply a retrieval preset to the current configuration."""
    preset_name_lower = preset_name.lower()
    if preset_name_lower not in RETRIEVAL_PRESETS:
        raise HTTPException(
            status_code=404,
            detail=f"Preset '{preset_name}' not found. Available: {list(RETRIEVAL_PRESETS.keys())}"
        )

    with settings_write(container):
        before = container.config_store.read()
        cfg = before.model_copy(deep=True)
        cfg.retrieval = RETRIEVAL_PRESETS[preset_name_lower].model_copy(
            update={"preset_id": preset_name_lower}
        )
        try:
            stored = _save_settings(container, cfg)
        except Exception as e:
            audit_trail.record_config_failure(request, f"preset:{preset_name_lower}", e)
            raise HTTPException(status_code=400, detail=str(e)) from e
    audit_trail.record(
        request,
        AuditAction.CONFIG_CHANGE,
        audit_trail.config_change_details(before, stored, f"preset:{preset_name_lower}"),
    )
    return stored
