"""Local-first backend registry and policy enforcement."""

from __future__ import annotations

from dataclasses import dataclass

from ..schemas.config import AppConfig, BackendConfig, BackendMode, DeploymentProfile, FallbackConfig
from .auth import get_auth
from .pii_detector import PII_REDACT_ENV, PIIRedactionState, pii_redaction_state


# Data policy fields the software stores and reports but does not act on.
RECORDED_ONLY_FIELDS = ("operator_review_required", "client_handoff_required", "report_export_mode")


class LocalFirstPolicyError(ValueError):
    """Raised when a configuration or runtime selection violates local-first policy."""


@dataclass(frozen=True)
class OriginalPagesState:
    """Effective policy for serving original PDF pages."""

    allowed: bool
    setting: bool | None
    auth_required: bool
    forced_off: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "setting": self.setting,
            "auth_required": self.auth_required,
            "forced_off": self.forced_off,
            "reason": self.reason,
        }


def original_pages_state(
    setting: bool | None,
    *,
    auth_required: bool | None = None,
    pii_env_enabled: bool | None = None,
) -> OriginalPagesState:
    """Resolve whether original PDF pages may be served and why.

    ``AUTORAG_PII_REDACT`` forced on by the server always wins and refuses pages.
    Otherwise ``data_policy.show_original_pages`` decides: ``True`` and ``False``
    mean what they say, and ``None`` (not chosen) is on unless the server
    requires API keys.
    """
    if auth_required is None:
        auth_required = bool(get_auth().require_auth())
    if pii_env_enabled is None:
        pii_env_enabled = bool(pii_redaction_state(False).env_enabled)

    if pii_env_enabled:
        return OriginalPagesState(
            allowed=False,
            setting=setting,
            auth_required=auth_required,
            forced_off=True,
            reason=f"Original PDF pages are unavailable because {PII_REDACT_ENV} is set on the server.",
        )
    if setting is False:
        return OriginalPagesState(
            allowed=False,
            setting=False,
            auth_required=auth_required,
            forced_off=False,
            reason="Original PDF pages are turned off in settings.",
        )
    if setting is True:
        return OriginalPagesState(
            allowed=True,
            setting=True,
            auth_required=auth_required,
            forced_off=False,
            reason="Original PDF pages are turned on in settings.",
        )
    if auth_required:
        return OriginalPagesState(
            allowed=False,
            setting=None,
            auth_required=True,
            forced_off=False,
            reason="Original PDF pages are off until enabled in settings because this server requires API keys.",
        )
    return OriginalPagesState(
        allowed=True,
        setting=None,
        auth_required=False,
        forced_off=False,
        reason="Original PDF pages are on by default on a local server.",
    )


@dataclass(frozen=True)
class BackendResolution:
    subsystem: str
    primary: BackendConfig
    fallback: FallbackConfig

    @property
    def fallback_ids(self) -> list[str]:
        return list(self.fallback.order)


def current_original_pages_state(container) -> OriginalPagesState:
    """The one answer every route gives: from the saved settings, read now."""
    policy = getattr(container.config_store.read(), "data_policy", None)
    orchestrator = getattr(container, "orchestrator", None)
    redaction = (
        orchestrator.pii_redaction_state()
        if hasattr(orchestrator, "pii_redaction_state")
        else pii_redaction_state(False)
    )
    return original_pages_state(
        getattr(policy, "show_original_pages", None),
        auth_required=bool(get_auth().require_auth()),
        pii_env_enabled=bool(getattr(redaction, "env_enabled", False)),
    )


class LocalFirstRegistry:
    """Resolves configured backends and validates local-only constraints."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._backends = dict(config.backends)
        self._fallbacks = dict(config.fallbacks)

    @property
    def config(self) -> AppConfig:
        return self._config

    def refresh(self, config: AppConfig) -> None:
        self._config = config
        self._backends = dict(config.backends)
        self._fallbacks = dict(config.fallbacks)

    def get_backend(self, subsystem: str) -> BackendConfig:
        backend = self._backends.get(subsystem)
        if backend is None:
            raise LocalFirstPolicyError(f"No backend configured for subsystem '{subsystem}'.")
        return backend

    def get_fallback(self, subsystem: str) -> FallbackConfig:
        return self._fallbacks.get(subsystem, FallbackConfig())

    def resolve(self, subsystem: str) -> BackendResolution:
        return BackendResolution(
            subsystem=subsystem,
            primary=self.get_backend(subsystem),
            fallback=self.get_fallback(subsystem),
        )

    def ensure_runtime_allowed(self, subsystem: str) -> BackendConfig:
        backend = self.get_backend(subsystem)
        if self._config.deployment_profile == DeploymentProfile.LOCAL_ONLY:
            if backend.capabilities.requires_network or backend.capabilities.mode.value != "local":
                raise LocalFirstPolicyError(
                    f"Subsystem '{subsystem}' cannot use backend '{backend.backend_id}' in local-only mode."
                )
        if self._config.deployment_profile == DeploymentProfile.CLIENT_SAFE:
            if backend.capabilities.mode == BackendMode.CLOUD:
                raise LocalFirstPolicyError(
                    f"Subsystem '{subsystem}' cannot use backend '{backend.backend_id}' in client-safe mode."
                )
        return backend

    def pii_redaction_state(self) -> PIIRedactionState:
        return pii_redaction_state(self._config.data_policy.pii_redaction_required)

    def original_pages_state(
        self,
        pii_redaction: PIIRedactionState | None = None,
    ) -> OriginalPagesState:
        pii_state = pii_redaction or self.pii_redaction_state()
        return original_pages_state(
            self._config.data_policy.show_original_pages,
            auth_required=bool(get_auth().require_auth()),
            pii_env_enabled=pii_state.env_enabled,
        )

    def describe(
        self,
        pii_redaction: PIIRedactionState | None = None,
        retention: dict[str, object] | None = None,
        original_pages: OriginalPagesState | None = None,
    ) -> dict[str, object]:
        """Describe the policy.

        Pass ``pii_redaction`` from the orchestrator so the report says what
        is running: this registry is refreshed before a config is applied, so
        after a failed update it can hold a config that never took effect.
        Pass ``retention`` from ``retention.status()`` to report what is past
        the retention periods.
        """
        data_policy = self._config.data_policy.model_dump(mode="json")
        pii_redaction = pii_redaction or self.pii_redaction_state()
        original_pages = original_pages or self.original_pages_state(pii_redaction=pii_redaction)
        guardrails = {
            "cloud_backends_allowed": self._config.deployment_profile
            not in {DeploymentProfile.LOCAL_ONLY, DeploymentProfile.CLIENT_SAFE},
            "external_model_calls_allowed": data_policy["external_model_calls_allowed"],
            "managed_cloud_hosting_allowed": data_policy["managed_cloud_hosting_allowed"],
            "pii_redaction_required": data_policy["pii_redaction_required"],
            "pii_redaction_active": pii_redaction.active,
            "show_original_pages": original_pages.allowed,
            "report_export_mode": data_policy["report_export_mode"],
        }
        return {
            "deployment_profile": self._config.deployment_profile.value,
            "data_policy": data_policy,
            "guardrails": guardrails,
            "pii_redaction": pii_redaction.to_dict(),
            "original_pages": original_pages.to_dict(),
            "retention": retention,
            "recorded_only": {
                "fields": {key: data_policy[key] for key in RECORDED_ONLY_FIELDS},
                "note": (
                    "Recorded only. The operator carries these out; the software does not "
                    "require a review or a handoff, and does not gate exports on them."
                ),
            },
            "backends": {
                key: backend.model_dump()
                for key, backend in self._backends.items()
            },
            "fallbacks": {
                key: fallback.model_dump()
                for key, fallback in self._fallbacks.items()
            },
        }
