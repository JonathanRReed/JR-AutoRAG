"""Secure secrets storage for API keys and credentials.

Provides secure storage options for sensitive configuration:
- OS keychain integration (macOS Keychain, Windows Credential Store, Linux Secret Service)
- Encrypted local vault file as fallback
- Automatic migration from plain config

Never stores secrets in plain JSON config files.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import tempfile
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .paths import bind_to_data_dir, is_stale, migrate_legacy_file

try:
    import keyring
    KEYRING_AVAILABLE = True
except ImportError:
    KEYRING_AVAILABLE = False

try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False


SERVICE_NAME = "jr-autorag"
VAULT_FILENAME = "secrets.vault"
VAULT_KEY_ENV = "AUTORAG_VAULT_KEY"


@dataclass
class SecretMetadata:
    """Metadata about a stored secret."""
    key: str
    created_at: datetime
    updated_at: datetime
    source: str  # "keychain", "vault", "env"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "source": self.source,
        }


class KeychainBackend:
    """OS keychain backend for secret storage."""

    def __init__(self, service_name: str = SERVICE_NAME) -> None:
        if not KEYRING_AVAILABLE:
            raise RuntimeError("keyring package not installed. Install with: cd api && uv pip install keyring")
        self.service_name = service_name

    def get(self, key: str) -> str | None:
        """Get a secret from the keychain."""
        try:
            return keyring.get_password(self.service_name, key)
        except Exception:
            return None

    def set(self, key: str, value: str) -> None:
        """Store a secret in the keychain."""
        keyring.set_password(self.service_name, key, value)

    def delete(self, key: str) -> bool:
        """Delete a secret from the keychain."""
        try:
            keyring.delete_password(self.service_name, key)
            return True
        except Exception:
            return False

    def available(self) -> bool:
        """Check if keychain is available."""
        try:
            test_key = "__autorag_keychain_test__"
            keyring.set_password(self.service_name, test_key, "test")
            keyring.delete_password(self.service_name, test_key)
            return True
        except Exception:
            return False


class EncryptedVaultBackend:
    """Encrypted local file vault for secret storage."""

    def __init__(
        self,
        vault_path: Path | None = None,
        encryption_key: str | None = None,
    ) -> None:
        if not CRYPTO_AVAILABLE:
            raise RuntimeError(
                "cryptography package not installed. Install with: cd api && uv pip install cryptography"
            )

        if vault_path is None:
            # Key first, so a vault never sits in the data directory without it.
            migrate_legacy_file(".vault_key")
            vault_path = migrate_legacy_file("secrets.vault")
        self.vault_path = vault_path
        self._fernet: Fernet | None = None
        self._data: dict[str, str] = {}
        self._metadata: dict[str, SecretMetadata] = {}

        self._init_encryption(encryption_key)
        self._load()

    def _init_encryption(self, key: str | None = None) -> None:
        """Initialize Fernet encryption with key."""
        if key:
            key_bytes = key.encode()
        elif os.environ.get(VAULT_KEY_ENV):
            key_bytes = os.environ[VAULT_KEY_ENV].encode()
        else:
            key_path = self.vault_path.parent / ".vault_key"
            if key_path.exists():
                key_bytes = key_path.read_bytes()
            else:
                key_bytes = Fernet.generate_key()
                key_path.parent.mkdir(parents=True, exist_ok=True)
                key_path.write_bytes(key_bytes)
                with contextlib.suppress(OSError):
                    os.chmod(key_path, 0o600)

        if len(key_bytes) != 44:  # Fernet keys are 44 bytes base64
            salt = b"jr-autorag-vault-v1"  # Static salt is OK here
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=salt,
                iterations=480000,
            )
            derived = base64.urlsafe_b64encode(kdf.derive(key_bytes))
            self._fernet = Fernet(derived)
        else:
            self._fernet = Fernet(key_bytes)

    def _load(self) -> None:
        """Load vault from disk."""
        if not self.vault_path.exists():
            self._data = {}
            self._metadata = {}
            return

        try:
            encrypted = self.vault_path.read_bytes()
            decrypted = self._fernet.decrypt(encrypted)
            vault_data = json.loads(decrypted.decode())
            self._data = vault_data.get("secrets", {})
            self._metadata = {
                k: SecretMetadata(
                    key=k,
                    created_at=datetime.fromisoformat(v["created_at"]),
                    updated_at=datetime.fromisoformat(v["updated_at"]),
                    source="vault",
                )
                for k, v in vault_data.get("metadata", {}).items()
            }
        except Exception as e:
            print(f"Warning: Could not load vault: {type(e).__name__}")
            self._data = {}
            self._metadata = {}
            # The file is there and this key cannot read it. Remember that, so
            # the next save sets it aside instead of writing over it.
            self._unreadable = True

    def _set_aside_unreadable_vault(self) -> None:
        """Move a vault this key cannot read out of the way before saving a new one.

        An unreadable vault usually means the wrong key, not a lost one: the
        key file was not copied with it, or AUTORAG_VAULT_KEY changed. Saving
        over it would destroy every stored secret for good, so it is renamed
        and left for the operator.
        """
        if not getattr(self, "_unreadable", False) or not self.vault_path.exists():
            self._unreadable = False
            return
        # Another worker may have set the old vault aside and saved a new one
        # since this one loaded. Look again: only a file this key still cannot
        # read is moved, so a readable vault is never mistaken for the old one.
        try:
            self._fernet.decrypt(self.vault_path.read_bytes())
        except Exception:
            pass
        else:
            self._unreadable = False
            return
        # A name no other worker can pick, linked into place so an existing
        # backup is never replaced.
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup = self.vault_path.with_name(
            f"{self.vault_path.name}.unreadable-{stamp}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        )
        try:
            os.link(self.vault_path, backup)
            os.unlink(self.vault_path)
        except FileNotFoundError:
            # Another worker moved it between the check and here.
            self._unreadable = False
            return
        except OSError:
            # No hard links here. The name is unique, so a rename cannot land on another backup.
            os.replace(self.vault_path, backup)
        self._unreadable = False
        print(
            f"Warning: {self.vault_path.name} could not be read with the current key. "
            f"It was kept as {backup.name} and a new vault was started."
        )

    def _save(self) -> None:
        """Save vault to disk."""
        self._set_aside_unreadable_vault()
        vault_data = {
            "secrets": self._data,
            "metadata": {
                k: {
                    "created_at": v.created_at.isoformat(),
                    "updated_at": v.updated_at.isoformat(),
                }
                for k, v in self._metadata.items()
            },
        }

        serialized = json.dumps(vault_data).encode()
        encrypted = self._fernet.encrypt(serialized)

        # Written beside the vault and moved over it, so a failed save (a full
        # disk, say) leaves the keys that were there. mkstemp makes it 0600.
        self.vault_path.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(dir=self.vault_path.parent, prefix=f".{self.vault_path.name}.")
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(encrypted)
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, self.vault_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(name)
            raise

    def get(self, key: str) -> str | None:
        """Get a secret from the vault."""
        return self._data.get(key)

    def set(self, key: str, value: str) -> None:
        """Store a secret in the vault."""
        now = datetime.now(UTC)
        known = self._metadata.get(key)
        entry = SecretMetadata(key=key, created_at=known.created_at if known else now, updated_at=now, source="vault")
        self._change({**self._data, key: value}, {**self._metadata, key: entry})

    def _change(self, data: dict[str, str], metadata: dict[str, SecretMetadata]) -> None:
        """Save, or stay exactly as before: a key that isn't on disk must not look saved."""
        before = self._data, self._metadata
        self._data, self._metadata = data, metadata
        try:
            self._save()
        except BaseException:
            self._data, self._metadata = before
            raise

    def delete(self, key: str) -> bool:
        """Delete a secret from the vault."""
        if key not in self._data:
            return False
        self._change(
            {name: value for name, value in self._data.items() if name != key},
            {name: entry for name, entry in self._metadata.items() if name != key},
        )
        return True

    def list_keys(self) -> list[str]:
        """List all secret keys."""
        return list(self._data.keys())

    def get_metadata(self, key: str) -> SecretMetadata | None:
        """Get metadata for a secret."""
        return self._metadata.get(key)


_undo_keys: ContextVar[contextlib.ExitStack | None] = ContextVar("undo_keys", default=None)


@contextlib.contextmanager
def rollback_key_changes():
    """Undo only successful writes, in reverse order, if the settings change fails."""
    with contextlib.ExitStack() as undo:
        token = _undo_keys.set(undo)
        try:
            yield
            undo.pop_all()
        finally:
            _undo_keys.reset(token)


def restore_key_changes() -> None:
    """Undo recorded key changes now, before restoring anything that reads the vault."""
    undo = _undo_keys.get()
    if undo is not None:
        undo.close()


class SecretsVault:
    """Unified secrets vault with fallback between backends.

    Priority:
    1. Environment variables (highest priority, read-only)
    2. OS keychain (if available and working)
    3. Encrypted local vault (fallback)

    Usage:
        vault = SecretsVault()
        vault.set("OPENAI_API_KEY", "sk-...")
        key = vault.get("OPENAI_API_KEY")
    """

    KNOWN_SECRETS = {
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GOOGLE_API_KEY",
        "COHERE_API_KEY",
        "HUGGINGFACE_TOKEN",
        "OLLAMA_API_KEY",
        "LM_STUDIO_API_KEY",
        "OPENROUTER_API_KEY",
    }

    def __init__(
        self,
        prefer_keychain: bool = True,
        vault_path: Path | None = None,
    ) -> None:
        """Initialize the secrets vault.

        Args:
            prefer_keychain: If True, try OS keychain first
            vault_path: Custom path for encrypted vault file
        """
        self._keychain: KeychainBackend | None = None
        self._vault: EncryptedVaultBackend | None = None

        if prefer_keychain and KEYRING_AVAILABLE:
            try:
                backend = KeychainBackend()
                if backend.available():
                    self._keychain = backend
            except Exception:
                pass

        if CRYPTO_AVAILABLE:
            try:
                self._vault = EncryptedVaultBackend(vault_path=vault_path)
            except Exception as e:
                print(f"Warning: Could not initialize encrypted vault: {e}")

        if not self._keychain and not self._vault:
            print(
                "Warning: No secure secret storage available. "
                "A provider key typed in the console can't be saved. "
                "Set it as an environment variable instead."
            )

    def get(self, key: str) -> str | None:
        """Get a secret value.

        Priority: env var > keychain > vault
        """
        env_value = os.environ.get(key)
        if env_value:
            return env_value

        if self._keychain:
            value = self._keychain.get(key)
            if value:
                return value

        if self._vault:
            value = self._vault.get(key)
            if value:
                return value

        return None

    def set(self, key: str, value: str) -> None:
        """Store a secret value.

        Stores in keychain if available, otherwise vault.
        """
        store = self._keychain or self._vault
        if not store:
            raise RuntimeError("No secure storage backend available")
        undo = _undo_keys.get()
        # Restore the stored value, even when an environment setting masks it.
        previous = store.get(key) if undo else None
        store.set(key, value)
        if undo:
            if previous is None:
                undo.callback(store.delete, key)
            else:
                undo.callback(store.set, key, previous)

    def delete(self, key: str) -> bool:
        """Delete a secret value."""
        deleted = False
        undo = _undo_keys.get()
        for store in (self._keychain, self._vault):
            if store:
                previous = store.get(key) if undo else None
                if store.delete(key):
                    deleted = True
                    if undo and previous is not None:
                        undo.callback(store.set, key, previous)
        return deleted

    def list_keys(self) -> list[str]:
        """List all stored secret keys."""
        keys = set()

        if self._vault:
            keys.update(self._vault.list_keys())

        for key in self.KNOWN_SECRETS:
            if os.environ.get(key):
                keys.add(key)

        return sorted(keys)

    def is_saved(self, key: str) -> bool:
        """Whether this app holds the secret itself. An environment variable doesn't count."""
        return any(store.get(key) for store in (self._keychain, self._vault) if store)

    def get_source(self, key: str) -> str | None:
        """Get the source of a secret (env/keychain/vault)."""
        if os.environ.get(key):
            return "env"

        if self._keychain and self._keychain.get(key):
            return "keychain"

        if self._vault and self._vault.get(key):
            return "vault"

        return None

    def migrate_from_config(self, config: dict[str, Any]) -> int:
        """Migrate secrets from plain config to vault.

        Returns number of secrets migrated.
        """
        migrated = 0

        for key in self.KNOWN_SECRETS:
            value = config.get(key) or config.get(key.lower())
            if value and not self.get(key):
                self.set(key, value)
                migrated += 1

        providers = config.get("providers", {})
        for provider, settings in providers.items():
            if isinstance(settings, dict):
                api_key = settings.get("api_key") or settings.get("apiKey")
                if api_key:
                    key_name = f"{provider.upper()}_API_KEY"
                    if not self.get(key_name):
                        self.set(key_name, api_key)
                        migrated += 1

        return migrated

    def status(self) -> dict[str, Any]:
        """Get vault status information."""
        return {
            "keychain_available": self._keychain is not None,
            "vault_available": self._vault is not None,
            "stored_keys": len(self.list_keys()),
            "backend": "keychain" if self._keychain else ("vault" if self._vault else "env_only"),
        }


_vault_instance: SecretsVault | None = None


def get_secrets_vault() -> SecretsVault:
    """Get the global secrets vault instance."""
    global _vault_instance
    if is_stale(_vault_instance):
        _vault_instance = bind_to_data_dir(SecretsVault())
    return _vault_instance


__all__ = [
    "SecretsVault",
    "SecretMetadata",
    "KeychainBackend",
    "EncryptedVaultBackend",
    "get_secrets_vault",
]
