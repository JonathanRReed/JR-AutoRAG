from unittest.mock import MagicMock, patch

import pytest

from app.schemas.config import AppConfig, DeploymentProfile, ProviderConfig
from app.services import ProviderKeyNotSavedError, ServiceContainer


def test_prepare_config_for_storage() -> None:
    container = object.__new__(ServiceContainer)

    existing_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key="old-key"
        )
    )
    container.config_store = MagicMock()
    container.config_store.read.return_value = existing_cfg

    new_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key="new-key"
        )
    )

    with patch("app.core.providers._infer_secret_key_name", return_value="test_key"), \
         patch("app.core.secrets_vault.get_secrets_vault") as mock_get_vault, \
         patch("app.state.set_orchestrator"):

        mock_vault = MagicMock()
        mock_get_vault.return_value = mock_vault
        mock_vault.set.return_value = None

        result = container.prepare_config_for_storage(new_cfg)

        container.config_store.read.assert_called_once()
        assert result.provider is not None
        assert result.provider.api_key is None
        mock_vault.set.assert_called_with("test_key", "new-key")

def test_prepare_config_for_storage_handles_no_secret() -> None:
    container = object.__new__(ServiceContainer)

    existing_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key=None
        )
    )
    container.config_store = MagicMock()
    container.config_store.read.return_value = existing_cfg

    new_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key=None
        )
    )

    with patch("app.core.providers._infer_secret_key_name", return_value="test_key"), \
         patch("app.core.secrets_vault.get_secrets_vault") as mock_get_vault, \
         patch("app.state.set_orchestrator"):

        mock_vault = MagicMock()
        mock_get_vault.return_value = mock_vault
        mock_vault.get.return_value = None

        result = container.prepare_config_for_storage(new_cfg)

        container.config_store.read.assert_called_once()
        assert result.provider is not None
        assert result.provider.api_key is None
        mock_vault.set.assert_not_called()

def test_prepare_config_for_storage_vault_failure() -> None:
    container = object.__new__(ServiceContainer)

    existing_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key=None
        )
    )
    container.config_store = MagicMock()
    container.config_store.read.return_value = existing_cfg

    new_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key="new-key-that-fails-to-store"
        )
    )

    with patch("app.core.providers._infer_secret_key_name", return_value="test_key"), \
         patch("app.core.secrets_vault.get_secrets_vault") as mock_get_vault, \
         patch("app.state.set_orchestrator"):

        mock_vault = MagicMock()
        mock_get_vault.return_value = mock_vault
        mock_vault.set.side_effect = Exception("Vault unavailable")

        with pytest.raises(ProviderKeyNotSavedError) as refused:
            container.prepare_config_for_storage(new_cfg)

        assert "was not saved" in str(refused.value)
        assert "test_key" in str(refused.value)
        assert "new-key-that-fails-to-store" not in str(refused.value)

def test_prepare_config_for_storage_uses_fallback() -> None:
    container = object.__new__(ServiceContainer)

    existing_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key="old-key-fallback"
        )
    )
    container.config_store = MagicMock()
    container.config_store.read.return_value = existing_cfg

    new_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key=None
        )
    )

    with patch("app.core.providers._infer_secret_key_name", return_value="test_key"), \
         patch("app.core.secrets_vault.get_secrets_vault") as mock_get_vault, \
         patch("app.state.set_orchestrator"):

        mock_vault = MagicMock()
        mock_get_vault.return_value = mock_vault
        mock_vault.set.return_value = None

        result = container.prepare_config_for_storage(new_cfg)

        container.config_store.read.assert_called_once()
        assert result.provider is not None
        assert result.provider.api_key is None
        mock_vault.set.assert_called_with("test_key", "old-key-fallback")

def test_prepare_config_for_storage_handles_no_provider() -> None:
    container = object.__new__(ServiceContainer)

    existing_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=None
    )
    container.config_store = MagicMock()
    container.config_store.read.return_value = existing_cfg

    new_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=None
    )

    with patch("app.core.secrets_vault.get_secrets_vault") as mock_get_vault, \
         patch("app.state.set_orchestrator"):

        mock_vault = MagicMock()
        mock_get_vault.return_value = mock_vault

        result = container.prepare_config_for_storage(new_cfg)

        container.config_store.read.assert_called_once()
        assert result.provider is None
        mock_vault.set.assert_not_called()


def test_prepare_config_for_storage_does_not_move_plaintext_fallback_to_changed_host() -> None:
    container = object.__new__(ServiceContainer)
    container.config_store = MagicMock()
    container.config_store.read.return_value = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://api.openai.com/v1",
            api_key="old-key-fallback",
        ),
    )
    new_cfg = AppConfig(
        deployment_profile=DeploymentProfile.CLOUD_ACCELERATED,
        provider=ProviderConfig(
            name="OpenAI",
            base_url="https://gateway.example/v1",
            api_key=None,
        ),
    )

    with patch("app.core.secrets_vault.get_secrets_vault") as mock_get_vault, \
         patch("app.state.set_orchestrator"):
        mock_vault = MagicMock()
        mock_get_vault.return_value = mock_vault

        result = container.prepare_config_for_storage(new_cfg)

        assert result.provider is not None
        assert result.provider.api_key is None
        # Kept under its own name, for the address it belongs to. The new address does not get it.
        mock_vault.set.assert_called_once_with("OPENAI_API_KEY", "old-key-fallback")
