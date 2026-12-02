"""Every store must write under the resolved data directory (issue #169)."""

from __future__ import annotations

import gc
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from app import state
from app.core import (
    artifact_builder,
    audit,
    config_snapshot,
    decision_logger,
    document_acl,
    hybrid_retrieval,
    paths,
    persistence,
    preset_metrics,
    secrets_vault,
)
from app.core.audit import AuditAction, AuditEntry, get_audit_log
from app.core.document_acl import DocumentACL, get_acl_enforcer, get_acl_store
from app.core.persistence import get_disk_query_cache
from app.services import ServiceContainer

PROBE = "A sentence that should only exist under the chosen data directory."

_SINGLETONS = [
    (persistence, "_disk_query_cache"),
    (persistence, "_disk_embedding_cache"),
    (audit, "_audit_instance"),
    (document_acl, "_acl_store"),
    (document_acl, "_acl_enforcer"),
    (secrets_vault, "_vault_instance"),
    (config_snapshot, "_snapshot_store"),
    (artifact_builder, "_builder"),
    (decision_logger, "_decision_logger"),
    (preset_metrics, "_tracker"),
    (paths, "_active_dir"),
    (paths, "_active_owner"),
    (state, "_orchestrator"),
]


@pytest.fixture()
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Fresh singletons, no model loading, no OS keychain; restores everything."""
    saved = [(module, name, getattr(module, name)) for module, name in _SINGLETONS]
    for module, name, _ in saved:
        setattr(module, name, None)
    monkeypatch.setattr(hybrid_retrieval, "_get_sentence_transformer", lambda: None)
    monkeypatch.setattr(hybrid_retrieval, "_get_cross_encoder", lambda: None)
    monkeypatch.setattr(secrets_vault, "KEYRING_AVAILABLE", False)
    monkeypatch.delenv("JR_DATA_DIR", raising=False)
    monkeypatch.delenv("JR_DEMO_MODE", raising=False)
    monkeypatch.delenv(secrets_vault.VAULT_KEY_ENV, raising=False)
    start = tmp_path / "start"
    start.mkdir()
    monkeypatch.chdir(start)
    yield tmp_path
    cache = persistence._disk_query_cache
    if cache is not None and cache is not saved[0][2]:
        cache.close()
    for module, name, value in saved:
        setattr(module, name, value)


class FakeEmbedder:
    """Deterministic offline embedder so the dense index is saved to disk."""

    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 8), dtype=np.float32)


def _exercise_stores(container: ServiceContainer) -> str:
    container.retrieval_engine._embedder = FakeEmbedder()
    result = container.ingest.ingest_text(title="probe", text=PROBE, sync=True)
    get_audit_log().log(
        AuditEntry(timestamp=datetime.now(UTC), action=AuditAction.SYSTEM, details={"event": "probe"})
    )
    get_disk_query_cache().set("probe question", {"answer": "probe"})
    get_acl_store().set(DocumentACL.create_private(result.document_id, owner="probe-owner"))
    return result.document_id


def _assert_everything_under(data_dir: Path) -> None:
    chunk_files = list((data_dir / "indexes").glob("*_chunks.json"))
    assert chunk_files, f"no index files in {data_dir / 'indexes'}"
    assert any(PROBE in f.read_text() for f in chunk_files)
    assert (data_dir / "documents.db").is_file()
    assert (data_dir / "query_cache.db").is_file()
    assert list((data_dir / "audit").glob("audit_*.jsonl"))
    assert "probe-owner" in (data_dir / "document_acls.json").read_text()
    assert (data_dir / ".vault_key").is_file()
    assert (data_dir / "artifacts").is_dir()
    assert (data_dir / "rag_training_logs").is_dir()


def test_jr_data_dir_holds_every_store(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = isolated / "state"
    start = isolated / "start"
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))

    container = ServiceContainer()
    _exercise_stores(container)

    assert not (start / "data").exists(), sorted(p.name for p in (start / "data").rglob("*"))
    _assert_everything_under(state_dir)


def test_demo_mode_writes_only_to_its_temporary_directory(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = isolated / "start"
    monkeypatch.setenv("JR_DEMO_MODE", "1")

    container = ServiceContainer()
    assert container._demo_tmpdir is not None
    demo_dir = Path(container._demo_tmpdir.name)
    try:
        _exercise_stores(container)

        assert not (start / "data").exists(), sorted(p.name for p in (start / "data").rglob("*"))
        _assert_everything_under(demo_dir)
    finally:
        persistence._disk_query_cache.close()
        container._demo_tmpdir.cleanup()


def test_new_container_moves_singletons_to_its_directory(isolated: Path) -> None:
    first_dir = isolated / "first"
    second_dir = isolated / "second"

    first = ServiceContainer(base_path=first_dir)
    assert first.data_dir == first_dir
    first_audit = get_audit_log()
    first_cache = get_disk_query_cache()
    first_store = get_acl_store()
    assert first_audit._log_dir == first_dir / "audit"

    second = ServiceContainer(base_path=second_dir)
    _exercise_stores(second)

    assert get_audit_log() is not first_audit
    assert get_disk_query_cache() is not first_cache
    assert get_acl_store() is not first_store
    assert get_acl_enforcer().store is get_acl_store()
    _assert_everything_under(second_dir)
    assert not (first_dir / "document_acls.json").exists()
    assert not list((first_dir / "audit").glob("audit_*.jsonl"))


def test_singleton_built_before_container_follows_it(isolated: Path) -> None:
    early = get_audit_log()
    assert early._log_dir == isolated / "start" / "data" / "audit"

    container_dir = isolated / "container"
    container = ServiceContainer(base_path=container_dir)
    assert get_audit_log()._log_dir == container_dir / "audit"
    assert paths.get_data_dir() == container_dir

    del container
    gc.collect()
    # Once the container is gone the resolver falls back to JR_DATA_DIR / ./data.
    assert paths.get_data_dir() == isolated / "start" / "data"


def test_removed_container_directory_lapses(isolated: Path) -> None:
    """A container that outlives its directory must not pin writes to it.

    Test fixtures build containers in temporary directories that are deleted
    while something still references the container. The audit log singleton
    then pointed at a directory that no longer existed and the next write
    raised FileNotFoundError.
    """
    import shutil

    container_dir = isolated / "container"
    container = ServiceContainer(base_path=container_dir)
    assert get_audit_log()._log_dir == container_dir / "audit"

    shutil.rmtree(container_dir)

    assert paths.get_active_data_dir() is None
    assert paths.get_data_dir() == isolated / "start" / "data"
    get_audit_log().log(AuditEntry(timestamp=datetime.now(UTC), action=AuditAction.SYSTEM, details={}))
    assert list((isolated / "start" / "data" / "audit").glob("audit_*.jsonl"))
    assert not container_dir.exists()
    assert container is not None  # still referenced, as in the failing fixture


def test_injected_singleton_is_not_replaced(isolated: Path) -> None:
    custom = audit.AuditLog(log_dir=isolated / "custom-audit")
    audit._audit_instance = custom
    paths.set_active_data_dir(isolated / "elsewhere")
    assert get_audit_log() is custom


def test_legacy_files_are_copied_once(
    isolated: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    legacy = isolated / "start" / "data"
    legacy.mkdir()
    contents = {
        "secrets.vault": b"vault-bytes",
        ".vault_key": b"key-bytes",
        "document_acls.json": b'{"doc": {}}',
        "config_snapshots.json": b"{}",
        "query_cache.db": b"not copied",
    }
    for name, data in contents.items():
        (legacy / name).write_bytes(data)
    state_dir = isolated / "state"
    state_dir.mkdir()
    (state_dir / "config_snapshots.json").write_bytes(b'{"kept": true}')
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))

    with caplog.at_level(logging.WARNING, logger="app.core.paths"):
        paths.migrate_legacy_files()
        paths.migrate_legacy_files()

    for name in ("secrets.vault", ".vault_key", "document_acls.json"):
        assert (state_dir / name).read_bytes() == contents[name]
        assert (legacy / name).read_bytes() == contents[name], "legacy file must stay"
    assert (state_dir / "config_snapshots.json").read_bytes() == b'{"kept": true}'
    assert not (state_dir / "query_cache.db").exists()
    copied = [r.getMessage() for r in caplog.records if "Copied" in r.getMessage()]
    assert len(copied) == 3
    assert all(any(name in line for line in copied) for name in ("secrets.vault", ".vault_key", "document_acls.json"))


def test_leftover_legacy_text_is_named_and_kept(
    isolated: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Old stores left in ./data are reported at startup, never deleted."""
    legacy = isolated / "start" / "data"
    (legacy / "rag_training_logs").mkdir(parents=True)
    (legacy / "rag_training_logs" / "decisions.jsonl").write_text('{"query": "raw question"}\n')
    (legacy / "query_cache.db").write_bytes(b"raw answer")
    (legacy / ".vault_key").write_bytes(b"key-bytes")
    state_dir = isolated / "state"
    state_dir.mkdir()
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))

    with caplog.at_level(logging.WARNING, logger="app.core.paths"):
        paths.warn_about_legacy_leftovers()

    warnings = [r.getMessage() for r in caplog.records if "no longer used" in r.getMessage()]
    assert len(warnings) == 1, caplog.text
    assert "query_cache.db" in warnings[0]
    assert "rag_training_logs" in warnings[0]
    assert "unredacted" in warnings[0]
    assert ".vault_key" not in warnings[0]
    assert (legacy / "query_cache.db").read_bytes() == b"raw answer"
    assert (legacy / "rag_training_logs" / "decisions.jsonl").exists()

    entries = [
        e for e in get_audit_log().query(action=AuditAction.SYSTEM)
        if e.details.get("event") == "legacy_data_left_behind"
    ]
    assert len(entries) == 1
    assert entries[0].details["directory"] == str(legacy)
    assert sorted(entries[0].details["files"]) == ["query_cache.db", "rag_training_logs"]
    assert (state_dir / "audit").is_dir(), "the entry goes to the audit log in JR_DATA_DIR"


def test_no_leftover_warning_without_jr_data_dir(
    isolated: Path, caplog: pytest.LogCaptureFixture
) -> None:
    legacy = isolated / "start" / "data"
    legacy.mkdir()
    (legacy / "query_cache.db").write_bytes(b"in use")

    with caplog.at_level(logging.WARNING, logger="app.core.paths"):
        paths.warn_about_legacy_leftovers()

    assert not [r for r in caplog.records if "no longer used" in r.getMessage()]


def test_legacy_audit_history_is_copied_and_queryable(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audit entries written before the move must still show up in queries."""
    legacy_audit = isolated / "start" / "data" / "audit"
    old_log = audit.AuditLog(log_dir=legacy_audit)
    old_log.log(AuditEntry(timestamp=datetime.now(UTC), action=AuditAction.AUTH_FAILURE, details={"n": 1}))
    legacy_files = sorted(p.name for p in legacy_audit.glob("audit_*.jsonl"))
    assert legacy_files

    state_dir = isolated / "state"
    kept = state_dir / "audit" / "audit_2001-01-01.jsonl"
    kept.parent.mkdir(parents=True)
    kept.write_text("already here\n")
    (legacy_audit / "audit_2001-01-01.jsonl").write_text("legacy copy of the same day\n")
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))

    paths.migrate_legacy_files()
    paths.migrate_legacy_files()

    for name in legacy_files:
        assert (state_dir / "audit" / name).read_bytes() == (legacy_audit / name).read_bytes()
        assert (legacy_audit / name).exists(), "legacy file must stay"
    assert kept.read_text() == "already here\n", "an existing day file is not overwritten"
    entries = audit.AuditLog().query(action=AuditAction.AUTH_FAILURE, limit=10)
    assert len(entries) == 1


def test_legacy_copy_never_exposes_a_partial_file(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second worker must not find the target before its content is complete."""
    legacy = isolated / "start" / "data"
    legacy.mkdir()
    (legacy / "document_acls.json").write_bytes(b'{"doc": {"public": false}}')
    state_dir = isolated / "state"
    state_dir.mkdir()
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))
    target = state_dir / "document_acls.json"
    seen_during_copy: list[bool] = []
    real_copy2 = paths.shutil.copy2

    def watching_copy2(source, destination, *args, **kwargs):
        seen_during_copy.append(target.exists())
        result = real_copy2(source, destination, *args, **kwargs)
        seen_during_copy.append(target.exists())
        return result

    monkeypatch.setattr(paths.shutil, "copy2", watching_copy2)

    paths.migrate_legacy_file("document_acls.json")

    assert seen_during_copy == [False, False]
    assert target.read_bytes() == b'{"doc": {"public": false}}'
    assert [p.name for p in state_dir.iterdir()] == ["document_acls.json"]


def test_slower_worker_does_not_replace_a_published_file(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two workers pass the existence check; the second must not clobber the first.

    The first worker publishes the file and appends to it. The second, still
    holding its own copy of the legacy bytes, then tries to publish.
    """
    legacy_audit = isolated / "start" / "data" / "audit"
    legacy_audit.mkdir(parents=True)
    (legacy_audit / "audit_2026-11-30.jsonl").write_text("legacy entry\n")
    state_dir = isolated / "state"
    state_dir.mkdir()
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))
    target = state_dir / "audit" / "audit_2026-11-30.jsonl"
    real_copy2 = paths.shutil.copy2

    def copy_then_lose_the_race(source, destination, *args, **kwargs):
        result = real_copy2(source, destination, *args, **kwargs)
        # Another worker finishes its migration and writes a new entry.
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("legacy entry\nstartup entry from the first worker\n")
        return result

    monkeypatch.setattr(paths.shutil, "copy2", copy_then_lose_the_race)

    paths.migrate_legacy_audit_logs()

    assert target.read_text() == "legacy entry\nstartup entry from the first worker\n"
    assert [p.name for p in target.parent.iterdir()] == ["audit_2026-11-30.jsonl"]


def test_legacy_copy_skipped_without_jr_data_dir(isolated: Path) -> None:
    legacy = isolated / "start" / "data"
    legacy.mkdir()
    (legacy / ".vault_key").write_bytes(b"key-bytes")
    paths.set_active_data_dir(isolated / "explicit")

    paths.migrate_legacy_files()

    assert not (isolated / "explicit" / ".vault_key").exists()


def test_default_stays_in_cwd_data(isolated: Path) -> None:
    assert paths.get_data_dir() == isolated / "start" / "data"
    assert persistence.IndexPersistence()._base_path == isolated / "start" / "data" / "indexes"


def _legacy_and_state(isolated: Path, monkeypatch: pytest.MonkeyPatch, files: dict[str, bytes]) -> tuple[Path, Path]:
    legacy = isolated / "start" / "data"
    legacy.mkdir(exist_ok=True)
    for name, data in files.items():
        (legacy / name).write_bytes(data)
    state_dir = isolated / "state"
    state_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("JR_DATA_DIR", str(state_dir))
    return legacy, state_dir


def _fail_copies_of(monkeypatch: pytest.MonkeyPatch, failing_name: str) -> None:
    real_copy2 = paths.shutil.copy2

    def copy2(source, destination, *args, **kwargs):
        if Path(source).name == failing_name:
            raise OSError("disk full")
        return real_copy2(source, destination, *args, **kwargs)

    monkeypatch.setattr(paths.shutil, "copy2", copy2)


@pytest.mark.parametrize("name", ["document_acls.json", ".vault_key", "secrets.vault"])
def test_failed_copy_of_a_required_file_stops_startup(
    isolated: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Carrying on without the ACL file or the vault key would open documents or lose keys."""
    _legacy_and_state(isolated, monkeypatch, {name: b"needed"})
    _fail_copies_of(monkeypatch, name)

    with pytest.raises(paths.LegacyMigrationError) as raised:
        paths.migrate_legacy_files()

    assert name in str(raised.value)
    assert "JR_DATA_DIR" in str(raised.value)


def test_failed_acl_copy_keeps_the_service_from_starting(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _legacy_and_state(isolated, monkeypatch, {"document_acls.json": b'{"doc": {"public": false}}'})
    _fail_copies_of(monkeypatch, "document_acls.json")

    with pytest.raises(paths.LegacyMigrationError):
        ServiceContainer()


def test_failed_copy_of_an_optional_file_only_warns(
    isolated: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _, state_dir = _legacy_and_state(isolated, monkeypatch, {"config_snapshots.json": b"{}"})
    _fail_copies_of(monkeypatch, "config_snapshots.json")

    with caplog.at_level(logging.WARNING, logger="app.core.paths"):
        paths.migrate_legacy_files()

    assert not (state_dir / "config_snapshots.json").exists()
    assert any("Could not copy config_snapshots.json" in r.getMessage() for r in caplog.records)


def test_vault_key_is_copied_before_the_vault(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the vault copy fails, the data directory holds the key alone, never a vault without its key."""
    _, state_dir = _legacy_and_state(
        isolated, monkeypatch, {".vault_key": b"key-bytes", "secrets.vault": b"vault-bytes"}
    )
    _fail_copies_of(monkeypatch, "secrets.vault")

    with pytest.raises(paths.LegacyMigrationError):
        paths.migrate_legacy_files()

    assert (state_dir / ".vault_key").read_bytes() == b"key-bytes"
    assert not (state_dir / "secrets.vault").exists()


def test_copy_without_hard_links_publishes_a_complete_file(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, state_dir = _legacy_and_state(isolated, monkeypatch, {"document_acls.json": b'{"doc": {"public": false}}'})
    target = state_dir / "document_acls.json"
    sizes_seen: list[int] = []
    real_replace = paths.os.replace

    def no_hard_links(source, destination):
        raise OSError("operation not supported")

    def watching_replace(source, destination):
        sizes_seen.append(Path(source).stat().st_size)
        assert not Path(destination).exists()
        return real_replace(source, destination)

    monkeypatch.setattr(paths.os, "link", no_hard_links)
    monkeypatch.setattr(paths.os, "replace", watching_replace)

    paths.migrate_legacy_file("document_acls.json")

    assert sizes_seen == [len(b'{"doc": {"public": false}}')]
    assert target.read_bytes() == b'{"doc": {"public": false}}'
    assert [p.name for p in state_dir.iterdir()] == ["document_acls.json"]


def test_copy_without_hard_links_never_replaces_a_file_another_worker_published(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without hard links the publish step still must not overwrite a live file."""
    _, state_dir = _legacy_and_state(isolated, monkeypatch, {"document_acls.json": b'{"doc": {"public": true}}'})
    target = state_dir / "document_acls.json"
    real_copy2 = paths.shutil.copy2

    def no_hard_links(source, destination):
        raise OSError("operation not supported")

    def copy_then_lose_the_race(source, destination, *args, **kwargs):
        result = real_copy2(source, destination, *args, **kwargs)
        # Another worker publishes and then applies a private ACL.
        target.write_bytes(b'{"doc": {"public": false}}')
        return result

    monkeypatch.setattr(paths.os, "link", no_hard_links)
    monkeypatch.setattr(paths.shutil, "copy2", copy_then_lose_the_race)

    paths.migrate_legacy_file("document_acls.json")

    assert target.read_bytes() == b'{"doc": {"public": false}}'
    assert [p.name for p in state_dir.iterdir()] == ["document_acls.json"]


def test_migration_waits_for_a_lock_and_gives_up_on_a_stale_one(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, state_dir = _legacy_and_state(isolated, monkeypatch, {"document_acls.json": b"{}"})
    (state_dir / ".document_acls.json.migrating").write_bytes(b"")
    monkeypatch.setattr(paths.os, "link", lambda source, destination: (_ for _ in ()).throw(OSError("no links")))
    monkeypatch.setattr(paths, "_MIGRATION_LOCK_WAIT_SECONDS", 0.2)

    with pytest.raises(paths.LegacyMigrationError) as raised:
        paths.migrate_legacy_file("document_acls.json")

    assert ".document_acls.json.migrating" in str(raised.value)
    assert not (state_dir / "document_acls.json").exists()


def test_vault_that_cannot_be_read_is_set_aside_not_overwritten(tmp_path: Path) -> None:
    """The wrong key must not cost the operator every stored secret."""
    from app.core.secrets_vault import EncryptedVaultBackend

    vault_path = tmp_path / "secrets.vault"
    original = EncryptedVaultBackend(vault_path=vault_path, encryption_key="first-passphrase")
    original.set("PROVIDER_KEY", "sk-original")
    stored = vault_path.read_bytes()

    other = EncryptedVaultBackend(vault_path=vault_path, encryption_key="another-passphrase")
    assert other.get("PROVIDER_KEY") is None
    other.set("NEW_KEY", "sk-new")

    backups = [p for p in tmp_path.iterdir() if p.name.startswith("secrets.vault.unreadable-")]
    assert len(backups) == 1
    assert backups[0].read_bytes() == stored
    reopened = EncryptedVaultBackend(vault_path=backups[0], encryption_key="first-passphrase")
    assert reopened.get("PROVIDER_KEY") == "sk-original"
    assert EncryptedVaultBackend(vault_path=vault_path, encryption_key="another-passphrase").get("NEW_KEY") == "sk-new"


def test_second_worker_does_not_replace_the_backup_of_an_unreadable_vault(tmp_path: Path) -> None:
    """Two workers load the same unreadable vault, then both save."""
    from app.core.secrets_vault import EncryptedVaultBackend

    vault_path = tmp_path / "secrets.vault"
    EncryptedVaultBackend(vault_path=vault_path, encryption_key="first-passphrase").set("PROVIDER_KEY", "sk-original")
    stored = vault_path.read_bytes()

    worker_a = EncryptedVaultBackend(vault_path=vault_path, encryption_key="another-passphrase")
    worker_b = EncryptedVaultBackend(vault_path=vault_path, encryption_key="another-passphrase")
    worker_a.set("A_KEY", "sk-a")
    worker_b.set("B_KEY", "sk-b")

    backups = [p for p in tmp_path.iterdir() if p.name.startswith("secrets.vault.unreadable-")]
    assert len(backups) == 1
    assert backups[0].read_bytes() == stored
