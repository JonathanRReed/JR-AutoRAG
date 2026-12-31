"""With masking on, nothing that was made from the stored texts stays on the disk once the index of the masked texts stands.

Only files that this app wrote in its own data folder: vectors, graphs, trees, kept answers and half-written files. Never documents.
A file goes only if ``own_files`` says that this app wrote it. Links and folders stay.
"""

from __future__ import annotations

import re
import stat
import time
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from .artifact_builder import saved_artifacts
from .own_files import HALF_SAVED, OwnList, is_away, is_linked, plain_file
from .passages import searched_text
from .persistence import IndexPersistence, _atomic_write_text, get_disk_embedding_cache, get_disk_query_cache, half_written_index_file

if TYPE_CHECKING:
    from .hybrid_retrieval import HybridRetrievalEngine

_DONE = ".search-files-masked"  # The rules they were last cleared for. A file, because it can be taken away even when the disk is full.

_HALF_WRITTEN = re.compile(
    r"\.(?:config|preset_metrics|golden_sets|eval_runs|config_snapshots|unfinished_uploads|document_view|watcher_config|watcher_manifest)"
    rf"\.json{HALF_SAVED}|\.traces-[a-z0-9_]{{8}}\.json|experiments\.[0-9a-f]{{32}}\.tmp")


class Leftovers:
    def __init__(self, data_dir: Path) -> None:
        self._data_dir, self._began = data_dir, time.time()
        self._job: tuple[str, float | None] | None = None
        self._left: list = []

    def tidy(self, engine: HybridRetrievalEngine, changed_at: float | None) -> None:
        """Raises when something could not be done. The next call does only what is left.

        ``changed_at`` is when this run of the app turned masking on or off.
        """
        rules = engine.searched_as
        if not rules:
            self.expect()
            self._job, self._left = None, []
        elif self._job != (rules, changed_at):
            self._job, self._left = (rules, changed_at), [self._files, self._answers, self._vectors]
            if changed_at is None:  # An earlier run may have stopped before the old index was gone.
                self._left = [self._index, *self._left] if self._done_for() != rules else []
        if engine.saved_index_stays and self._index not in self._left:
            self._left.append(self._index)
        failed: Exception | None = None
        for part in self._left[:]:
            try:
                part(engine)
                self._left.remove(part)
            except Exception as error:  # The other parts don't wait for this one.
                failed = failed or error
        if failed is not None:
            raise failed
        if rules and self._done_for() != rules:
            _atomic_write_text(self._data_dir / _DONE, rules)

    def expect(self) -> None:
        """Before anything made from the stored texts can be saved: from here on there is something to tidy up."""
        (self._data_dir / _DONE).unlink(missing_ok=True)

    def _done_for(self) -> str:
        path = self._data_dir / _DONE
        try:
            return path.read_text(encoding="utf-8") if plain_file(path) else ""
        except (OSError, UnicodeError):
            return ""

    def _answers(self, _engine: HybridRetrievalEngine) -> None:
        get_disk_query_cache().clear()
        get_disk_query_cache().leave_nothing_behind()

    def _vectors(self, engine: HybridRetrievalEngine) -> None:
        vectors = get_disk_embedding_cache()
        vectors.keep_only((searched_text(chunk) for _, chunk in engine.get_chunk_records()), engine.vector_name)
        vectors.leave_nothing_behind()

    def _index(self, engine: HybridRetrievalEngine) -> None:
        engine.delete_saved_again()

    def _files(self, _engine: HybridRetrievalEngine) -> None:
        """Saved graphs and trees of the old index, and what a save left that was killed in an earlier run."""
        if away := [name for name in ("artifacts", "indexes") if is_away(self._data_dir / name)]:
            raise OSError(f"The disk with {' and '.join(away)} is not connected.")
        IndexPersistence(self._data_dir / "indexes").delete_marked()
        saved_artifacts(self._data_dir / "artifacts").delete(similar="*.json", before=self._job[1] or self._began)
        self._half_written_in_a_link(self._data_dir / "indexes")
        for folder, names in ((self._data_dir / "indexes", half_written_index_file("default")), (self._data_dir, _HALF_WRITTEN)):
            if folder != self._data_dir and is_linked(folder):
                continue
            for path in folder.iterdir() if folder.is_dir() else ():
                if names.fullmatch(path.name):
                    with suppress(FileNotFoundError):  # The save it belongs to has just ended.
                        found = path.lstat()
                        if stat.S_ISREG(found.st_mode) and found.st_mtime < self._began:
                            path.unlink()

    def _half_written_in_a_link(self, folder: Path) -> None:
        """There only the list tells whose they are."""
        own = OwnList(folder)
        if not is_linked(folder):
            return
        with own.alone() as locked:  # So no save is under way.
            own.remove_half_written()
            if locked and any(name.endswith(".tmp") for name in own.names()):
                raise OSError(f"Half-written files in {folder.name} could not be deleted.")
