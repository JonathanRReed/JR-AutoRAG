"""The command line as an agent calls it: another process, a service that starts by itself, and what happens when it is gone."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from agent_index import FOLDER, write_files

from app.agent import service
from app.agent.client import default_data_dir
from app.agent.contract import NOT_READY
from app.agent.meeting import Meeting, run_dir

API = Path(__file__).resolve().parents[2]


class Terminal:
    def __init__(self, root: Path, run: str) -> None:
        self.data = root / "data"
        self.env = {**os.environ, "JR_DATA_DIR": str(self.data), "JR_AGENT_RUN_DIR": run, "PYTHONPATH": str(API), "JR_AGENT_IDLE_SECONDS": "60"}

    def run(self, *args: str, stdin: str | None = None, **env: str) -> tuple[int, str, str]:
        done = subprocess.run([sys.executable, "-m", "app.cli", *args], capture_output=True, text=True, encoding="utf-8",
                              input=stdin, env={**self.env, **env}, timeout=60)
        return done.returncode, done.stdout, done.stderr

    def ask(self, *args: str, **more) -> dict:
        code, out, err = self.run(*args, **more)
        assert out.count("\n") == 1, err
        body = json.loads(out)
        assert body["exit_code"] == code
        return body

    def ready(self, **env: str) -> dict:
        """Status can answer before the models have finished loading."""
        until = time.monotonic() + 20
        status = self.ask("status", **env)
        while status["exit_code"] == NOT_READY:
            assert not status["index"]["complete"] and time.monotonic() < until, status
            time.sleep(0.05)
            status = self.ask("status", **env)
        assert status["exit_code"] == 0 and status["index"]["complete"], status
        return status

    def service(self) -> int | None:
        """The process that answers for this folder."""
        until = time.monotonic() + 10
        while len(found := subprocess.run(["pgrep", "-f", f"app.agent.service {os.path.realpath(self.data)}"], capture_output=True, text=True)
                  .stdout.split()) > 1:  # One that came too late is just ending.
            assert time.monotonic() < until
            time.sleep(0.05)
        return int(found[0]) if found else None

    def wait_until_gone(self, seconds: float = 20) -> None:
        until = time.monotonic() + seconds
        while self.service() is not None:
            assert time.monotonic() < until, "the service is still there"
            time.sleep(0.05)


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """One index for all tests that only read it."""
    root = tmp_path_factory.mktemp("agents")
    with tempfile.TemporaryDirectory(prefix="jr-", dir="/tmp") as run:
        terminal = Terminal(root, run)
        terminal.folder = write_files(root)
        terminal.indexed = terminal.run("index", str(terminal.folder))
        yield terminal
        if (service := terminal.service()) is not None:
            os.kill(service, signal.SIGTERM)
            terminal.wait_until_gone()


pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses signals and pgrep")


def test_index_from_a_folder_with_blanks_and_umlauts(shared):
    code, out, err = shared.indexed
    assert (code, json.loads(out)["counts"]["added"]) == (0, 5)
    assert "Starting the local search service" in err and "of 6: Büro Süd/Mietvertrag Müller.pdf" in err


def test_a_relative_path_is_meant_from_where_the_caller_stands(shared):
    done = subprocess.run([sys.executable, "-m", "app.cli", "index", FOLDER], capture_output=True, text=True, env=shared.env, cwd=shared.folder.parent)
    assert json.loads(done.stdout)["counts"]["unchanged"] == 5


def test_json_for_programs_text_for_people_and_messages_on_stderr(shared):
    body = shared.ask("search", "notice period of the lease", "--profile", "words")
    assert body["results"][0]["title"] == "Büro Süd/Mietvertrag Müller.pdf"
    code, out, _ = shared.run("--text", "search", "notice period of the lease", "--profile", "words")
    assert code == 0 and "\nEvidence: strong\n" in out and "pages 1 to 3 (printed i to 12)" in out
    citation = body["results"][0]["citation"]
    for command in (("find", "force majeure"), ("read", citation), ("cite", citation), ("status",), ("verify", citation, "--quote", "nope nope")):
        assert shared.run(*command, "--text")[1].strip()


def test_exit_codes(shared, tmp_path):
    assert shared.run("search", "lease", "--profile", "words")[0] == 0
    assert shared.run("search", "xylophone", "--profile", "words")[0] == 1
    assert shared.run("search", "lease", "--results", "0")[0] == 2
    wrong = shared.ask("search", "lease", "--colour", "red")
    assert wrong["exit_code"] == 2 and wrong["error"]["example"].startswith("jr-autorag search")
    nowhere = shared.ask("--data-dir", str(tmp_path / "none"), "status")
    assert (nowhere["exit_code"], nowhere["error"]["code"]) == (3, "no_index")
    assert not (tmp_path / "none").exists()


def test_the_key_of_an_app_that_asks_for_one(tmp_path):
    with tempfile.TemporaryDirectory(prefix="jr-", dir="/tmp") as run:
        terminal = Terminal(tmp_path, run)
        terminal.env.update(AUTORAG_AUTH_ENABLED="true", AUTORAG_API_KEYS="all-rights-key-1", AUTORAG_WRITE_KEYS="writing-key-12",
                            AUTORAG_READ_KEYS="reading-key-12")
        note = tmp_path / "note.txt"
        note.write_text("The parrot lives in the office.")
        assert terminal.ask("index", str(note))["error"]["code"] == "key_needed"
        assert terminal.ask("index", str(note), JR_AUTORAG_API_KEY="reading-key-12")["exit_code"] == 4
        assert terminal.ask("index", str(note), JR_AUTORAG_API_KEY="all-rights-key-1")["counts"]["added"] == 1
        assert terminal.ask("find", "parrot", JR_AUTORAG_API_KEY="all-rights-key-1")["total"] == 1
        assert terminal.ask("find", "parrot", JR_AUTORAG_API_KEY="reading-key-12")["error"]["code"] == "no_documents"  # Not theirs.
        note.write_text("The parrot has moved out.")
        assert terminal.ask("index", str(note), JR_AUTORAG_API_KEY="writing-key-12")["counts"]["failed"] == 1
        mine = tmp_path / "mine.txt"
        mine.write_text("The parrot of another key.")
        assert terminal.ask("index", str(mine), JR_AUTORAG_API_KEY="writing-key-12")["counts"]["added"] == 1
        mine.write_text("Replaced by the key with all rights.")
        assert terminal.ask("index", str(mine), JR_AUTORAG_API_KEY="all-rights-key-1")["counts"]["updated"] == 1
        os.kill(terminal.service(), signal.SIGTERM)
        terminal.wait_until_gone()


def test_many_questions_at_once(shared):
    lines = '{"question": "force majeure", "results": 1}\nlease\n{"question": "xylophone"}\n[1]\n{"question": "x", "colour": 1}\n'
    code, out, _ = shared.run("search", "--batch", "--profile", "words", stdin=lines)
    bodies = [json.loads(line) for line in out.splitlines()]
    assert [body["exit_code"] for body in bodies] == [0, 0, 1, 2, 2] and code == 2
    assert len(bodies[0]["results"]) == 1 and bodies[1]["question"] == "lease"


def test_an_answer_from_stdin(shared):
    citation = shared.ask("find", "Cats are welcome")["results"][0]["citation"]
    assert shared.ask("verify", "--answer", "-", stdin=f"They say “Cats are welcome” [{citation}].")["all_found"] is True


def test_two_calls_at_once_get_the_same_answer(shared):
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(lambda _: shared.run("search", "notice period", "--profile", "words")[1], range(4)))
    assert len(set(answers)) == 1 and json.loads(answers[0])["results"]


def test_two_calls_that_both_have_to_start_the_service(shared):
    shared.ready()
    os.kill(shared.service(), signal.SIGTERM)
    shared.wait_until_gone()
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda _: shared.run("find", "force majeure")[1], range(3)))
    assert len(set(answers)) == 1 and json.loads(answers[0])["total"] == 3


def test_a_killed_service_is_started_again(shared):
    before = shared.run("find", "force majeure")[1]
    killed = shared.service()
    os.kill(killed, signal.SIGKILL)
    shared.wait_until_gone()
    assert shared.run("find", "force majeure")[1] == before
    assert shared.service() not in (None, killed)


def test_only_this_user_can_reach_the_service(shared, monkeypatch, tmp_path):
    monkeypatch.setenv("JR_AGENT_RUN_DIR", shared.env["JR_AGENT_RUN_DIR"])
    shared.run("status")
    folder = run_dir()
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert stat.S_IMODE(Meeting(shared.data).socket_path.stat().st_mode) == 0o600
    open_to_all = tmp_path / "open"
    open_to_all.mkdir(mode=0o777)
    monkeypatch.setenv("JR_AGENT_RUN_DIR", str(open_to_all))
    assert stat.S_IMODE(run_dir().stat().st_mode) == 0o700


def test_without_unix_sockets_a_secret_is_needed(shared, tmp_path):
    long = tmp_path / ("a long folder name " * 5)
    long.mkdir()
    env = {"JR_AGENT_RUN_DIR": str(long)}
    shared.ready()
    os.kill(shared.service(), signal.SIGTERM)
    shared.wait_until_gone()
    assert shared.ask("find", "force majeure", **env)["total"] == 3
    saved = next(long.glob("*.port"))
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    with socket.create_connection(("127.0.0.1", json.loads(saved.read_text())["port"])) as line:
        line.sendall(json.dumps({"command": "status", "token": "guess"}).encode() + b"\n")
        assert json.loads(line.makefile().readline()) == {"refused": True}
    os.kill(shared.service(), signal.SIGTERM)
    shared.wait_until_gone()


@pytest.mark.asyncio
async def test_startup_does_not_count_as_idle_time(tmp_path, monkeypatch):
    from app.agent import door
    from app.services import ServiceContainer

    now = 1.0
    monkeypatch.setattr(door, "time", SimpleNamespace(monotonic=lambda: now))
    server = door.Door(Meeting(tmp_path))
    container = ServiceContainer(base_path=tmp_path)
    assert container.retrieval_engine.wait_for_models(10)
    now += 10
    try:
        await server.open(container)
        assert server.idle_for() == 0
        now += 0.5
        assert server.idle_for() == 0.5
    finally:
        await server.close()


def test_the_service_ends_when_nobody_asks(shared):
    if (service := shared.service()) is not None:
        os.kill(service, signal.SIGTERM)
        shared.wait_until_gone()
    shared.ready(JR_AGENT_IDLE_SECONDS="0.5")
    shared.wait_until_gone()


_WRITER = """
import sqlite3, sys
held = sqlite3.connect(sys.argv[1], isolation_level=None)
held.execute("PRAGMA journal_mode=WAL")
held.execute("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, turn INTEGER, filler TEXT)")
held.execute("BEGIN")
held.executemany("INSERT INTO rows (turn, filler) VALUES (0, ?)", [("x" * 3000,)] * 400)
held.execute("COMMIT")
print("ready", flush=True)
turn = 0
while True:
    turn += 1
    held.execute("BEGIN")
    held.execute("UPDATE rows SET turn = ? WHERE id = 1", (turn,))
    held.execute("UPDATE rows SET turn = turn + 1 WHERE id = ?", (2 + turn % 399,))
    held.execute("COMMIT")
    if turn % 10 == 0:
        held.execute("PRAGMA wal_checkpoint(TRUNCATE)")
"""


def _turns(database: Path) -> list[int]:
    with contextlib.closing(sqlite3.connect(database)) as held:
        assert held.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        return [turn for turn, in held.execute("SELECT turn FROM rows ORDER BY id")]


def test_a_copy_of_the_database_is_of_one_moment_while_another_process_writes(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    copy = shutil.copyfile
    monkeypatch.setattr(shutil, "copyfile", lambda *args, **more: (copy(*args, **more), time.sleep(0.02))[0])  # As with a large file.
    writer = subprocess.Popen([sys.executable, "-c", _WRITER, str(data / "documents.db")], stdout=subprocess.PIPE, text=True)
    try:
        assert writer.stdout.readline() == "ready\n"
        for _ in range(20):
            service._copy(data, tmp_path / "copy")
            first, *others = _turns(tmp_path / "copy" / "documents.db")
            assert first == sum(others)  # Each turn counts in both.
    finally:
        writer.kill()
        writer.wait()


def test_a_copy_from_a_closed_folder_is_made_again_when_somebody_wrote_meanwhile(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    database = data / "documents.db"

    def write(turn: int) -> None:
        data.chmod(0o700)
        with contextlib.closing(sqlite3.connect(database)) as held:
            held.execute("PRAGMA journal_mode=WAL")
            held.execute("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY, turn INTEGER, filler TEXT)")
            held.execute("DELETE FROM rows")
            held.executemany("INSERT INTO rows (turn, filler) VALUES (?, ?)", [(turn, "x" * 3000)] * (turn * 100))
            held.commit()
        data.chmod(0o500)

    copy, left = shutil.copyfile, [2]

    def written_meanwhile(source, target, **more):
        if Path(source) != database:
            return copy(source, target, **more)
        whole = database.read_bytes()
        Path(target).write_bytes(whole[:len(whole) // 2])
        if left:
            write(left.pop())
        with open(target, "ab") as out, open(source, "rb") as rest:
            rest.seek(len(whole) // 2)
            shutil.copyfileobj(rest, out)
        return target

    try:
        write(1)
        if os.access(data, os.W_OK):
            pytest.skip("this user may write everywhere")
        assert not list(data.glob("documents.db-*"))
        monkeypatch.setattr(shutil, "copyfile", written_meanwhile)
        service._copy(data, tmp_path / "copy")
        assert not left and _turns(tmp_path / "copy" / "documents.db") == [2] * 200
    finally:
        data.chmod(0o700)


def test_a_read_only_folder_without_a_network(shared, tmp_path):
    """As in a container that gets one shelf of documents and no internet."""
    before = shared.run("find", "force majeure")[1]
    if (service := shared.service()) is not None:
        os.kill(service, signal.SIGTERM)
        shared.wait_until_gone()
    held = {path: path.stat().st_mtime_ns for path in shared.data.rglob("*")}
    folders = [shared.data, *(path for path in shared.data.rglob("*") if path.is_dir())]
    offline = {"https_proxy": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9", "HF_HUB_OFFLINE": "1"}
    for path in [*held, shared.data]:
        path.chmod(0o500 if path.is_dir() else 0o400)
    try:
        if os.access(shared.data, os.W_OK):
            pytest.skip("this user may write everywhere")
        found = shared.run("find", "force majeure", **offline)[1]
        assert json.loads(found)["results"] == json.loads(before)["results"]  # The same citation ids as well.
        status = shared.ready()
        assert status["read_only"] is True and status["index"]["complete"] is True
        assert shared.ask("search", "notice period", "--profile", "words")["results"]
        refused = shared.ask("index", str(shared.folder))
        assert (refused["exit_code"], refused["error"]["code"]) == (4, "read_only")
        assert {path: path.stat().st_mtime_ns for path in shared.data.rglob("*")} == held
        os.kill(shared.service(), signal.SIGTERM)
        shared.wait_until_gone()
        assert not list(Path(shared.env["JR_AGENT_RUN_DIR"]).glob("*.copy"))
    finally:
        for path in folders:
            path.chmod(0o700)
        for path in held:
            if path.is_file():
                path.chmod(0o600)


def test_the_running_app_answers_and_takes_over_from_the_small_service(shared, monkeypatch):
    before = shared.run("find", "force majeure")[1]
    assert shared.service() is not None
    app = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "0", "--host", "127.0.0.1"], cwd=API, env=shared.env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in app.stdout:
            if "Application startup complete" in line:
                break
        shared.wait_until_gone()
        code, out, err = shared.run("find", "force majeure")
        assert out == before and "Starting" not in err and shared.service() is None
    finally:
        app.terminate()
        app.communicate(timeout=30)


def test_help_names_every_command_and_code(shared):
    code, out, _ = shared.run("--help")
    assert code == 0 and all(word in out for word in ("search", "find", "read", "verify", "cite", "status", "index", "schema", "mcp", "Exit codes"))
    assert "--profile" in shared.run("search", "--help")[1]
    assert json.loads(shared.run("schema")[1])["commands"]["search"]["arguments"]["required"] == ["question"]


def test_the_data_folder_of_the_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("JR_DATA_DIR", raising=False)
    assert default_data_dir().name == "data" and default_data_dir().parent in (API, API.parent)
    monkeypatch.setenv("JR_DATA_DIR", str(tmp_path))
    assert default_data_dir() == tmp_path


def test_an_option_of_the_shelves_can_be_a_word_to_find():
    from app.cli import _with_values

    assert _with_values(["find", "--", "--scans"]) == ["find", "--", "--scans"]
    assert _with_values(["shelf", "build", "--scans", "folder"]) == ["shelf", "build", "--scans=auto", "folder"]
    assert _with_values(["shelf", "build", "--scans", "quick", "--", "--scans"]) == ["shelf", "build", "--scans", "quick", "--", "--scans"]
