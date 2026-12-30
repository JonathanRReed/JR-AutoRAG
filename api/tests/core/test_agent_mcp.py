"""The MCP server, talked to by the official client library, gives letter for letter what the command line prints."""
from __future__ import annotations

import asyncio
import json
import os
import signal
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from test_agent_service import shared  # noqa: F401

pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses signals and pgrep")


def with_client(terminal, talk, *options: str):
    async def run():
        server = StdioServerParameters(command=sys.executable, args=["-m", "app.cli", "mcp", *options], env=terminal.env)
        async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            return await asyncio.wait_for(talk(session), 60)

    return asyncio.run(run())


def test_both_doors_give_the_same_body(shared):  # noqa: F811
    citation = shared.ask("find", "notice period")["results"][0]["citation"]
    calls = [
        ("search", {"question": "notice period of the lease", "profile": "words", "results": 2},
         ["search", "notice period of the lease", "--profile", "words", "-n", "2"]),
        ("search", {"question": "xylophone", "profile": "words"}, ["search", "xylophone", "-p", "words"]),
        ("search", {"question": "lease", "results": 0}, ["search", "lease", "-n", "0"]),
        ("find", {"words": "force majeure", "type": ["docx"]}, ["find", "force majeure", "--type", "docx"]),
        ("read", {"place": citation}, ["read", citation]),
        ("verify", {"citation": citation, "quote": "six months"}, ["verify", citation, "--quote", "six months"]),
        ("cite", {"citation": citation, "style": "markdown"}, ["cite", citation, "--style", "markdown"]),
        ("status", {}, ["status"]),
    ]

    async def talk(session):
        return [await session.call_tool(name, args) for name, args, _ in calls]

    for (name, _, command), result in zip(calls, with_client(shared, talk), strict=True):
        code, out, _ = shared.run(*command)
        assert result.content[0].text + "\n" == out, name
        assert len(result.content) == 1 and result.model_dump()["is_error"] is (code > 1)


def test_a_question_that_is_too_long_is_refused_at_both_doors(shared):  # noqa: F811
    async def talk(session):
        return await session.call_tool("search", {"question": "lease " * 1667, "profile": "words"})

    code, out, _ = shared.run("search", "lease " * 1667, "--profile", "words")
    error = json.loads(out)["error"]
    assert code == 2 and error["field"] == "question" and "10,002" in error["message"] and "At most 10,000 characters" in error["hint"]
    assert with_client(shared, talk).content[0].text + "\n" == out
    assert shared.ask("search", ("lease " * 1667)[:10_000], "--profile", "words")["results"]


def test_the_tools_are_few_and_index_only_on_request(shared):  # noqa: F811
    async def talk(session):
        return {tool.name: tool for tool in (await session.list_tools()).tools}

    tools = with_client(shared, talk)
    assert list(tools) == ["search", "find", "read", "verify", "cite", "status"]
    assert "does not mean that the document supports the claim" in tools["verify"].description
    more = with_client(shared, talk, "--allow-index")
    assert set(more) - set(tools) == {"index"}

    async def index(session):
        return await session.call_tool("index", {"paths": [str(shared.folder)]})

    assert json.loads(with_client(shared, index, "--allow-index").content[0].text)["counts"]["unchanged"] == 5

    async def refused(session):
        with pytest.raises(Exception, match="Start the server with --allow-index"):
            await index(session)

    with_client(shared, refused)


def test_calls_at_once_and_a_killed_service(shared):  # noqa: F811
    async def talk(session):
        first = await asyncio.gather(*(session.call_tool("find", {"words": "force majeure"}) for _ in range(6)))
        os.kill(shared.service(), signal.SIGKILL)
        return [*first, await session.call_tool("find", {"words": "force majeure"})]

    texts = {result.content[0].text for result in with_client(shared, talk)}
    assert len(texts) == 1 and json.loads(texts.pop())["total"] == 3
