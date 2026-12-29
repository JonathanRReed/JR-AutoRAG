"""The search layer for agents: one core, reached from the command line and as an MCP server. No language model anywhere."""

import os

SMALL_SERVICE = "JR_AGENT_SERVICE"


def is_small_service() -> bool:
    """True in the service that the command line starts when the app does not run."""
    return os.environ.get(SMALL_SERVICE) == "1"
