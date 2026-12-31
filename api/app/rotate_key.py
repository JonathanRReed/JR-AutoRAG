"""Hand the documents of an API key to the key that replaces it.

Documents are owned by a name made from the key, so a new key can't read what
the old one added. Stop the API, then run this with both keys in the environment,
not on the command line where other users and the shell history see them:

    AUTORAG_OLD_KEY=... AUTORAG_NEW_KEY=... uv run python -m app.rotate_key

Then put the new key in place of the old one and start the API again.
"""

from __future__ import annotations

import os
import sys

from .core.auth import key_id
from .core.document_acl import get_acl_store


def main() -> int:
    old, new = os.environ.get("AUTORAG_OLD_KEY", "").strip(), os.environ.get("AUTORAG_NEW_KEY", "").strip()
    if not old or not new or old == new:
        print("Set AUTORAG_OLD_KEY and AUTORAG_NEW_KEY to two different keys.", file=sys.stderr)
        return 2
    changed = get_acl_store().reassign(key_id(old), key_id(new))
    print(f"{changed} document rules now name the new key.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
