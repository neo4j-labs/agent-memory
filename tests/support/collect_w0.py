"""Collect the pytest node IDs selected by the W0 exit marker."""

import json
import sys
from pathlib import Path

import pytest


class CollectNodeIds:
    def __init__(self, manifest: Path) -> None:
        self.manifest = manifest

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        self.manifest.write_text(json.dumps([item.nodeid for item in session.items]))


if __name__ == "__main__":
    manifest = Path(sys.argv[1])
    raise SystemExit(pytest.main(["--collect-only", "-q", "-m", "w0_exit"], plugins=[CollectNodeIds(manifest)]))
