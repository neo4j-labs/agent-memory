"""Check the Google advisor lock at the version its Docker image can install."""

import shutil
import subprocess
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from .consumers import GOOGLE, SDK, read_consumer_version
from .evidence import version_tuple


def check_lock(root: Path) -> None:
    """Keep all current dependency metadata, even during a pending SDK release."""
    backend = GOOGLE / "backend"
    published = read_consumer_version(root)
    version_tuple(published)
    manifest = (root / "pyproject.toml").read_text()
    expected = tomllib.loads(manifest)
    project = expected["project"]
    if project["name"] != SDK:
        raise ValueError("Expected the SDK checkout at the repository root")

    # The backend's editable path points four levels up. Mirror that layout
    # without modifying the checkout or resolving the as-yet-unpublished SDK.
    current = project["version"]
    projected = manifest.replace(f'version = "{current}"', f'version = "{published}"', 1)
    project["version"] = published
    if tomllib.loads(projected) != expected:
        raise ValueError("Could not isolate the SDK version in pyproject.toml")

    with TemporaryDirectory() as directory:
        scratch = Path(directory)
        (scratch / "pyproject.toml").write_text(projected)
        (scratch / backend).mkdir(parents=True)
        for name in (".python-version", "pyproject.toml", "uv.lock"):
            shutil.copyfile(root / backend / name, scratch / backend / name)
        subprocess.run(["uv", "lock", "--check"], cwd=scratch / backend, check=True)


if __name__ == "__main__":
    check_lock(Path.cwd())
