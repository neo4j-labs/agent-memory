"""Resolve documentation edits against a pinned checkout and accepted predecessors."""

from dataclasses import dataclass
from pathlib import Path

from .consumers import allowed_content

ROOT = "docs/modules/ROOT/"
NAV = ROOT + "nav.adoc"


class MissingPrerequisite(ValueError):
    """An edit cannot run on this prefix or verification runner."""


@dataclass(frozen=True)
class Replacement:
    """Exact excerpt and whole file on either side of one replacement."""

    key: str
    path: str
    inherited: bool
    group: str
    start: int
    before: str
    after: str
    original: str | None
    content: str

    @property
    def prefix(self):
        return self.content[self.content.rfind("\n", 0, self.start) + 1 : self.start]

    @property
    def suffix(self):
        return self.content[self.start + len(self.after) :].partition("\n")[0]


@dataclass(frozen=True)
class ResolvedEdit:
    change: dict
    files: tuple[Replacement, ...]

    @property
    def paths(self):
        return [file.path for file in self.files]


class EditPlan:
    """Keep the pinned starting text and ordered deltas for accepted edits only."""

    def __init__(self, root: Path, context: dict, changes: list[dict]):
        self.root = root
        self.evidence = context["evidence"]
        self.pins = context["pins"]
        self.pinned: dict[str, str | None] = dict(self.pins)
        self.inherited = {edit["id"] for edit in changes[: len(context["inherited"])]}
        self.edits: dict[str, ResolvedEdit] = {}
        self.latest: dict[str, Replacement] = {}

        ids = {"pins"}
        for change in changes:
            key = change["id"]
            if key in ids or change["group"] not in {"existing", "new"}:
                raise ValueError(f"invalid or duplicate change: {key}")
            ids.add(key)

    def content(self, path):
        if path in self.latest:
            return self.latest[path].content
        if path in self.pinned:
            return self.pinned[path]
        file = self.root / path
        return file.read_bytes().decode() if file.exists() else None

    def resolve(self, change, *, env=None) -> ResolvedEdit:
        """Resolve without advancing the prefix until the caller accepts this edit."""
        missing = [d for d in change.get("depends_on", []) if d not in self.edits]
        if env is not None:
            missing.extend(name for name in change.get("requires", []) if not env.get(name))
        if missing:
            raise MissingPrerequisite(", ".join(missing))
        if not change["evidence"] or not set(change["evidence"]) <= set(self.evidence["changes"]):
            raise ValueError("cite released changes")
        files = {}
        key = change["id"]
        for part in change["files"]:
            path, before, after = part["path"], part["before"], part["after"]
            file = self.root / path
            if not allowed_content(path) or path in files or file.resolve() != file:
                raise ValueError("invalid or duplicate content path")
            original = self.content(path)
            group = change["group"]
            if original is not None:
                start = original.find(before)
                if not before or start < 0 or original.find(before, start + 1) >= 0:
                    raise ValueError("supply an exact unique source excerpt")
                content = original[:start] + after + original[start + len(before) :]
                # Keep extensions with the commit that introduced the page.
                if path in self.latest and self.latest[path].group == "new":
                    group = "new"
            elif before != "" or group != "new" or not isinstance(after, str):
                raise ValueError("unexpected new file")
            else:
                start = 0
                content = after
            files[path] = Replacement(
                key, path, key in self.inherited, group, start, before, after, original, content
            )
        if change["group"] == "new":
            _lesson(change, self.evidence, files)
        return ResolvedEdit(change, tuple(f for f in files.values() if f.original != f.content))

    def accept(self, edit: ResolvedEdit):
        if not edit.files:
            raise ValueError("no changes")
        self.edits[edit.change["id"]] = edit
        for file in edit.files:
            self.pinned.setdefault(file.path, file.original)
            self.latest[file.path] = file

    def checked_paths(self):
        if self.pins:
            yield "pins", list(self.pins)
        for key, edit in self.edits.items():
            yield key, edit.paths

    def replacements(self):
        for edit in self.edits.values():
            yield from edit.files


def _lesson(edit, evidence, files):
    features = {f["text"]: f["evidence"] for f in evidence["features"]}
    if not set(edit["evidence"]).intersection(features.get(edit["feature"], [])):
        raise ValueError("cite the reviewed major feature")
    (program,) = [p for p in files if p.startswith(ROOT + "examples/") and p.endswith(".py")]
    (page,) = [
        p for p, file in files.items() if p.startswith(ROOT + "pages/") and file.original is None
    ]
    target = page.removeprefix(ROOT + "pages/")
    index = ROOT + "pages/" + target.split("/")[0] + "/index.adoc"
    example = program.removeprefix(ROOT + "examples/")
    if (
        files[program].original is not None
        or f"include::example${example}[]" not in files[page].content
        or Path(program).name not in edit["command"]
        or any(
            not edit[key].strip() or edit[key] not in files[page].content
            for key in ("setup", "command", "outcome")
        )
        or any(p not in files or f"xref:{target}[" not in files[p].content for p in (index, NAV))
    ):
        raise ValueError("supply a new program, setup, command, outcome, page and navigation")
