"""Validate the ADR Markdown without opening a database."""

import re
import shutil
from datetime import date
from pathlib import Path

import pytest
import yaml

NOTES = Path(__file__).resolve().parents[1] / "docs/adr/ADR"

# Only these decisions at 20645c86 lack both fields and a Reason. Remove with #509.
LEGACY = set("""
0001 0002 0003 0004 0005 0006 0007 0008 0009 0012 0013 0014 0016 0025 0026 0047 0053 0059 0062 0065
0066 0069 0073 0074 0075 0076 0077 0078 0080 0081 0082 0083 0084 0085 0088 0089 0091 0092 0093 0094
0095 0097 0098 0099 0100 0101 0102 0103 0105 0106 0108 0109 0110 0111 0112 0113 0114 0117 0118 0121
0122 0123 0124 0125 0128 0129 0136 0141 0143 0144 0147 0153 0154 0157 0158 0163 0164 0165 0166 0167
0168 0169 0170 0171 0172 0173 0174 0175 0176 0177 0178 0179 0180 0181 0182 0183 0184 0185 0186 0187
0188 0189 0190 0191 0192 0193 0194 0195 0196 0197 0198 0200 0201 0202 0203 0204 0205 0206 0207 0208
0210 0212 0213 0214 0215 0216 0217 0218 0219 0220 0221 0222 0223 0224 0225 0226 0227 0228 0229 0230
0231 0232 0233 0234 0235 0236 0237 0238 0239 0240 0241 0242 0243 0244 0245 0246 0247 0248 0249 0250
0251 0252 0253 0254 0255 0256 0257 0258 0259 0260 0261 0262 0263 0264 0265 0266 0267 0268 0269 0270
0271 0273 0274 0275 0277 0278 0279 0280 0281 0282 0283 0284 0285 0286 0287 0288 0289 0290 0291 0292
0300 0301 0304 0305 0306 0308 0336 0337 0338 0339 0340 0341 0342 0343 0344 0345 0346 0347 0348 0349
0350 0351 0352 0353 0354 0355 0356 0357 0358 0359 0360 0361 0362 0363 0364
""".split())


def check_decision(path: Path, fields: dict, body: str) -> None:
    keys = fields.keys() & {"decided", "decided_by"}
    if fields["status"] == "proposed":
        assert not keys, f"{path}: decision fields on a proposal"
        return

    reason = re.search(r"^## Reason[ \t]*\n(.*?)(?=^#|\Z)", body, re.M | re.S)
    if path.stem in LEGACY and not keys and not reason:
        return

    decided = fields.get("decided")
    assert isinstance(decided, str), f"{path}: missing or unquoted decided"
    if decided != "not recorded":
        try:
            assert date.fromisoformat(decided).isoformat() == decided, f"{path}: expected YYYY-MM-DD"
        except ValueError as error:
            raise AssertionError(f"{path}: invalid decided date {decided!r}") from error
    assert fields.get("decided_by") in {"maintainer", "not recorded"}, f"{path}: invalid decided_by"
    assert reason and re.search(r"\w", re.sub(r"<!--.*?-->", "", reason[1], flags=re.S)), (
        f"{path}: missing or empty ## Reason"
    )


def check_vault(directory: Path) -> None:
    statuses = {}
    effective, pending = set(), set()
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{path}: missing frontmatter"
        header, body = text[4:].split("\n---\n", 1)
        fields = yaml.safe_load(header)
        name, status = fields["name"], fields["status"]
        assert name not in statuses, f"{path}: duplicate ID {name}"
        assert name == path.stem and re.fullmatch(r"[0-9]{4}", name), f"{path}: invalid name {name}"
        assert fields["type"] == "ADR", f"{path}: invalid type"
        assert status in {"proposed", "accepted", "superseded", "rejected"}, f"{path}: invalid status"
        assert fields["availability"] in {"implemented", "planned", "historical"}, f"{path}: invalid availability"
        statuses[name] = status
        check_decision(path, fields, body)

        for target in re.findall(r"\[\[ADR/([^\]]*)\]\]", text):
            assert re.fullmatch(r"[0-9]{4}", target) and (directory / f"{target}.md").is_file(), (
                f"{path}: broken wiki link to {target}"
            )
        for link in re.findall(r"\]\(([^)\s#]+\.md)(?:#[^)]*)?\)", body):
            target = Path(link)
            if "://" not in link and (target.stem.isdigit() or "ADR" in target.parts or "/" not in link):
                resolved = (directory / link).resolve()
                assert resolved.parent == directory.resolve() and resolved.is_file(), (
                    f"{path}: broken relative ADR link to {link}"
                )

        for link in fields.get("SUPERSEDES", []):
            match = re.fullmatch(r"\[\[ADR/([0-9]{4})\]\]", link)
            assert match, f"{path}: invalid SUPERSEDES link {link}"
            if status in {"accepted", "superseded"}:
                effective.add(match[1])
            else:
                pending.add((name, match[1]))

    assert statuses, "empty vault"
    for target in effective:
        assert statuses[target] == "superseded", f"{target}: accepted replacement requires superseded"
    # The maintainer accepted 0453 in #509. Its status in the vault still awaits that correction.
    for source, target in pending - {("0453", "0352")}:
        if target not in effective:
            assert statuses[target] != "superseded", f"{target}: replacement {source} has not been accepted"


def test_adr_vault():
    check_vault(NOTES)


DECISION = """---
type: ADR
name: "0000"
title: "Example"
status: accepted
decided: "2026-12-13"
decided_by: maintainer
area: storage
availability: planned
REFINES:
  - "[[ADR/0001]]"
---

## Decision

Refine [ADR 0001](0001.md).

## Reason

No reason recorded.

## Evidence

See the maintainer's ruling.
"""


@pytest.mark.parametrize(
    ("original", "replacement", "error"),
    [
        ("[[ADR/0001]]", "[[ADR/9999]]", "broken wiki link"),
        ("(0001.md)", "(../ADR/9999.md#decision)", "broken relative ADR link"),
        ("type: ADR", "type: Decision", "invalid type"),
        ('name: "0000"', 'name: "000"', "invalid name"),
        ("availability: planned", "availability: unknown", "invalid availability"),
        ("status: accepted", "status: unknown", "invalid status"),
        ("status: accepted", "status: proposed", "decision fields on a proposal"),
        ('decided: "2026-12-13"', "", "missing or unquoted decided"),
        ('"2026-12-13"', "2026-12-13", "missing or unquoted decided"),
        ("2026-12-13", "2026-02-29", "invalid decided date"),
        ("decided_by: maintainer", "", "invalid decided_by"),
        ("decided_by: maintainer", "decided_by: agent", "invalid decided_by"),
        ("## Reason", "## Context", "empty ## Reason"),
        ("No reason recorded.", "   ", "empty ## Reason"),
        ("No reason recorded.", "<!-- TODO -->", "empty ## Reason"),
        ("REFINES:", "SUPERSEDES:", "accepted replacement requires superseded"),
    ],
)
def test_invalid_note(tmp_path, original, replacement, error):
    notes = shutil.copytree(NOTES, tmp_path / "ADR")
    (notes / "0000.md").write_text(DECISION.replace(original, replacement), encoding="utf-8")
    with pytest.raises(AssertionError, match=error):
        check_vault(notes)


def test_duplicate_id(tmp_path):
    notes = shutil.copytree(NOTES, tmp_path / "ADR")
    shutil.copyfile(notes / "0001.md", notes / "9999.md")
    with pytest.raises(AssertionError, match="duplicate ID 0001"):
        check_vault(notes)


def test_proposal_does_not_supersede(tmp_path):
    notes = shutil.copytree(NOTES, tmp_path / "ADR")
    proposal = DECISION.replace("REFINES:", "SUPERSEDES:").replace(
        'status: accepted\ndecided: "2026-12-13"\ndecided_by: maintainer', "status: proposed"
    )
    (notes / "0000.md").write_text(proposal.split("## Reason")[0], encoding="utf-8")
    check_vault(notes)
    previous = notes / "0001.md"
    text = previous.read_text(encoding="utf-8")
    previous.write_text(text.replace("status: accepted", "status: superseded"), encoding="utf-8")
    with pytest.raises(AssertionError, match="replacement 0000 has not been accepted"):
        check_vault(notes)
