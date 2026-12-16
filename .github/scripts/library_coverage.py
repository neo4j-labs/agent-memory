"""Combine one engine's library shards after library_shards.py has checked their JUnit results."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

from coverage import Coverage, CoverageData


def main(directory: Path) -> None:
    combined = Coverage(data_file=None)
    for manifest in directory.rglob("library-*-shard.json"):
        path = manifest.with_name("coverage.data")
        shard = CoverageData(basename=path, read_only=True)
        shard.read()
        if not shard.has_arcs() or not shard.measured_files():
            raise SystemExit(f"Missing line and branch coverage in {path}")
        combined.get_data().update(shard)

    combined.xml_report(outfile="coverage.xml")
    report = ET.parse("coverage.xml").getroot()
    print(f"Library coverage for Python 3.13 — {float(report.get('line-rate')):.2%} of lines, "
          f"{float(report.get('branch-rate')):.2%} of branches")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
