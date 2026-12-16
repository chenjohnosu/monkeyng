"""Write the published provenance JSON Schema to docs/provenance.schema.json.

Run ``python scripts/export_provenance_schema.py`` after changing the provenance models;
``--check`` exits 1 if the committed file is out of date.
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
SCHEMA_PATH = REPO_ROOT / "docs" / "provenance.schema.json"

from monkey_core.provenance_bundle import provenance_schema  # noqa: E402


def schema_text() -> str:
    """Return the schema as the exact text stored in docs/provenance.schema.json."""
    return json.dumps(provenance_schema(), indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    """Write the schema file, or with --check report whether it is current."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if the file is out of date",
    )
    args = parser.parse_args(argv)
    text = schema_text()
    if args.check:
        stored = SCHEMA_PATH.read_text(encoding="utf-8") if SCHEMA_PATH.is_file() else ""
        if stored != text:
            print(f"{SCHEMA_PATH} is out of date; run scripts/export_provenance_schema.py")
            return 1
        print(f"{SCHEMA_PATH} is current")
        return 0
    SCHEMA_PATH.write_text(text, encoding="utf-8")
    print(f"Wrote {SCHEMA_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
