"""Export the OpenAPI (Swagger) specification to docs/openapi.json.

    PYTHONPATH=src python scripts/export_openapi.py
"""

from __future__ import annotations

import json
from pathlib import Path

from classops.api.main import app

OUT = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"

if __name__ == "__main__":
    OUT.write_text(json.dumps(app.openapi(), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"written {OUT} ({len(app.openapi()['paths'])} paths)")
