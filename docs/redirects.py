"""Redirect superseded documentation paths within the version being built."""

import os
from pathlib import Path

REDIRECTS = {
    "api/sim": "api/simulators",
    **{
        f"api/{name}": "api/extensions"
        for name in ("operators", "sequence", "magnetization")
    },
    **{f"api/{name}": "api/applications" for name in ("estimators", "optim", "trains")},
    "developer-guide/internals/capabilities": "developer-guide/capabilities",
    "developer-guide/internals/description": "technical-reference/description",
    "developer-guide/internals/epg": "technical-reference/epg",
    "developer-guide/internals/index": "technical-reference/index",
    "developer-guide/internals/kernels": "technical-reference/kernels",
    "examples/applications": "examples/tours",
}


def write_redirects(app, exception):
    """Keep old latest URLs valid without adding obsolete pages to the sidebar."""
    if exception is not None or app.builder.name != "html":
        return
    root = Path(app.outdir)
    for old, new in REDIRECTS.items():
        path = root / (old + ".html")
        target = os.path.relpath(root / (new + ".html"), path.parent)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            f'<title>Page moved</title><link rel="canonical" href="{target}">'
            f'<meta http-equiv="refresh" content="0; url={target}">'
            f'<script>location.replace("{target}" + location.hash);</script>'
            f'</head><body><p><a href="{target}">Continue to the new page.</a></p></body></html>',
            encoding="utf-8",
        )
