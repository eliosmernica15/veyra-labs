"""Build a self-contained offline Three.js mesh viewer for Streamlit."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

_BUNDLE = Path(__file__).resolve().parent / "vendor" / "veyra_three_viewer.min.js"


def viewer_html(geometry: Dict[str, Any]) -> str:
    """Validate numerical data before embedding it in an iframe document."""
    vertices, triangles = geometry.get("vertices"), geometry.get("triangles")
    if not isinstance(vertices, list) or not isinstance(triangles, list) or not 0 < len(vertices) <= 300000 or not 0 < len(triangles) <= 100000:
        raise ValueError("mesh must contain bounded vertices and triangles")
    for v in vertices:
        if not isinstance(v, (list, tuple)) or len(v) != 3 or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in v):
            raise ValueError("mesh vertices must be finite XYZ triples")
    for tri in triangles:
        if not isinstance(tri, (list, tuple)) or len(tri) != 3 or any(
                isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(vertices) for i in tri):
            raise ValueError("mesh faces must be valid index triples")
    data = json.dumps({"vertices": vertices, "triangles": triangles}, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    bundle = _BUNDLE.read_text(encoding="utf-8").replace("</script", "<\\/script")
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;height:100%;background:#101923;color:#dce8ef;font:13px system-ui,sans-serif}}
#viewport{{position:absolute;inset:0 0 42px 0}} canvas{{display:block;width:100%;height:100%}}
#bar{{position:absolute;bottom:0;left:0;right:0;height:42px;display:flex;align-items:center;gap:8px;padding:0 10px;box-sizing:border-box}}
button{{background:#294452;color:#fff;border:1px solid #4d7183;border-radius:5px;padding:5px 9px;cursor:pointer}}
#viewer-notice{{margin-left:auto;color:#adc2cc}}
</style></head><body><div id="viewport"></div><div id="bar">
<button id="reset" type="button">Reset view</button><button id="wire" type="button">Wireframe</button>
<span id="viewer-notice">Loading 3D viewer…</span></div>
<script id="mesh-data" type="application/json">{data}</script><script>{bundle}</script></body></html>'''
