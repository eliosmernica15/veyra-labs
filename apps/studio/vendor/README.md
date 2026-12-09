# Offline 3D viewer bundle

`veyra_three_viewer.min.js` is built from `../viewer_src.js`, Three.js 0.180.0
and its OrbitControls. Three.js is MIT-licensed; the complete upstream license
is included as `THREE_LICENSE.txt`. No CDN is contacted at runtime.

Rebuild from the repository root (Node/npm are build-time tools only):

```bash
npm install --prefix .cache/ascend6-ui --no-save --no-audit --no-fund three@0.180.0 esbuild@0.25.5
NODE_PATH=.cache/ascend6-ui/node_modules .cache/ascend6-ui/node_modules/.bin/esbuild \
  apps/studio/viewer_src.js --bundle --minify --format=iife \
  --outfile=apps/studio/vendor/veyra_three_viewer.min.js
# Remove trailing whitespace from generated GLSL shader lines.
python3 - <<'PY'
from pathlib import Path
p = Path('apps/studio/vendor/veyra_three_viewer.min.js')
p.write_bytes(b'\n'.join(line.rstrip(b' \t') for line in p.read_bytes().split(b'\n')))
PY
sha256sum apps/studio/vendor/veyra_three_viewer.min.js
```

The checked-in bundle SHA-256 is
`fec1aa80b2a295486123ed7fae57794716f5b34f652c669106dbec3d7273ece2`.
This records the build used in testing; npm dependencies and browser/validator
binaries in `.cache` are not committed.
