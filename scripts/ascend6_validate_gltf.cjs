// Independent Khronos glTF validator. Requires gltf-validator on NODE_PATH.
// Each argument is a local .gltf or .glb file. Outputs machine-readable JSON.
const fs = require('fs');
const path = require('path');
const validator = require('gltf-validator');

(async () => {
  const reports = {};
  for (const filename of process.argv.slice(2)) {
    const bytes = new Uint8Array(fs.readFileSync(filename));
    const result = await validator.validateBytes(bytes, { uri: path.basename(filename), maxIssues: 1000 });
    reports[path.basename(filename)] = {
      errors: result.issues.numErrors, warnings: result.issues.numWarnings,
      infos: result.issues.numInfos, hints: result.issues.numHints,
      messages: result.issues.messages,
    };
  }
  process.stdout.write(JSON.stringify({version: validator.version(), files: reports}));
})().catch(error => { console.error(error); process.exit(1); });
