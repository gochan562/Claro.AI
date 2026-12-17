'use strict';
// Regression guard for the unsafe model-config inspection path:
// configuration inspection must never opt into remote repository code.
// Model *loading* may still pass trust_remote_code for custom-code repos,
// but AutoConfig inspection must use raw config.json metadata or trusted
// built-in config classes only.
const assert = require('assert');
const fs = require('fs');
const path = require('path');

const root = path.join(__dirname, '..');
const guarded = [
  'hf_loader/model_inspector.py',
  'hf_loader/notebook_builder.py',
  'space/backend.py',
  'public/dashboard-app.js',
];

for (const rel of guarded) {
  const src = fs.readFileSync(path.join(root, rel), 'utf8');
  assert(
    !/AutoConfig\.from_pretrained\([^)]*trust_remote_code\s*=\s*True/.test(src),
    `${rel} must never call AutoConfig.from_pretrained with trust_remote_code=True`
  );
  console.log(`✓ ${rel}: no AutoConfig inspection with trust_remote_code=True`);
}

const inspector = fs.readFileSync(path.join(root, 'hf_loader/model_inspector.py'), 'utf8');
assert(
  inspector.includes('_read_raw_config'),
  'inspector must read raw config.json metadata for custom-code repos'
);
assert(
  inspector.includes('trust_remote_code=False'),
  'inspector must pin built-in AutoConfig to trust_remote_code=False'
);
console.log('✓ model_inspector.py: raw metadata + built-in AutoConfig only');

const builder = fs.readFileSync(path.join(root, 'hf_loader/notebook_builder.py'), 'utf8');
assert(
  builder.includes('AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=False)'),
  'generated loader cell must inspect with built-in AutoConfig only'
);
assert(
  builder.includes('_read_raw_config'),
  'generated loader cell must read raw config.json metadata for custom code'
);
console.log('✓ notebook_builder.py: generated loader inspection is safe');

const frontend = fs.readFileSync(path.join(root, 'public/dashboard-app.js'), 'utf8');
assert(
  frontend.includes('config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=False)'),
  'fallback loader cell must inspect with built-in AutoConfig only'
);
assert(
  frontend.includes('read_raw_config'),
  'fallback loader cell must read raw config.json metadata for custom code'
);
console.log('✓ dashboard-app.js: fallback loader inspection is safe');

console.log('\nAll model-inspection security checks passed (' + (guarded.length + 3) + ' checks).');
