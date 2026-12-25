'use strict';
// The classical-ML frontend is a set of classic scripts loaded in this order by
// public/dashboard.html. Tests eval the concatenation so globals and the call
// graph match the browser exactly (no ESM/bundler).
const fs = require('fs');
const path = require('path');

const ROOT = path.join(__dirname, '..', '..');
const ML_FILES = [
  'public/ml.shared.js',
  'public/ml.dataset.js',
  'public/ml.pipeline.js',
  'public/ml.results.js',
  'public/ml.experiments.js',
  'public/ml_experiment.js',
];

function readMLSources() {
  return ML_FILES.map((f) => fs.readFileSync(path.join(ROOT, f), 'utf8')).join('\n');
}

module.exports = { ML_FILES, readMLSources };