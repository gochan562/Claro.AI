'use strict';
// CSP connect-src regression test: the Model Cell fetches the Hugging Face
// Hub API (https://huggingface.co/api/models) directly from the browser, so
// connect-src must allow it. Guards against regressions that re-block the
// fetch with only `connect-src 'self' ...jsdelivr`.
//
// Asserts against the live Helmet response header (not the source text):
//   - connect-src includes 'self', https://cdn.jsdelivr.net (Pyodide),
//     and https://huggingface.co (Model Cell Hub API)
//   - connect-src contains no `*`
//   - default-src 'self' and the existing script-src origins are intact
const assert = require('assert');
const http = require('http');
const path = require('path');

const app = require('../server.js');

function getHeader(port, path) {
  return new Promise((resolve, reject) => {
    http.get({ host: '127.0.0.1', port, path }, (res) => {
      res.resume();
      res.on('end', () => resolve(res.headers));
    }).on('error', reject);
  });
}

function directiveValue(csp, name) {
  const m = String(csp || '').split(';').map((s) => s.trim())
    .find((s) => s === name || s.startsWith(name + ' '));
  assert(m, `CSP header must contain a ${name} directive: ${csp}`);
  return m.slice(name.length).trim();
}

async function main() {
  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  try {
    const port = server.address().port;
    const headers = await getHeader(port, '/');
    const csp = headers['content-security-policy'];
    assert(csp, 'server must emit a Content-Security-Policy header');

    const connect = directiveValue(csp, 'connect-src').split(/\s+/);
    for (const origin of ["'self'", 'https://cdn.jsdelivr.net', 'https://huggingface.co',
                          'https://api.runpod.ai']) {
      assert(connect.includes(origin), `connect-src must include ${origin} (got: ${connect.join(' ')})`);
    }
    assert(!connect.includes('*'), `connect-src must not use * (got: ${connect.join(' ')})`);
    console.log(`✓ connect-src allows Hub API + RunPod BYOK: ${connect.join(' ')}`);

    const def = directiveValue(csp, 'default-src').split(/\s+/);
    assert(def.includes("'self'"), 'default-src must keep \'self\'');
    console.log('✓ default-src keeps \'self\'');

    const script = directiveValue(csp, 'script-src').split(/\s+/);
    for (const origin of ["'self'", "'wasm-unsafe-eval'", 'https://cdn.jsdelivr.net', 'https://cdnjs.cloudflare.com']) {
      assert(script.includes(origin), `script-src must keep ${origin} (got: ${script.join(' ')})`);
    }
    assert(!script.includes("'unsafe-eval'"), 'script-src must not broaden to unsafe-eval');
    console.log('✓ script-src intact (wasm-unsafe-eval, no unsafe-eval)');
  } finally {
    server.close();
  }

  // ── BYOK endpoint origin policy: BYOK_ALLOWED_ENDPOINT_ORIGINS widens
  // connect-src with exactly the configured origins (never a wildcard) and
  // /api/gpu-config reports the same list back to the UI.
  {
    const { spawn } = require('child_process');
    const child = spawn(process.execPath, [path.join(__dirname, 'csp_env_probe.js')], {
      env: { ...process.env, BYOK_ALLOWED_ENDPOINT_ORIGINS: 'https://api.example.com, http://localhost:11434, not-a-url, javascript:alert(1)' },
      encoding: 'utf8',
    });
    const out = await new Promise((resolve, reject) => {
      let buf = '';
      child.stdout.on('data', (d) => { buf += d; });
      child.stderr.on('data', (d) => { buf += d; });
      child.on('close', (code) => resolve({ code, buf }));
      child.on('error', reject);
    });
    assert.strictEqual(out.code, 0, `env probe failed: ${out.buf}`);
    const result = JSON.parse(out.buf.trim().split('\n').filter(Boolean).pop());
    const csp = result.csp.split(';').map((s) => s.trim())
      .find((s) => s === 'connect-src' || s.startsWith('connect-src '));
    const connect = csp.slice('connect-src'.length).trim().split(/\s+/);
    assert(connect.includes('https://api.example.com'), `configured origin in CSP: ${connect.join(' ')}`);
    assert(connect.includes('http://localhost:11434'), 'second configured origin in CSP');
    assert(!connect.includes('not-a-url') && !connect.includes('javascript:alert(1)'),
      'invalid origins are filtered out');
    assert(!connect.includes('*'), 'policy never degrades to *');
    assert.deepStrictEqual(result.gpuConfigByokOrigins, ['https://api.example.com', 'http://localhost:11434'],
      '/api/gpu-config reports the same allowlist');
    console.log('✓ BYOK endpoint origin policy: explicit env allowlist reaches CSP + gpu-config');
  }

  console.log('\nAll CSP connect-src tests passed.');
}

main().catch((e) => { console.error('TEST FAILED:', e); process.exit(1); });
