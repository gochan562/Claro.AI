'use strict';
// Server exposure / CSRF regression tests:
//   - cross-site form POSTs and cross-site GETs are rejected on /api/*
//   - same-origin browser and local CLI requests still work
//   - side-effecting /api/stream-logs and /api/zerogpu-stream are POST-only
//   - urlencoded parser is gone (form bodies are not parsed)
//   - HOST defaults to 127.0.0.1, explicit loopback HOST works, non-loopback
//     HOST is refused before binding (no auth boundary exists)
const assert = require('assert');
const http = require('http');
const net = require('net');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const ROOT = path.join(__dirname, '..');
const app = require(path.join(ROOT, 'server.js'));

function request(port, opts = {}) {
  const method = opts.method || 'GET';
  const reqPath = opts.path || '/';
  const headers = { ...(opts.headers || {}) };
  const body = opts.body;
  return new Promise((resolve, reject) => {
    const req = http.request({ host: '127.0.0.1', port, method, path: reqPath, headers }, (res) => {
      let data = '';
      res.setEncoding('utf8');
      res.on('data', (chunk) => { data += chunk; });
      res.on('end', () => resolve({ status: res.statusCode, headers: res.headers, body: data }));
    });
    req.on('error', reject);
    if (body !== undefined) req.write(body);
    req.end();
  });
}

function spawnServer(env) {
  const child = spawn(process.execPath, [path.join(ROOT, 'server.js')], {
    cwd: ROOT,
    env,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let output = '';
  const exited = new Promise((resolve) => child.on('exit', (code, signal) => resolve({ code, signal })));
  const listening = new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`server did not start: ${output}`)), 15000);
    const onData = (chunk) => {
      output += chunk.toString();
      const m = /listening on http:\/\/\S+:(\d+)/.exec(output);
      if (m) {
        clearTimeout(timer);
        resolve(Number(m[1]));
      }
    };
    child.stdout.on('data', onData);
    child.stderr.on('data', (chunk) => { output += chunk.toString(); });
    child.once('exit', (code) => {
      if (!/listening on http:\/\//.test(output)) {
        clearTimeout(timer);
        reject(new Error(`server exited (${code}) before listening: ${output}`));
      }
    });
  });
  return { child, listening, exited, getOutput: () => output };
}

function connectOnce(host, port) {
  return new Promise((resolve, reject) => {
    const socket = net.connect({ host, port });
    const timer = setTimeout(() => {
      socket.destroy();
      const err = new Error('connect timeout');
      err.code = 'ETIMEDOUT';
      reject(err);
    }, 1500);
    socket.once('connect', () => {
      clearTimeout(timer);
      socket.destroy();
      resolve();
    });
    socket.once('error', (err) => {
      clearTimeout(timer);
      reject(err);
    });
  });
}

function spawnRefused(env) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [path.join(ROOT, 'server.js')], {
      cwd: ROOT,
      env,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let output = '';
    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      reject(new Error(`non-loopback server did not exit: ${output}`));
    }, 10000);
    child.stdout.on('data', (chunk) => { output += chunk.toString(); });
    child.stderr.on('data', (chunk) => { output += chunk.toString(); });
    child.once('error', reject);
    child.once('exit', (code) => {
      clearTimeout(timer);
      resolve({ code, output });
    });
  });
}

async function main() {
  // ── API guard tests (in-process) ──────────────────────────────────────
  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  const port = server.address().port;
  const sameOrigin = `http://127.0.0.1:${port}`;
  try {
    // Legitimate local CLI requests: no Origin, no Sec-Fetch-Site.
    let r = await request(port, { path: '/api/gpu-config' });
    assert.strictEqual(r.status, 200, 'local CLI GET must be allowed');
    assert.ok(JSON.parse(r.body).provider, 'gpu-config response intact');
    console.log('✓ 1. local CLI GET allowed (no browser headers)');

    r = await request(port, {
      method: 'POST',
      path: '/api/train/stop',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    assert.strictEqual(r.status, 400, 'local CLI POST reaches the route');
    assert.ok(/job_id is required/.test(JSON.parse(r.body).error));
    console.log('✓ 2. local CLI POST allowed (no browser headers)');

    // Legitimate same-origin browser requests.
    r = await request(port, {
      path: '/api/gpu-config',
      headers: { 'Sec-Fetch-Site': 'same-origin', Origin: sameOrigin },
    });
    assert.strictEqual(r.status, 200, 'same-origin browser GET must be allowed');

    r = await request(port, {
      path: '/api/gpu-config',
      headers: { 'Sec-Fetch-Site': 'same-origin' },
    });
    assert.strictEqual(r.status, 200, 'same-origin browser GET (no Origin) must be allowed');

    r = await request(port, {
      method: 'POST',
      path: '/api/train/stop',
      headers: {
        'Content-Type': 'application/json',
        Origin: sameOrigin,
        'Sec-Fetch-Site': 'same-origin',
      },
      body: '{}',
    });
    assert.strictEqual(r.status, 400, 'same-origin browser POST reaches the route');
    assert.ok(/job_id is required/.test(JSON.parse(r.body).error));
    console.log('✓ 3. same-origin browser GET + POST allowed');

    // Cross-site GETs (e.g. <img src> or fetch from an evil page).
    r = await request(port, {
      path: '/api/storage/stats',
      headers: { 'Sec-Fetch-Site': 'cross-site' },
    });
    assert.strictEqual(r.status, 403, 'cross-site GET must be blocked');
    assert.strictEqual(JSON.parse(r.body).code, 'cross_site_blocked');

    r = await request(port, {
      path: '/api/storage/stats',
      headers: { Origin: 'https://evil.example' },
    });
    assert.strictEqual(r.status, 403, 'cross-origin GET (Origin only) must be blocked');
    assert.strictEqual(JSON.parse(r.body).code, 'origin_not_allowed');

    r = await request(port, {
      path: '/api/storage/stats',
      headers: { Origin: 'http://localhost:3000', 'Sec-Fetch-Site': 'same-site' },
    });
    assert.strictEqual(r.status, 403, 'same-site cross-origin GET must be blocked');
    console.log('✓ 4. cross-site and cross-origin GETs rejected (403)');

    // Cross-site form POSTs (classic CSRF; no CORS preflight).
    const formHeaders = { 'Content-Type': 'application/x-www-form-urlencoded' };
    r = await request(port, {
      method: 'POST',
      path: '/api/storage/cleanup',
      headers: { ...formHeaders, Origin: 'https://evil.example', 'Sec-Fetch-Site': 'cross-site' },
      body: 'category=temp&dry_run=1',
    });
    assert.strictEqual(r.status, 403, 'cross-site form POST must be blocked');
    assert.strictEqual(JSON.parse(r.body).code, 'cross_site_blocked');

    r = await request(port, {
      method: 'POST',
      path: '/api/storage/cleanup',
      headers: { ...formHeaders, Origin: 'https://evil.example' },
      body: 'category=temp&dry_run=1',
    });
    assert.strictEqual(r.status, 403, 'cross-origin form POST (Origin only) must be blocked');
    assert.strictEqual(JSON.parse(r.body).code, 'origin_not_allowed');

    r = await request(port, {
      method: 'POST',
      path: '/api/storage/cleanup',
      headers: { ...formHeaders, 'Sec-Fetch-Site': 'cross-site' },
      body: 'category=temp&dry_run=1',
    });
    assert.strictEqual(r.status, 403, 'cross-site form POST (Sec-Fetch-Site only) must be blocked');
    assert.strictEqual(JSON.parse(r.body).code, 'cross_site_blocked');

    r = await request(port, {
      method: 'POST',
      path: '/api/storage/cleanup',
      headers: { ...formHeaders, Origin: 'null', 'Sec-Fetch-Site': 'cross-site' },
      body: 'category=temp&dry_run=1',
    });
    assert.strictEqual(r.status, 403, 'Origin: null must be blocked');
    console.log('✓ 5. cross-site form POSTs rejected (403)');

    // Global urlencoded parser removed: same-origin form body is ignored,
    // not parsed into job_id, and does not crash the handler.
    r = await request(port, {
      method: 'POST',
      path: '/api/train/stop',
      headers: {
        ...formHeaders,
        Origin: sameOrigin,
        'Sec-Fetch-Site': 'same-origin',
      },
      body: 'job_id=from-form-body',
    });
    assert.strictEqual(r.status, 400, 'form body must not be parsed');
    assert.ok(/job_id is required/.test(JSON.parse(r.body).error), 'handler validates empty body');
    console.log('✓ 6. urlencoded parser removed (form body not parsed)');

    // Side-effecting stream endpoints are POST-only.
    r = await request(port, {
      path: '/api/stream-logs?code=' + encodeURIComponent('print(1)'),
    });
    assert.ok(r.status === 404 || r.status === 405, `GET /api/stream-logs must not run code (got ${r.status})`);
    assert.ok(!String(r.headers['content-type'] || '').includes('text/event-stream'));

    r = await request(port, {
      path: '/api/zerogpu-stream?req=' + encodeURIComponent('{"model_id":"org/model"}'),
    });
    assert.ok(r.status === 404 || r.status === 405, `GET /api/zerogpu-stream must not run (got ${r.status})`);
    assert.ok(!String(r.headers['content-type'] || '').includes('text/event-stream'));

    r = await request(port, {
      path: '/api/stream-logs?code=x',
      headers: { 'Sec-Fetch-Site': 'cross-site' },
    });
    assert.strictEqual(r.status, 403, 'cross-site GET to former stream endpoint blocked');
    console.log('✓ 7. GET /api/stream-logs and /api/zerogpu-stream no longer execute');

    // Same-origin browser POST works on both converted SSE endpoints.
    r = await request(port, {
      method: 'POST',
      path: '/api/stream-logs',
      headers: {
        'Content-Type': 'application/json',
        Origin: sameOrigin,
        'Sec-Fetch-Site': 'same-origin',
      },
      body: JSON.stringify({ code: '' }),
    });
    assert.strictEqual(r.status, 200, 'POST /api/stream-logs same-origin allowed');
    assert.ok(String(r.headers['content-type'] || '').startsWith('text/event-stream'));
    assert.ok(r.body.includes('event: done'), 'SSE done event emitted');

    r = await request(port, {
      method: 'POST',
      path: '/api/zerogpu-stream',
      headers: {
        'Content-Type': 'application/json',
        Origin: sameOrigin,
        'Sec-Fetch-Site': 'same-origin',
      },
      body: '{}',
    });
    assert.strictEqual(r.status, 200, 'POST /api/zerogpu-stream same-origin allowed');
    assert.ok(String(r.headers['content-type'] || '').startsWith('text/event-stream'));
    assert.ok(r.body.includes('event: done'), 'SSE done event emitted');
    console.log('✓ 8. POST stream endpoints work for same-origin browser');
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }

  // ── Network binding tests (real server processes) ─────────────────────
  const baseEnv = { ...process.env };
  delete baseEnv.HOST;
  delete baseEnv.PORT;

  // Default: binds 127.0.0.1 and is reachable locally.
  const def = spawnServer({ ...baseEnv, PORT: '0' });
  try {
    const defPort = await def.listening;
    const r = await request(defPort, { path: '/api/gpu-config' });
    assert.strictEqual(r.status, 200, 'default-bound server serves local requests');
    assert.ok(/127\.0\.0\.1/.test(def.getOutput()), 'default bind address is 127.0.0.1');
    console.log('✓ 9. default HOST binds 127.0.0.1 and serves requests');

    const lan = Object.values(os.networkInterfaces()).flat()
      .find((i) => i && i.family === 'IPv4' && !i.internal);
    if (lan) {
      let connected = false;
      try {
        await connectOnce(lan.address, defPort);
        connected = true;
      } catch (_) {
        // expected: nothing listens on the LAN address
      }
      assert.strictEqual(connected, false, `server must not accept connections on ${lan.address}`);
      console.log(`✓ 10. default bind is loopback-only (${lan.address} refused)`);
    } else {
      console.log('✓ 10. default bind loopback-only (no non-loopback IPv4 interface to probe)');
    }
  } finally {
    def.child.kill('SIGTERM');
    await def.exited;
  }

// Explicit loopback HOST is accepted.
  const exp = spawnServer({ ...baseEnv, PORT: '0', HOST: '127.0.0.1' });
  try {
    const expPort = await exp.listening;
    const r = await request(expPort, { path: '/api/gpu-config' });
    assert.strictEqual(r.status, 200, 'explicit HOST=127.0.0.1 serves requests');
    console.log('✓ 11. explicit HOST=127.0.0.1 accepted');
  } finally {
    exp.child.kill('SIGTERM');
    await exp.exited;
  }

  // ── Origin / reverse-proxy policy (real server processes) ────────────
  async function withConfiguredServer(env, fn) {
    const s = spawnServer({ ...baseEnv, PORT: '0', ...env });
    try {
      const port = await s.listening;
      await fn(port);
    } finally {
      s.child.kill('SIGTERM');
      await s.exited;
    }
  }

  // Explicitly configured HTTPS origin is allowed; a mismatched origin is 403;
  // a same-origin request (Host-based) still passes.
  await withConfiguredServer({ FRONTEND_ORIGIN: 'https://app.example.com' }, async (port) => {
    let r = await request(port, {
      path: '/api/gpu-config',
      headers: { Origin: 'https://app.example.com', 'Sec-Fetch-Site': 'same-origin' },
    });
    assert.strictEqual(r.status, 200, 'configured HTTPS origin must be allowed');

    r = await request(port, {
      path: '/api/gpu-config',
      headers: { Origin: 'https://evil.example', 'Sec-Fetch-Site': 'same-origin' },
    });
    assert.strictEqual(r.status, 403, 'mismatched origin must be 403');
    assert.strictEqual(JSON.parse(r.body).code, 'origin_not_allowed');

    const same = `http://127.0.0.1:${port}`;
    r = await request(port, {
      path: '/api/gpu-config',
      headers: { Origin: same, 'Sec-Fetch-Site': 'same-origin' },
    });
    assert.strictEqual(r.status, 200, 'same-origin request must be allowed');
    console.log('✓ 12. configured HTTPS origin allowed; mismatched 403; same-origin allowed');
  });

  // Behind a trusted proxy, X-Forwarded-Proto/Host establish the public HTTPS
  // origin for the same-origin check (TRUST_PROXY=1, explicit).
  await withConfiguredServer(
    { FRONTEND_ORIGIN: 'http://localhost:5000', TRUST_PROXY: '1' },
    async (port) => {
      const r = await request(port, {
        path: '/api/gpu-config',
        headers: {
          Host: 'internal:8080',
          'X-Forwarded-Host': 'app.example.com',
          'X-Forwarded-Proto': 'https',
          Origin: 'https://app.example.com',
          'Sec-Fetch-Site': 'same-origin',
        },
      });
      assert.strictEqual(r.status, 200, 'trusted proxy HTTPS origin must be allowed');
      console.log('✓ 13. reverse-proxy HTTPS origin allowed under TRUST_PROXY=1');
    });

  // Without trusted proxy config, forwarded headers alone must NOT bypass the
  // allowlist (no unrestricted proxy trust).
  await withConfiguredServer({ FRONTEND_ORIGIN: 'http://localhost:5000' }, async (port) => {
    const r = await request(port, {
      path: '/api/gpu-config',
      headers: {
        Host: 'internal:8080',
        'X-Forwarded-Host': 'app.example.com',
        'X-Forwarded-Proto': 'https',
        Origin: 'https://app.example.com',
        'Sec-Fetch-Site': 'same-origin',
      },
    });
    assert.strictEqual(r.status, 403, 'untrusted forwarded headers must not bypass origin policy');
    console.log('✓ 14. untrusted forwarded headers do not bypass origin policy');
  });

  // Blanket proxy trust is refused at startup.
  const badProxy = await spawnRefused({ ...baseEnv, PORT: '0', TRUST_PROXY: 'true' });
  assert.notStrictEqual(badProxy.code, 0, 'TRUST_PROXY=true must be refused');
  assert.ok(/TRUST_PROXY/.test(badProxy.output), 'refusal should name TRUST_PROXY');
  console.log('✓ 15. TRUST_PROXY=true/unrestricted refused at startup');

  // Non-loopback HOST is refused: no auth boundary exists.
  const bad = await spawnRefused({ ...baseEnv, PORT: '0', HOST: '0.0.0.0' });
  assert.notStrictEqual(bad.code, 0, 'non-loopback HOST must exit non-zero');
  assert.ok(/non-loopback/i.test(bad.output), `refusal message expected, got: ${bad.output}`);
  console.log('✓ 16. non-loopback HOST refused without an auth boundary');

  console.log('\nAll server exposure / CSRF regression tests passed.');
}

main().catch((e) => { console.error('TEST FAILED:', e); process.exit(1); });
