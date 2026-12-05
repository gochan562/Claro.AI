// Spawned by csp.test.js with BYOK_ALLOWED_ENDPOINT_ORIGINS set; prints the
// resulting CSP connect-src and /api/gpu-config byok origins as JSON.
process.env.PORT = '0';
const app = require('../server.js');
const server = app.listen(0, '127.0.0.1', async () => {
  const port = server.address().port;
  const http = require('http');
  const get = (p) => new Promise((resolve, reject) => {
    http.get({ host: '127.0.0.1', port, path: p }, (res) => {
      resolve({ headers: res.headers });
      res.resume();
    }).on('error', reject);
  });
  try {
    const page = await get('/');
    const cfgRaw = await new Promise((resolve, reject) => {
      http.get({ host: '127.0.0.1', port, path: '/api/gpu-config' }, (res) => {
        let b = '';
        res.on('data', (d) => { b += d; });
        res.on('end', () => resolve(b));
      }).on('error', reject);
    });
    const cfg = JSON.parse(cfgRaw);
    console.log(JSON.stringify({
      csp: page.headers['content-security-policy'],
      gpuConfigByokOrigins: (cfg.byok && cfg.byok.allowedEndpointOrigins) || null,
    }));
  } finally {
    server.close();
  }
});
