// Build all WFE apps first. CPU-only URL contracts; no network or model execution.
import assert from 'node:assert/strict';
for (const app of ['audio', 'image', 'model3d']) {
  const {here} = await import(`../../dist/wfe/${app}/src/api.js`);
  const cases = [
    ['/v1/images/files/a.png', 'internal_api/files/a.png'],
    ['v1/audio/files/a.wav', 'internal_api/files/a.wav'],
    ['https://example.invalid/v1/model3d/files/a.glb', 'internal_api/files/a.glb'],
    ['http://example.invalid/open/model/v1/images/files/a.png', 'internal_api/files/a.png'],
    ['/open/model/internal_api/files/a.png', 'internal_api/files/a.png'],
    ['/v1/audio/voices/a.wav', 'internal_api/voices/a.wav'],
    ['https://example.invalid/open/model/v1/audio/voices/a.wav', 'internal_api/voices/a.wav'],
    ['internal_api/files/a%20b.png', 'internal_api/files/a%20b.png'],
    ['data:image/png;base64,UE5H', 'data:image/png;base64,UE5H'],
    ['blob:https://example.invalid/123', 'blob:https://example.invalid/123'],
    ['', ''],
  ];
  for (const [input, expected] of cases) assert.equal(here(input), expected, `${app}: ${input}`);
  for (const base of ['http://localhost:18086/', 'http://localhost:8000/open/model/']) {
    assert.equal(new URL(here('/v1/images/files/a.png'), base).href, base + 'internal_api/files/a.png');
  }
}
console.log('PASS: canonical file/voice links, prefixed worker URLs, direct/frontdoor resolution, inline results');
