const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = readFileSync(path.join(__dirname, '../static/index.html'), 'utf8');
const script = html.split('<script>')[1].split('/* ---------- sessions ---------- */')[0];

function fixture({ failModule = false } = {}) {
  const sockets = [], nodes = [], tracks = [], timers = [];
  const elements = new Map();
  const context = vm.createContext({
    location: { host: 'localhost' },
    document: {
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, {
          classList: {add() {}, remove() {}}, appendChild() {},
        });
        return elements.get(id);
      },
      createElement() { return {}; },
    },
    WebSocket: class {
      readyState = 1;
      events = [];
      constructor() { sockets.push(this); }
      send(value) { this.events.push(typeof value === 'string' ? JSON.parse(value).type : value); }
    },
    navigator: {mediaDevices: {async getUserMedia() {
      const track = {stopped: false, stop() { this.stopped = true; }};
      tracks.push(track);
      return { getTracks: () => [track] };
    }}},
    window: { AudioContext: class {
      createMediaStreamSource() { return { connect() {} }; }
      async close() {}
      audioWorklet = { async addModule() { if (failModule) throw Error('test'); }};
    }},
    AudioWorkletNode: class {
      port = {};
      constructor() { nodes.push(this); }
      disconnect() {}
    },
    URL, Blob, setTimeout: fn => timers.push(fn),
  });
  vm.runInContext(script + '\nconnect();', context);
  sockets[0].onopen();
  return {context, sockets, nodes, tracks, timers, click: () => elements.get('talkBtn').onclick()};
}

test('start/end precede subsequent PCM; queued old callbacks do not send', async () => {
  const f = fixture();
  await Promise.all([f.click(), f.click()]);
  assert.equal(f.nodes.length, 1);
  const oldCallback = f.nodes[0].port.onmessage;
  oldCallback({data: 'old'.split('')});
  await f.click();
  assert.ok(f.tracks[0].stopped);
  assert.equal(f.nodes[0].port.onmessage, null);
  await f.click();
  oldCallback({data: ['late']});
  f.nodes[1].port.onmessage({data: ['fresh']});
  assert.deepEqual(f.sockets[0].events, ['capture_start', ['o','l','d'],
    'capture_end', 'capture_start', ['fresh']]);
});

test('reconnect binds the lesson before resuming active capture', async () => {
  const f = fixture();
  vm.runInContext("currentSession = {id:'lesson-A'};", f.context);
  await f.click();
  f.sockets[0].readyState = 3;
  f.sockets[0].onclose();
  f.timers[0]();
  f.sockets[1].onopen();
  f.nodes[0].port.onmessage({data: ['fresh']});
  assert.deepEqual(f.sockets[1].events, ['bind', 'capture_start', ['fresh']]);
});

test('worklet setup failure stops the acquired microphone without emitting start', async () => {
  const f = fixture({ failModule: true });
  await f.click();
  assert.equal(f.tracks.length, 1);
  assert.ok(f.tracks[0].stopped);
  assert.deepEqual(f.sockets[0].events, []);
});
