/* Offline only: no browser, network, camera or motor is opened. */
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const L = require('../flying_probe_vision/static/workbench.js');
let passed = 0;
function test(name, fn) { fn(); passed++; console.log('PASS ' + name); }
const now = 1000000;
const machine = { connected: true, homed: true, command_synced: true, report_inches: false,
  initializing: false, homing: false, state: 'Idle', target: null, x: 121, y: 210 };
const camera = { running: true, error: null, width: 1920, height: 1080 };
const center = { reference_id: 'fresh-id', reference_url: '/api/head/center/reference.png?reference_id=fresh-id',
  reference_expires_at: now / 1000 + 120, reference_purpose: 'centering', prepared: true, phase: 'ready' };
test('machine must be homed, stationary and report verified millimetres', () => {
  assert.equal(L.machineReady(machine), true);
  for (const bad of [{ homed: false }, { command_synced: false }, { report_inches: null }, { report_inches: true },
    { state: 'Run' }, { target: [122, 210, 1500] }, { homing: true }, { connected: false }, { x: NaN }]) {
    assert.equal(L.machineReady({ ...machine, ...bad }), false);
  }
});
test('USB connection alone does not claim a usable controller', () => {
  assert.equal(L.machineReady({ ...machine, state: 'Unknown', command_synced: false, report_inches: null }), false);
});
test('responding controller with unconfirmed units is not described as unresponsive', () => {
  const pending = { ...machine, homed: false, report_inches: null };
  assert.equal(L.controllerDisplay(pending, true).label, '控制器 单位待确认');
  assert.equal(L.machineReady(pending), false);
  assert.equal(L.controllerDisplay({ ...pending, report_inches: true }, true).label, '控制器 单位不匹配');
});
test('controller initialization and command timeout have distinct messages', () => {
  assert.equal(L.controllerDisplay({ ...machine, initializing: true, report_inches: null }, true).label, '控制器 初始化中');
  const timedOut = L.controllerDisplay({ ...machine, command_synced: false, msg: '指令超时: M5' }, true);
  assert.equal(timedOut.label, '控制器 通信未同步');
  assert.equal(timedOut.message, '指令超时: M5');
});
test('verified controller progresses to homing while stale state stays offline', () => {
  assert.equal(L.controllerDisplay({ ...machine, homed: false }, true).label, '运动机构 待回零');
  assert.equal(L.controllerDisplay(machine, true).label, '运动机构 在线');
  assert.equal(L.controllerDisplay(machine, false).label, '运动机构 离线');
  assert.equal(L.controllerDisplay({ ...machine, connected: false }, true).label, '运动机构 离线');
});
test('a stale or failed camera is not ready', () => {
  assert.equal(L.cameraReady(camera), true);
  for (const bad of [{ running: false }, { error: 'USB disconnected' }, { width: 0 }]) assert.equal(L.cameraReady({ ...camera, ...bad }), false);
});
test('calibration point selection cannot use a centering image', () => {
  assert.equal(L.referenceValid(center, 'calibrate', now), false);
  assert.equal(L.referenceValid(center, 'center', now), true);
});
test('centering cannot use a calibration image, even if prepared is true', () => {
  const d = { ...center, reference_purpose: 'calibration', phase: 'target_ready' };
  assert.equal(L.referenceValid(d, 'center', now), false);
  assert.equal(L.referenceValid(d, 'calibrate', now), true);
});
test('observation mode never accepts a reference for movement', () => assert.equal(L.referenceValid(center, 'observe', now), false));
test('null, expired and nonfinite reference deadlines are rejected', () => {
  for (const bad of [{ reference_id: null }, { reference_url: null }, { reference_expires_at: now / 1000 },
    { reference_expires_at: null }, { reference_expires_at: NaN }, { prepared: false }]) {
    assert.equal(L.referenceValid({ ...center, ...bad }, 'center', now), false);
  }
});
const mapping = { ready: true, revision: 7, resolution: [1920, 1080] };
test('a click on the live global view needs a ready mapping for the same camera resolution', () => {
  assert.equal(L.globalTargetReady(mapping, camera), true);
  assert.equal(L.globalTargetReady({ ...mapping, resolution: [1280, 720] }, camera), false);
  assert.equal(L.globalTargetReady({ ...mapping, revision: null }, camera), false);
});
test('global click-to-move is never armed after calibration or camera loss', () => {
  assert.equal(L.globalTargetReady({ ...mapping, ready: false }, camera), false);
  assert.equal(L.globalTargetReady(null, camera), false);
  assert.equal(L.globalTargetReady(mapping, { ...camera, running: false }), false);
  assert.equal(L.globalTargetReady(mapping, null), false);
});
test('global click-to-move works on the live view, stays on after a move and sends the current mapping', () => {
  const dir = path.join(__dirname, '../flying_probe_vision/static');
  const html = fs.readFileSync(path.join(dir, 'workbench.html'), 'utf8');
  const js = fs.readFileSync(path.join(dir, 'workbench.js'), 'utf8');
  assert.match(html, /id="globalTarget"[^>]*disabled/);
  assert.doesNotMatch(html, /globalCapture|globalReference/);
  assert.match(js, /motionAction\('global_move', \{ px: g\.point, resolution: mapping\.resolution, revision: mapping\.revision/);
  // Only a stop, the settings dialog or the button itself leave the mode; a move does not.
  const motion = js.slice(js.indexOf('async function motionAction'), js.indexOf('async function needleAction'));
  assert.doesNotMatch(motion, /observeAll\(\)|globalMode = 'observe'/);
});
test('landscape image in a square panel maps center correctly and excludes letterbox', () => {
  const rect = { left: 20, top: 40, width: 800, height: 800 };
  assert.deepEqual(L.pointFromClient(420, 440, rect, 1920, 1080), [960, 540]);
  assert.equal(L.pointFromClient(420, 80, rect, 1920, 1080), null);
  assert.equal(L.pointFromClient(420, 800, rect, 1920, 1080), null);
});
test('portrait viewport and nonzero page offsets preserve image coordinates', () => {
  const rect = { left: 100, top: 600, width: 450, height: 300 };
  assert.deepEqual(L.pointFromClient(325, 750, rect, 1280, 720), [640, 360]);
  assert.equal(L.pointFromClient(100, 600, rect, 1280, 720), null);
});
test('zoomed and translated layer maps to the original pixels, not the screen size', () => {
  const rect = { left: -200, top: -50, width: 1600, height: 900 };
  assert.deepEqual(L.pointFromClient(600, 400, rect, 1280, 720), [640, 360]);
  assert.deepEqual(L.pointFromClient(200, 175, rect, 1280, 720), [320, 180]);
});
test('right/bottom boundary and uninitialised image cannot become coordinates', () => {
  const rect = { left: 0, top: 0, width: 1280, height: 720 };
  assert.equal(L.pointFromClient(1280, 360, rect, 1280, 720), null);
  assert.equal(L.pointFromClient(640, 720, rect, 1280, 720), null);
  assert.equal(L.pointFromClient(0, 0, rect, 0, 0), null);
});
const gesture = { id: 1, mode: 'center', key: 'ref1', x: 30, y: 40, dragged: false };
const up = { type: 'pointerup', pointerId: 1, clientX: 31, clientY: 41 };
test('only the same pointer, reference and explicit mode can finish a click', () => {
  assert.equal(L.validGesture(gesture, up, 'center', 'ref1'), true);
  assert.equal(L.validGesture(gesture, up, 'calibrate', 'ref1'), false);
  assert.equal(L.validGesture(gesture, up, 'center', 'ref2'), false);
  assert.equal(L.validGesture(gesture, { ...up, pointerId: 2 }, 'center', 'ref1'), false);
});
test('dragging, cancellation and returning a drag to its start do not move', () => {
  assert.equal(L.validGesture({ ...gesture, dragged: true }, up, 'center', 'ref1'), false);
  assert.equal(L.validGesture(gesture, { ...up, clientX: 60 }, 'center', 'ref1'), false);
  assert.equal(L.validGesture(gesture, { ...up, type: 'pointercancel' }, 'center', 'ref1'), false);
});
test('all directly referenced UI controls exist and IDs are unique', () => {
  const dir = path.join(__dirname, '../flying_probe_vision/static');
  const html = fs.readFileSync(path.join(dir, 'workbench.html'), 'utf8');
  const js = fs.readFileSync(path.join(dir, 'workbench.js'), 'utf8');
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  assert.equal(ids.length, new Set(ids).size, 'duplicate HTML IDs');
  for (const m of js.matchAll(/\$\('([^']+)'\)/g)) assert(ids.includes(m[1]), 'missing #' + m[1]);
  assert.match(html, /id="settingsStop"/);
  assert.match(html, /<iframe[^>]+id="settingsFrame"[^>]+hidden/);
  assert.doesNotMatch(html, /<iframe[^>]+\bsrc=/, 'settings iframe must not open at startup');
});
test('saved calibration keeps centering available while the phase is idle', () => {
  const d = { ...center, phase: 'idle', prepared: true };
  assert.equal(L.referenceValid(d, 'center', now), true);
  assert.equal(L.referenceValid({ ...d, reference_id: null }, 'center', now), false);
});
test('workbench live views use the preview streams and never take click pixels from them', () => {
  const dir = path.join(__dirname, '../flying_probe_vision/static');
  const html = fs.readFileSync(path.join(dir, 'workbench.html'), 'utf8');
  const js = fs.readFileSync(path.join(dir, 'workbench.js'), 'utf8');
  assert.match(html, /id="globalVideo" src="\/stream_global\.mjpg\?preview=1"/);
  assert.match(html, /id="headVideo" src="\/stream\.mjpg\?preview=1"/);
  assert.match(js, /'\/stream\.mjpg' : '\/stream_global\.mjpg'\) \+ '\?preview=1/);
  assert.doesNotMatch(js, /Video'\)\.natural(Width|Height)/);
  for (const id of ['headDiagnose', 'calibrationInfo', 'repeatabilityInfo']) assert.match(html, new RegExp('id="' + id + '"'));
  assert.match(js, /\/api\/head\/center\/' \+ action/);
  assert.match(js, /headAction\('repeatability', \{ clearance_confirmed: true \}\)/);
});
test('tip offset controls exist and call the head centring actions', () => {
  const dir = path.join(__dirname, '../flying_probe_vision/static');
  const html = fs.readFileSync(path.join(dir, 'workbench.html'), 'utf8');
  const js = fs.readFileSync(path.join(dir, 'workbench.js'), 'utf8');
  for (const id of ['tipMark', 'tipViewMark', 'tipRecord', 'tipReset', 'tipView', 'tipGo', 'tipBadge', 'tipInfo', 'tipOffset'])
    assert.match(html, new RegExp('id="' + id + '"'));
  for (const action of ['tip_mark', 'tip_view', 'tip_go', 'tip_record', 'tip_reset']) assert.match(js, new RegExp("headAction\\('" + action + "'"));
  assert.match(js, /headAction\('tip_view', body\)/);
});
test('a moved global camera can be recalibrated from the page without jogging', () => {
  const dir = path.join(__dirname, '../flying_probe_vision/static');
  assert.match(fs.readFileSync(path.join(dir, 'workbench.html'), 'utf8'), /id="globalRefresh"[^>]*hidden/);
  const js = fs.readFileSync(path.join(dir, 'workbench.js'), 'utf8');
  assert.match(js, /request\('\/api\/global\/wizard\/refresh', 'POST'/);
  assert.match(js, /mapping\.refreshable/);
});
test('needle controls and the three limits are on the page and use the needle endpoints', () => {
  const dir = path.join(__dirname, '../flying_probe_vision/static');
  const html = fs.readFileSync(path.join(dir, 'workbench.html'), 'utf8');
  const js = fs.readFileSync(path.join(dir, 'workbench.js'), 'utf8');
  for (const id of ['needleUp', 'needleDown', 'needleTopGo', 'needleStopGo', 'needleNote', 'needleInfo', 'needleTop', 'needlePcb', 'needleFloor', 'needleClear', 'needleLimits', 'needleAutoRaise', 'needleAutoRaiseNote'])
    assert.match(html, new RegExp('id="' + id + '"'));
  assert.match(html, /id="needleAutoRaise"[^>]*type="checkbox"|type="checkbox"[^>]*id="needleAutoRaise"/);
  assert.match(js, /needleLimit\(\{ auto_raise: want \}\)/);
  assert.match(js, /needle\.auto_raise !== false/);
  for (const name of ['top', 'pcb', 'floor']) assert.match(html, new RegExp('data-needle-set="' + name + '"'));
  for (const name of ['pcb', 'floor']) assert.match(html, new RegExp('data-needle-lower="' + name + '"'));
  assert.match(js, /request\('\/api\/workbench\/needle', 'POST', mm \? \{ direction, mm \} : \{ direction \}/);
  assert.match(js, /request\('\/api\/workbench\/needle_limit', 'POST', body/);
  // The XY step buttons and the needle step buttons must not share a selector.
  assert.doesNotMatch(html, /data-step="[^"]*"[^>]*data-needle-step/);
});
console.log(`${passed}/${passed} workbench UI checks passed; no hardware commands sent.`);
