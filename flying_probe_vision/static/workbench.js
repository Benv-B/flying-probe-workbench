/* A single workbench. Camera previews are passive until an explicit mode is chosen. */
(function (root) {
  'use strict';
  const finitePair = a => Array.isArray(a) && a.length === 2 && a.every(Number.isFinite);
  const samePair = (a, b) => finitePair(a) && finitePair(b) && a.every((v, i) => v === b[i]);
  function machineReady(m) {
    return !!(m && m.connected === true && m.homed === true && m.command_synced === true &&
      m.report_inches === false && !m.initializing && !m.homing && m.state === 'Idle' && m.target == null &&
      Number.isFinite(m.x) && Number.isFinite(m.y));
  }
  function controllerDisplay(m, isFresh) {
    if (!isFresh || !m || !m.connected) return { label: '运动机构 离线', state: '离线',
      message: '运动服务或控制器未连接，请检查连接。', hint: '请先恢复运动控制连接，再进行标定或定位。' };
    if (!m.command_synced) return { label: '控制器 通信未同步', state: '未就绪',
      message: m.error || m.msg || '控制器指令未获确认，可先停止复位。', hint: '指令通信尚未恢复，暂不能回零或移动。' };
    if (m.initializing) return { label: '控制器 初始化中', state: '初始化中',
      message: '正在确认控制模式和坐标单位，请稍候。', hint: '等待控制器初始化完成，再进行回零。' };
    if (m.report_inches !== false) return { label: m.report_inches === true ? '控制器 单位不匹配' : '控制器 单位待确认', state: '未就绪',
      message: m.report_inches === true ? '控制器正在按英寸报告坐标，需恢复毫米设置。' : '控制器已连接，尚未确认坐标报告单位。',
      hint: '坐标单位确认前，回零和移动保持禁用。' };
    return { label: m.homed ? '运动机构 在线' : '运动机构 待回零',
      state: m.homing ? '回零中' : m.state === 'Run' ? '移动中' : m.state === 'Idle' ? '空闲' : m.state || '未就绪',
      message: m.msg || '', hint: !m.homed ? '机器待回零；画面可正常观察。' : '设备已连接。先全局粗定位，再使用近焦画面居中。' };
  }
  function cameraReady(c) {
    return !!(c && c.running === true && !c.error && Number.isFinite(c.width) && c.width > 0 && Number.isFinite(c.height) && c.height > 0);
  }
  function referenceValid(d, mode, now) {
    if (!d || !d.reference_id || !d.reference_url || !Number.isFinite(d.reference_expires_at) || now >= d.reference_expires_at * 1000) return false;
    return mode === 'calibrate' ? d.reference_purpose === 'calibration' && ['selecting', 'target_ready'].includes(d.phase)
      : mode === 'center' && d.reference_purpose === 'centering' && d.prepared === true;
  }
  function globalReferenceValid(ref, mapping, camera, now) {
    return !!(ref && ref.loaded && now < ref.expires && mapping && mapping.ready === true &&
      mapping.revision === ref.revision && samePair(mapping.resolution, ref.size) &&
      cameraReady(camera) && samePair([camera.width, camera.height], ref.size));
  }
  // rect is the transformed image-layer bounds. object-fit:contain letterboxing is excluded.
  function imageGeometry(rect, width, height) {
    if (!(width > 0 && height > 0 && rect.width > 0 && rect.height > 0)) return null;
    const scale = Math.min(rect.width / width, rect.height / height);
    return { x: rect.left + (rect.width - width * scale) / 2, y: rect.top + (rect.height - height * scale) / 2,
      width: width * scale, height: height * scale, scale };
  }
  function pointFromClient(x, y, rect, width, height) {
    const g = imageGeometry(rect, width, height);
    if (!g || x < g.x || y < g.y || x >= g.x + g.width || y >= g.y + g.height) return null;
    return [(x - g.x) / g.scale, (y - g.y) / g.scale];
  }
  function validGesture(g, event, mode, key) {
    return !!(g && !g.dragged && event.type !== 'pointercancel' && g.id === event.pointerId &&
      g.mode === mode && g.key === key && Math.hypot(event.clientX - g.x, event.clientY - g.y) <= 6);
  }
  const logic = { machineReady, controllerDisplay, cameraReady, referenceValid, globalReferenceValid, imageGeometry, pointFromClient, validGesture };
  if (typeof module !== 'undefined' && module.exports) module.exports = logic;
  root.WorkbenchLogic = logic;
  if (typeof document === 'undefined') return;

  const $ = id => document.getElementById(id);
  const S = { bridge: null, bridgeAt: 0, head: null, headAt: 0, cameras: { head: null, global: null }, cameraAt: { head: 0, global: 0 },
    pending: '', stopping: false, uncertain: false, epoch: 0, operation: 0, headMode: 'observe', headLoaded: null, headLoading: '', headGeneration: 0,
    headImageError: '', globalRef: null, globalMode: 'observe', globalGeneration: 0, step: 1, feed: 1500, needleStep: 1, needlePending: false,
    streamError: { head: false, global: false }, streamRetry: { head: 0, global: 0 },
    message: '', lastTarget: null, view: { global: { zoom: 1, x: 0, y: 0, gesture: null }, head: { zoom: 1, x: 0, y: 0, gesture: null } } };
  const fresh = t => t > 0 && Date.now() - t < 4500;
  const headBusy = () => !!(S.head && (S.head.busy || S.head.phase === 'diagnosing'));
  const busy = () => !!(S.pending || S.needlePending || S.stopping || S.uncertain || headBusy() || (S.bridge && S.bridge.head_busy));
  // Something is moving or changing: poll fast so the controls unlock as soon as it is over.
  const inProgress = () => { const m = S.bridge && S.bridge.motion;
    return !!(m && (m.state === 'Run' || m.target != null || m.homing || m.initializing)) || headBusy() || !!(S.bridge && S.bridge.head_busy); };
  const fmtTime = v => { const t = typeof v === 'number' ? new Date(v < 1e12 ? v * 1000 : v) : new Date(v); if (isNaN(t)) return '';
    const p = n => String(n).padStart(2, '0'); return p(t.getMonth() + 1) + '-' + p(t.getDate()) + ' ' + p(t.getHours()) + ':' + p(t.getMinutes()); };
  const num2 = v => Number.isFinite(v) ? v.toFixed(2) : '—';
  function calibrationText(c) {
    if (!c) return '';
    const when = c.saved_at ? fmtTime(c.saved_at) : '';
    const text = '标定：' + (Number.isFinite(c.px_per_mm) ? c.px_per_mm.toFixed(1) + ' px/mm' : '—') + (c.source === 'saved' ? ' · ' + when + ' 保存' : c.source === 'session' ? ' · 本次标定' : '');
    return Array.isArray(c.warnings) && c.warnings.length ? text + ' · ' + c.warnings.join('；') : text;
  }
  function repeatabilityText(r) {
    if (!r || !r.direct_mm || !r.one_sided_mm) return '';
    return '重复性：直接到位 X ' + num2(r.direct_mm.x) + ' / Y ' + num2(r.direct_mm.y) + ' mm；同向靠近 X ' + num2(r.one_sided_mm.x) + ' / Y ' + num2(r.one_sided_mm.y) + ' mm';
  }
  const signed = v => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(3);
  const offsetText = o => 'X ' + signed(o[0]) + ' / Y ' + signed(o[1]) + ' mm';
  function tipText(t) {
    if (!t || !finitePair(t.offset_mm)) return '';
    const n = Array.isArray(t.samples_mm) ? t.samples_mm.length : 0;
    return offsetText(t.offset_mm) + (n ? ' · 本次 ' + n + ' 次' : t.saved_at ? ' · ' + fmtTime(t.saved_at) + ' 保存' : '') +
      (Number.isFinite(t.spread_mm) ? ' · 最大相差 ' + t.spread_mm.toFixed(3) + ' mm' : '');
  }
  const connectedReady = () => fresh(S.bridgeAt) && machineReady(S.bridge && S.bridge.motion);
  const cameraFresh = name => fresh(S.cameraAt[name]) && cameraReady(S.cameras[name]);
  const readyManual = () => connectedReady() && fresh(S.headAt) && !busy();
  const canCaptureGlobal = () => readyManual() && cameraFresh('global') && !!(S.bridge.global_targeting && S.bridge.global_targeting.ready);
  const canClickGlobal = () => S.globalMode === 'target' && canCaptureGlobal() && globalReferenceValid(S.globalRef, S.bridge.global_targeting, S.cameras.global, Date.now());
  const headReferenceCurrent = () => fresh(S.headAt) && referenceValid(S.head, S.headMode, Date.now());
  const headImageReady = () => headReferenceCurrent() && S.headLoaded === S.head.reference_id &&
    $('headReference').complete && $('headReference').naturalWidth === S.head.width && $('headReference').naturalHeight === S.head.height;
  const canClickHead = () => readyManual() && cameraFresh('head') && headImageReady() &&
    S.cameras.head.width === S.head.width && S.cameras.head.height === S.head.height && !S.headImageError;
  function message(text, warning) {
    S.message = text || '';
    $('operationMessage').textContent = S.message || '选择画面中的定位模式，或使用右侧运动控制。';
    $('operationMessage').classList.toggle('warning', !!warning);
  }
  function resetHeadImage() {
    S.headGeneration++; S.headLoaded = null; S.headLoading = ''; S.headImageError = '';
    S.view.head.gesture = null; $('headReference').hidden = true;
  }
  function observeAll() {
    S.headMode = 'observe'; S.globalMode = 'observe'; S.globalGeneration++; S.globalRef = null;
    resetHeadImage(); S.view.global.gesture = null;
  }
  async function request(path, method = 'GET', body, headers = {}, timeout = 5000) {
    const abort = new AbortController(), timer = setTimeout(() => abort.abort(), timeout);
    let response;
    try {
      response = await fetch(path, { method, cache: 'no-store', headers: { ...(method === 'POST' ? { 'Content-Type': 'application/json' } : {}), ...headers },
        body: body === undefined ? undefined : JSON.stringify(body), signal: abort.signal });
      const data = await response.json();
      if (!response.ok || data.ok === false || data.error) { const e = new Error(data.error || '请求被拒绝'); e.rejected = true; throw e; }
      return data;
    } catch (e) {
      if (e.rejected) throw e;
      const error = new Error(method === 'POST' ? '请求结果未确认，程序不会重发。请检查设备状态；移动请求可按停止取消。' : '服务暂时未响应');
      error.uncertain = method === 'POST'; throw error;
    } finally { clearTimeout(timer); }
  }
  function safeImageUrl(value, prefix) {
    const url = new URL(value, window.location.href);
    if (url.origin !== window.location.origin || !url.pathname.startsWith(prefix)) throw new Error('参考图地址无效');
    return url.href;
  }
  function applyHead(d) {
    if (!d || typeof d.token !== 'string') throw new Error('近焦状态无效');
    const previous = S.head, changedServer = previous && previous.token !== d.token;
    if (!changedServer && previous && Number.isFinite(previous.revision) && d.revision < previous.revision) return;
    if (changedServer || !previous || previous.reference_id !== d.reference_id || previous.reference_purpose !== d.reference_purpose) resetHeadImage();
    S.head = d; S.headAt = Date.now();
    // prepared may already be true before this run (saved calibration), so only a finished prepare ends the calibrate mode
    if (previous && previous.busy && !d.busy && S.headMode === 'calibrate' && d.prepared && !['selecting', 'target_ready'].includes(d.phase)) {
      S.headMode = 'observe'; resetHeadImage(); message('局部标定通过。点击近焦画面上方的“拍图居中”，再选择焊盘。');
    } else if (previous && previous.busy && !d.busy && !changedServer) message(d.message, ['error', 'stopped'].includes(d.phase));
    render();
  }
  function loadHeadImage() {
    const d = S.head;
    if (!headReferenceCurrent() || busy() || S.headImageError || S.headLoaded === d.reference_id || S.headLoading === d.reference_id) return;
    let url;
    try { url = safeImageUrl(d.reference_url, '/api/head/center/reference.png'); }
    catch (e) { S.headImageError = e.message; return; }
    const id = d.reference_id, mode = S.headMode, generation = ++S.headGeneration;
    S.headLoading = id;
    const preload = new Image();
    preload.onload = async () => {
      if (generation !== S.headGeneration || !S.head || S.head.reference_id !== id || S.headMode !== mode) return;
      if (preload.naturalWidth !== d.width || preload.naturalHeight !== d.height) { S.headImageError = '参考图尺寸变化，请重新拍图'; S.headLoading = ''; render(); return; }
      $('headReference').src = url;
      try { await $('headReference').decode(); }
      catch (_) { if (generation === S.headGeneration) { S.headImageError = '参考图加载失败，请重新拍图'; S.headLoading = ''; render(); } return; }
      if (generation !== S.headGeneration || S.headMode !== mode || S.head.reference_id !== id) return;
      S.headLoaded = id; S.headLoading = ''; render();
    };
    preload.onerror = () => { if (generation === S.headGeneration) { S.headImageError = '参考图加载失败，请重新拍图'; S.headLoading = ''; render(); } };
    preload.src = url;
  }
  async function headAction(action, body = {}) {
    if (busy() || !fresh(S.headAt) || !S.head.token) return;
    if (!connectedReady() || !cameraFresh('head')) { message('请先确认近焦相机和机器已就绪、回零完成。', true); return; }
    S.globalMode = 'observe'; S.globalRef = null; S.globalGeneration++;
    const operation = ++S.operation;
    S.pending = 'head:' + action; S.epoch++; S.view.head.gesture = null; render();
    try {
      const d = await request('/api/head/center/' + action, 'POST', body, { 'X-Center-Token': S.head.token }, 6500);
      if (operation !== S.operation) return;
      applyHead(d); message(d.message || '请求已接收');
    } catch (e) {
      if (operation !== S.operation) return;
      if (e.uncertain && ['prepare', 'start', 'repeatability', 'tip_mark', 'tip_view', 'tip_go'].includes(action)) S.uncertain = true;
      message(e.message, true);
    } finally { if (operation === S.operation) { S.pending = ''; S.epoch++; render(); } kick(); }
  }
  async function motionAction(action, body = {}) {
    if (busy() || !fresh(S.bridgeAt) || !S.bridge.token) return;
    if (['move', 'nudge', 'global_move'].includes(action) && !readyManual()) return;
    const operation = ++S.operation;
    observeAll(); S.pending = action; S.epoch++; render();
    try {
      const d = await request('/api/workbench/' + action, 'POST', body, { 'X-Workbench-Token': S.bridge.token }, 6500);
      if (operation !== S.operation) return;
      S.headAt = 0; S.bridgeAt = 0;
      const target = d.result && d.result.xy;
      message(action === 'home' ? '回零已启动，请等待机器状态更新。' : finitePair(target) ? '已发送目标：X ' + target[0].toFixed(2) + '，Y ' + target[1].toFixed(2) + ' mm' : '指令已接收，等待运动完成。');
    } catch (e) { if (operation !== S.operation) return; if (e.uncertain) S.uncertain = true; message(e.message, true); }
    finally { if (operation === S.operation) { S.pending = ''; S.epoch++; render(); } kick(); }
  }
  // The servo is separate from the XY controller: raising works whenever the page is connected,
  // lowering only while nothing else is moving.
  const limitNames = { top: '上限', pcb: 'PCB 面', floor: '底板' };
  const xyMoving = () => { const m = S.bridge && S.bridge.motion; return !!(m && (m.state === 'Run' || m.target != null || m.homing)); };
  const canRaise = () => fresh(S.bridgeAt) && !!(S.bridge.needle && S.bridge.needle.available) && !S.needlePending;
  const canLower = () => canRaise() && !busy() && !xyMoving();
  async function needleAction(direction) {
    if (!(direction === 'up' ? canRaise() : canLower())) return;
    const mm = S.needleStep;
    S.needlePending = true; render();
    try {
      const d = await request('/api/workbench/needle', 'POST', { direction, mm }, { 'X-Workbench-Token': S.bridge.token }, 25000);
      const r = d.result;
      if (S.bridge) S.bridge.needle = d.needle;
      message('针已' + (direction === 'up' ? '抬起 ' : '下降 ') + r.mm + ' mm' + (r.limit ? '，已到限位（' + limitNames[r.limit] + '）。' : '。'));
    } catch (e) { message(e.rejected ? e.message : '针的移动结果未确认，请看实际位置。', true); }
    finally { S.needlePending = false; render(); kick(); }
  }
  // Teach a limit at the current servo position, pick where a descent stops, or forget all limits.
  async function needleLimit(body) {
    if (!canRaise()) return;
    S.needlePending = true; render();
    try {
      const d = await request('/api/workbench/needle_limit', 'POST', body, { 'X-Workbench-Token': S.bridge.token }, 25000);
      if (S.bridge) S.bridge.needle = d.needle;
      message(body.set ? limitNames[body.set] + '限位已设为当前位置。' : body.clear ? '三个限位已清除，针可以自由移动。' : '下针现在停在：' + limitNames[body.lower] + '。');
    } catch (e) { message(e.rejected ? e.message : '限位请求未确认，请重试。', true); }
    finally { S.needlePending = false; render(); kick(); }
  }
  async function emergencyStop() {
    if (S.stopping) return;
    S.stopping = true; S.operation++; S.pending = ''; S.epoch++; observeAll(); $('calibrationClearance').checked = false;
    message('正在请求停止…', true); render();
    try {
      let token = S.bridge && S.bridge.token;
      if (!token) { const d = await request('/api/workbench/state'); token = d.token; }
      await request('/api/workbench/stop', 'POST', {}, { 'X-Workbench-Token': token }, 7500);
      S.uncertain = false; S.headAt = 0; S.bridgeAt = 0; message('已请求停止。重新操作前请回零。', true);
    } catch (e) { S.uncertain = true; message('停止未获确认：' + e.message, true); }
    finally { S.stopping = false; S.epoch++; render(); kick(); }
  }
  async function captureGlobal() {
    if (!canCaptureGlobal()) return;
    const before = S.bridge.global_targeting, revision = before.revision, size = before.resolution.slice();
    observeAll(); const generation = ++S.globalGeneration, operation = ++S.operation;
    S.pending = 'global:capture'; S.epoch++; render();
    try {
      const snap = await request('/api/global/snapshot', 'POST', {}, {}, 6000);
      const current = await request('/api/workbench/state');
      if (generation !== S.globalGeneration) return;
      S.bridge = current; S.bridgeAt = Date.now();
      if (!current.global_targeting.ready || current.global_targeting.revision !== revision || !samePair(current.global_targeting.resolution, size) || !machineReady(current.motion)) throw new Error('拍图期间机器或标定状态变化，请重新拍图');
      const url = safeImageUrl(snap.url, '/snapshots/');
      const preload = new Image(); preload.src = url; await preload.decode();
      if (generation !== S.globalGeneration) return;
      if (!samePair([preload.naturalWidth, preload.naturalHeight], size)) throw new Error('参考图尺寸与标定不一致');
      $('globalReference').src = url; await $('globalReference').decode();
      if (generation !== S.globalGeneration) return;
      S.globalRef = { size, revision, expires: Date.now() + 120000, loaded: true, url };
      S.globalMode = 'target'; message('全局定位图已拍摄。点击平台上的目标，会按已标定坐标移动。');
    } catch (e) { if (operation === S.operation) message(e.message || '参考图加载失败，请重新拍图', true); }
    finally { if (operation === S.operation) { S.pending = ''; S.epoch++; render(); } kick(); }
  }
  // The camera moved but the tags did not: refit from the saved tag coordinates, no jogging.
  async function refreshGlobal() {
    if (busy() || !cameraFresh('global')) return;
    observeAll(); const operation = ++S.operation;
    S.pending = 'global:refresh'; S.epoch++; render();
    try {
      const d = await request('/api/global/wizard/refresh', 'POST', {}, {}, 8000);
      if (operation !== S.operation) return;
      S.bridgeAt = 0;
      const error = d.validation && d.validation.error_mm;
      message('已按保存的标签坐标重新标定' + (Number.isFinite(error) ? '，8 张码最大拟合误差 ' + error.toFixed(2) + ' mm。' : '。'), error > 2);
    } catch (e) { if (operation === S.operation) message(e.rejected ? e.message : '重新识别未完成，请重试', true); }
    finally { if (operation === S.operation) { S.pending = ''; S.epoch++; render(); } kick(); }
  }
  function cameraIndicator(name, label) {
    const c = S.cameras[name], ready = cameraFresh(name);
    const node = $(name + 'Connection'); node.textContent = label + (ready ? ' 在线' : ' 离线');
    node.className = 'pill ' + (ready ? 'connected' : 'offline');
    const img = $(name + 'Video'), placeholder = $(name + 'Placeholder');
    placeholder.hidden = ready && img.naturalWidth > 0 && !S.streamError[name];
    placeholder.textContent = !c ? '连接' + label + '…' : !ready ? (c.error || label + '暂时不可用') : '正在加载画面…';
  }
  function render() {
    const m = S.bridge && S.bridge.motion, d = S.head, mapping = S.bridge && S.bridge.global_targeting;
    const bridgeFresh = fresh(S.bridgeAt), headFresh = fresh(S.headAt), active = busy(), ready = readyManual();
    const communicating = !!(bridgeFresh && m && m.connected && m.command_synced && m.report_inches === false);
    const controller = controllerDisplay(m, bridgeFresh);
    $('motionConnection').textContent = controller.label;
    $('motionConnection').className = 'pill ' + (communicating ? 'connected' : 'offline');
    $('machineState').textContent = controller.state;
    $('machineX').textContent = communicating && Number.isFinite(m.x) ? m.x.toFixed(2) : '—';
    $('machineY').textContent = communicating && Number.isFinite(m.y) ? m.y.toFixed(2) : '—';
    $('homeState').textContent = m && m.homing ? '回零中' : m && m.homed ? '已回零' : '待回零';
    $('machineMessage').textContent = controller.message;
    $('homeButton').disabled = active || !headFresh || !communicating || !!(m && (m.homing || m.initializing || m.target || m.state === 'Run'));
    $('unlockButton').disabled = active || !headFresh || !communicating || !!(m && (m.homing || m.initializing || m.target || m.state === 'Run'));
    document.querySelectorAll('[data-jog]').forEach(b => b.disabled = !ready);
    $('moveButton').disabled = !ready;
    const needle = bridgeFresh && S.bridge.needle;
    $('needleUp').disabled = !canRaise(); $('needleDown').disabled = !canLower();
    $('needleInfo').textContent = !needle ? '舵机' : !needle.available ? '未找到 rack.py' : S.needlePending ? '处理中…' :
      Number.isFinite(needle.height_mm) ? limitNames[needle.stop] + (needle.height_mm < 0 ? '下方 ' : '上方 ') + Math.abs(needle.height_mm).toFixed(2) + ' mm' : Number.isFinite(needle.position) ? '舵机位置 ' + needle.position : '舵机';
    const limits = needle && needle.limits || {}, taught = Object.keys(limitNames).filter(name => Number.isFinite(limits[name]));
    document.querySelectorAll('[data-needle-lower]').forEach(b => { b.disabled = !canRaise(); b.setAttribute('aria-pressed', String(!!needle && needle.lower === b.dataset.needleLower)); });
    document.querySelectorAll('[data-needle-set]').forEach(b => b.disabled = !canRaise());
    $('needleClear').disabled = !canRaise() || !taught.length;
    for (const [id, name] of [['needleTop', 'top'], ['needleFloor', 'floor'], ['needlePcb', 'pcb']]) $(id).textContent = Number.isFinite(limits[name]) ? '已设 · 舵机位置 ' + limits[name] : '未设置';
    $('needleBadge').textContent = taught.length === 3 ? '已设置' : taught.length ? '已设 ' + taught.length + '/3' : '未设置';
    $('needleBadge').className = 'mini-badge ' + (taught.length === 3 ? 'good' : '');
    $('needleLimitInfo').textContent = taught.length ? '抬针' + (Number.isFinite(limits.top) ? '到上限为止' : '无限位') + '；下针' + (needle.stop ? '停在：' + limitNames[needle.stop] : '无限位') : '';
    $('emergencyStop').disabled = S.stopping;
    $('settingsStop').disabled = S.stopping;
    $('settingsOpen').disabled = active; $('globalCalibrationOpen').disabled = active;
    cameraIndicator('global', '全局相机'); cameraIndicator('head', '近焦相机');
    if (S.globalRef && (!globalReferenceValid(S.globalRef, mapping, S.cameras.global, Date.now()) || !cameraFresh('global'))) { S.globalMode = 'observe'; S.globalRef = null; S.globalGeneration++; }
    const globalFrozen = S.globalMode === 'target' && !!S.globalRef && !S.pending;
    $('globalReference').hidden = !globalFrozen; $('globalVideo').hidden = globalFrozen;
    $('globalCapture').disabled = !canCaptureGlobal(); $('globalLive').hidden = !globalFrozen;
    $('globalRefresh').hidden = !(mapping && !mapping.ready && mapping.refreshable);
    $('globalRefresh').disabled = active || !cameraFresh('global');
    $('globalViewLabel').textContent = globalFrozen ? '冻结图 · 点击移动' : '实时 · 仅观察';
    $('globalViewport').classList.toggle('armed', canClickGlobal());
    $('globalHint').textContent = globalFrozen ? '点击目标会移动；拖动仅查看。' : !cameraFresh('global') ? '等待全局相机连接' : !mapping || !mapping.ready ? ((mapping && mapping.reason) || '正在检查全局标定') : !connectedReady() ? '机器就绪并回零后可拍图定位' : '全局标定可用 · 拍图后点击粗定位';
    $('globalHint').classList.toggle('warning', !!(mapping && !mapping.ready));
    const headFrozen = !active && headFresh && headImageReady();
    $('headReference').hidden = !headFrozen; $('headVideo').hidden = headFrozen;
    $('headLive').hidden = S.headMode === 'observe';
    $('headCenterMode').disabled = !ready || !cameraFresh('head') || !d || !d.prepared;
    $('headDiagnose').disabled = !ready || !cameraFresh('head') || !d || !d.prepared || !$('calibrationClearance').checked;
    $('headSelection').disabled = !ready || !cameraFresh('head');
    const canPrepare = canClickHead() && S.headMode === 'calibrate' && d.phase === 'target_ready' && d.calibration_target;
    $('headPrepare').disabled = !canPrepare || !$('calibrationClearance').checked;
    $('calibrationClearance').disabled = active;
    $('targetRadius').disabled = active;
    $('headViewport').classList.toggle('armed', canClickHead());
    $('headViewLabel').textContent = headFrozen ? S.headMode === 'calibrate' ? '冻结图 · 选标记，不移动' : '冻结图 · 点击焊盘居中' : '实时 · 仅观察';
    $('headHint').textContent = S.headImageError || (d && d.busy ? d.message : headFrozen ? S.headMode === 'calibrate' ? '点击清晰平面标记，再启动自动标定。' : '点击焊盘会小步移动，让目标对准画面中心。' : d && d.prepared ? '局部标定已通过 · 拍图后点击焊盘' : '先展开下方“近焦局部标定”，完成三步设置');
    $('headHint').classList.toggle('warning', !!S.headImageError);
    $('calibrationBadge').textContent = !headFresh ? '未连接' : d.busy ? '处理中' : d.prepared ? '可居中' : d.phase === 'target_ready' ? '已选标记' : d.phase === 'selecting' ? '等待选点' : ['error', 'stopped'].includes(d.phase) ? '未通过' : '待标定';
    $('calibrationBadge').className = 'mini-badge ' + (d && d.prepared ? 'good' : '');
    const target = d && d.calibration_target;
    $('targetSummary').textContent = target && finitePair(target.point_px) ? '已选 (' + target.point_px.map(v => v.toFixed(1)).join(', ') + ') px' : '尚未选点';
    $('calibrationMessage').textContent = d && d.message || '连接近焦服务中…';
    $('calibrationInfo').textContent = calibrationText(d && d.calibration);
    $('repeatabilityInfo').textContent = repeatabilityText(d && d.repeatability);
    const tip = d && d.tip, hasTip = !!(tip && finitePair(tip.offset_mm)), marked = !!(tip && finitePair(tip.mark_xy));
    const headReady = ready && cameraFresh('head') && !!d && d.prepared;
    $('tipMark').disabled = !headReady;
    $('tipViewMark').disabled = !headReady || !hasTip || !marked;
    $('tipRecord').disabled = !headReady || !marked || d.phase !== 'success';
    $('tipReset').disabled = !headReady || !(marked || (tip && tip.samples_mm.length));
    $('tipView').disabled = $('tipGo').disabled = !headReady || !hasTip;
    $('tipBadge').textContent = hasTip ? '已标定' : '未标定';
    $('tipBadge').className = 'mini-badge ' + (hasTip ? 'good' : '');
    $('tipInfo').textContent = tipText(tip);
    $('tipOffset').textContent = hasTip ? offsetText(tip.offset_mm) : '未标定';
    $('tipMarkInfo').textContent = marked ? '已记录 X ' + tip.mark_xy[0].toFixed(2) + ' / Y ' + tip.mark_xy[1].toFixed(2) + ' mm，等待相机对准' : '尚未记录';
    $('tipSamples').textContent = tip && tip.samples_mm.length ? tip.samples_mm.map((s, i) => '第 ' + (i + 1) + ' 次  ' + offsetText(s)).join('\n') : '';
    const v = d && d.validation;
    $('calibrationMetrics').textContent = v ? '独立误差 ' + mm(v.prediction_mm) + ' · 回程 ' + mm(v.closure_mm) : '';
    const report = $('calibrationReport'); report.hidden = true;
    if (d && d.report_url) { try { report.href = safeImageUrl(d.report_url, '/api/head/center/report.json'); report.hidden = false; } catch (_) {} }
    if (!S.message) $('operationMessage').textContent = controller.hint;
    loadHeadImage(); drawOverlays();
  }
  function mm(value) { return Number.isFinite(value) ? value.toFixed(3) + ' mm' : '—'; }
  function currentSize(name) {
    if (name === 'global' && S.globalRef) return S.globalRef.size;
    if (name === 'head' && headImageReady()) return [S.head.width, S.head.height];
    const c = S.cameras[name]; return c ? [c.width, c.height] : [0, 0];
  }
  function drawOverlays() {
    ['head', 'global'].forEach(name => {
      const cv = $(name + 'Overlay'), layer = $(name + 'Layer');
      const w = layer.clientWidth, h = layer.clientHeight;
      if (cv.width !== w) cv.width = w; if (cv.height !== h) cv.height = h;
      const ctx = cv.getContext('2d'); ctx.clearRect(0, 0, w, h);
      const size = currentSize(name), g = imageGeometry({ left: 0, top: 0, width: w, height: h }, size[0], size[1]);
      if (!g) return;
      const cross = (point, color) => { const x = g.x + point[0] * g.scale, y = g.y + point[1] * g.scale; ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x - 12, y); ctx.lineTo(x + 12, y); ctx.moveTo(x, y - 12); ctx.lineTo(x, y + 12); ctx.stroke(); };
      if (name === 'head' && !$('headReference').hidden) {
        cross(S.head.aim_px || [size[0] / 2, size[1] / 2], '#44d8a1');
        const t = S.head.calibration_target;
        if (S.headMode === 'calibrate' && t && finitePair(t.point_px)) {
          const p = t.point_px, r = t.radius_px; ctx.strokeStyle = '#67b8ff'; ctx.lineWidth = 1.5;
          ctx.strokeRect(g.x + (p[0] - r) * g.scale, g.y + (p[1] - r) * g.scale, 2 * r * g.scale, 2 * r * g.scale); cross(p, '#67b8ff');
        }
      }
      if (name === 'global' && S.lastTarget && Date.now() - S.lastTarget.at < 15000) cross(S.lastTarget.point, '#edba63');
    });
  }
  function transform(name) {
    const v = S.view[name], box = $(name + 'Viewport');
    const maxX = box.clientWidth * (v.zoom - 1) / 2, maxY = box.clientHeight * (v.zoom - 1) / 2;
    v.x = Math.max(-maxX, Math.min(maxX, v.x)); v.y = Math.max(-maxY, Math.min(maxY, v.y));
    $(name + 'Layer').style.transform = `translate(${v.x}px,${v.y}px) scale(${v.zoom})`;
    box.classList.toggle('zoomed', v.zoom > 1);
    document.querySelectorAll('[data-zoom-camera="' + name + '"]').forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.zoom) === v.zoom)));
  }
  ['global', 'head'].forEach(name => {
    const box = $(name + 'Viewport');
    const pointers = new Set(); let multiPointer = false;
    box.addEventListener('pointerdown', e => {
      if (e.button !== 0 && e.pointerType === 'mouse') return;
      pointers.add(e.pointerId);
      if (e.isPrimary === false || pointers.size > 1) { multiPointer = true; S.view[name].gesture = null; return; }
      if (multiPointer) return;
      const mode = name === 'global' ? S.globalMode : S.headMode;
      const key = name === 'global' ? S.globalRef && S.globalRef.url : S.head && S.head.reference_id;
      const size = currentSize(name), point = pointFromClient(e.clientX, e.clientY, $(name + 'Layer').getBoundingClientRect(), ...size);
      S.view[name].gesture = { id: e.pointerId, x: e.clientX, y: e.clientY, lastX: e.clientX, lastY: e.clientY, dragged: false, mode, key, point, epoch: S.epoch,
        armed: name === 'global' ? canClickGlobal() : canClickHead() };
      box.setPointerCapture(e.pointerId);
    });
    box.addEventListener('pointermove', e => {
      const v = S.view[name], g = v.gesture;
      if (!g || g.id !== e.pointerId) return;
      if (Math.hypot(e.clientX - g.x, e.clientY - g.y) > 6) g.dragged = true;
      if (g.dragged && v.zoom > 1) { v.x += e.clientX - g.lastX; v.y += e.clientY - g.lastY; transform(name); }
      g.lastX = e.clientX; g.lastY = e.clientY;
    });
    const finish = e => {
      const g = S.view[name].gesture; S.view[name].gesture = null;
      pointers.delete(e.pointerId);
      if (multiPointer) { if (pointers.size === 0) multiPointer = false; return; }
      const mode = name === 'global' ? S.globalMode : S.headMode;
      const key = name === 'global' ? S.globalRef && S.globalRef.url : S.head && S.head.reference_id;
      if (!validGesture(g, e, mode, key) || !g.armed || !g.point || g.epoch !== S.epoch) return;
      if (name === 'global' && canClickGlobal()) {
        const ref = S.globalRef; S.lastTarget = { point: g.point, at: Date.now() };
        motionAction('global_move', { px: g.point, resolution: ref.size, revision: ref.revision, f: S.feed });
      } else if (name === 'head' && canClickHead()) {
        if (S.headMode === 'calibrate') { $('calibrationClearance').checked = false; headAction('target', { reference_id: S.head.reference_id, point: g.point, radius_px: Number($('targetRadius').value) }); }
        else if (S.headMode === 'center') headAction('start', { reference_id: S.head.reference_id, point: g.point });
      }
    };
    box.addEventListener('pointerup', finish); box.addEventListener('pointercancel', finish);
    box.addEventListener('lostpointercapture', e => { S.view[name].gesture = null; pointers.delete(e.pointerId); if (pointers.size === 0) multiPointer = false; });
    const releasePointer = e => { pointers.delete(e.pointerId); if (pointers.size === 0) multiPointer = false; };
    window.addEventListener('pointerup', releasePointer); window.addEventListener('pointercancel', releasePointer);
    window.addEventListener('blur', () => { pointers.clear(); multiPointer = false; S.view[name].gesture = null; });
    box.addEventListener('keydown', e => {
      const dirs = { ArrowLeft: [30, 0], ArrowRight: [-30, 0], ArrowUp: [0, 30], ArrowDown: [0, -30] };
      if (dirs[e.key]) { e.preventDefault(); const v = S.view[name]; v.gesture = null; v.x += dirs[e.key][0]; v.y += dirs[e.key][1]; transform(name); }
    });
    $(name + 'Video').addEventListener('error', () => { S.streamError[name] = true; $(name + 'Placeholder').hidden = false; $(name + 'Placeholder').textContent = '画面连接中断，正在重新连接…'; });
    $(name + 'Video').addEventListener('load', () => { S.streamError[name] = false; });
  });
  document.querySelectorAll('[data-zoom-camera]').forEach(b => b.addEventListener('click', () => { const name = b.dataset.zoomCamera, v = S.view[name]; v.zoom = Number(b.dataset.zoom); v.x = 0; v.y = 0; v.gesture = null; transform(name); }));
  document.querySelectorAll('button[data-layout]').forEach(b => b.addEventListener('click', () => {
    S.view.head.gesture = null; S.view.global.gesture = null;
    $('cameraGrid').dataset.layout = b.dataset.layout;
    document.querySelectorAll('button[data-layout]').forEach(n => n.setAttribute('aria-pressed', String(n === b)));
    requestAnimationFrame(() => { ['head', 'global'].forEach(transform); drawOverlays(); });
  }));
  $('globalCapture').addEventListener('click', captureGlobal);
  $('globalRefresh').addEventListener('click', refreshGlobal);
  $('globalLive').addEventListener('click', () => { S.globalMode = 'observe'; S.globalRef = null; S.globalGeneration++; render(); });
  $('headLive').addEventListener('click', () => { if (busy()) return; S.headMode = 'observe'; resetHeadImage(); render(); });
  $('headCenterMode').addEventListener('click', () => { if (!readyManual() || !S.head || !S.head.prepared) return; S.headMode = 'center'; resetHeadImage(); headAction('capture'); });
  $('headSelection').addEventListener('click', () => { if (!readyManual()) return; S.headMode = 'calibrate'; resetHeadImage(); $('calibrationClearance').checked = false; headAction('selection'); });
  $('headPrepare').addEventListener('click', () => {
    if (!canClickHead() || S.headMode !== 'calibrate' || S.head.phase !== 'target_ready' || !$('calibrationClearance').checked) return;
    $('calibrationClearance').checked = false; headAction('prepare', { reference_id: S.head.reference_id, clearance_confirmed: true });
  });
  $('headDiagnose').addEventListener('click', () => {
    if (!readyManual() || !cameraFresh('head') || !S.head || !S.head.prepared || !$('calibrationClearance').checked) return;
    $('calibrationClearance').checked = false; headAction('repeatability', { clearance_confirmed: true });
  });
  // After the move the frozen arrival image is shown, ready for a click on the target.
  const viewTip = body => { if (!readyManual() || !S.head) return; S.headMode = 'center'; resetHeadImage(); headAction('tip_view', body); };
  $('tipMark').addEventListener('click', () => headAction('tip_mark'));
  $('tipViewMark').addEventListener('click', () => viewTip({ mark: true }));
  $('tipView').addEventListener('click', () => viewTip({}));
  $('tipGo').addEventListener('click', () => { if (!readyManual()) return; S.headMode = 'observe'; resetHeadImage(); headAction('tip_go'); });
  $('tipRecord').addEventListener('click', () => headAction('tip_record'));
  $('tipReset').addEventListener('click', () => headAction('tip_reset'));
  $('calibrationClearance').addEventListener('change', render);
  $('targetRadius').addEventListener('change', () => {
    $('calibrationClearance').checked = false;
    if (canClickHead() && S.headMode === 'calibrate' && S.head.calibration_target) headAction('target', { reference_id: S.head.reference_id, point: S.head.calibration_target.point_px, radius_px: Number($('targetRadius').value) });
    else render();
  });
  $('homeButton').addEventListener('click', () => motionAction('home'));
  $('unlockButton').addEventListener('click', () => motionAction('unlock'));
  $('emergencyStop').addEventListener('click', emergencyStop);
  $('settingsStop').addEventListener('click', emergencyStop);
  document.addEventListener('keydown', e => { if (e.key === 'Escape' && !e.repeat) { e.preventDefault(); emergencyStop(); } }, true);
  document.querySelectorAll('[data-step]').forEach(b => b.addEventListener('click', () => {
    S.step = Number(b.dataset.step); $('stepDisplay').textContent = S.step + ' mm';
    document.querySelectorAll('[data-step]').forEach(n => n.setAttribute('aria-pressed', String(n === b)));
  }));
  document.querySelectorAll('[data-needle-step]').forEach(b => b.addEventListener('click', () => {
    S.needleStep = Number(b.dataset.needleStep);
    document.querySelectorAll('[data-needle-step]').forEach(n => n.setAttribute('aria-pressed', String(n === b)));
  }));
  $('needleUp').addEventListener('click', () => needleAction('up'));
  $('needleDown').addEventListener('click', () => needleAction('down'));
  document.querySelectorAll('[data-needle-lower]').forEach(b => b.addEventListener('click', () => needleLimit({ lower: b.dataset.needleLower })));
  document.querySelectorAll('[data-needle-set]').forEach(b => b.addEventListener('click', () => needleLimit({ set: b.dataset.needleSet })));
  $('needleClear').addEventListener('click', () => needleLimit({ clear: true }));
  document.querySelectorAll('[data-jog]').forEach(b => b.addEventListener('click', () => { const [x, y] = b.dataset.jog.split(',').map(Number); motionAction('nudge', { dx: x * S.step, dy: y * S.step, f: Math.min(S.feed, 1500) }); }));
  $('moveForm').addEventListener('submit', e => {
    e.preventDefault(); if (!readyManual()) return;
    const x = Number($('moveX').value), y = Number($('moveY').value), limits = S.bridge.motion.limits || [1, 299, 1, 299];
    if (!$('moveX').value || !$('moveY').value || !Number.isFinite(x) || !Number.isFinite(y) || x < limits[0] || x > limits[1] || y < limits[2] || y > limits[3]) { message('请输入可移动范围内的 X、Y 坐标（1–299 mm）。', true); return; }
    motionAction('move', { x, y, f: S.feed });
  });
  $('moveFeed').addEventListener('input', e => { S.feed = Number(e.target.value); $('feedValue').textContent = S.feed + ' mm/min'; });
  for (const name of ['localCalibration', 'tipCalibration', 'needleLimits']) $(name + 'Open').addEventListener('click', () => { $(name).open = true; $(name).scrollIntoView({ behavior: 'smooth', block: 'nearest' }); });
  const pages = { head: '/head?embed=1', global: '/global?embed=1', calibrate: '/calibrate?embed=1' };
  let settingsPage = 'head', settingsPresentation = '', changingSettingsPresentation = false;
  const settingsHint = document.createElement('p');
  settingsHint.className = 'settings-workflow-hint'; settingsHint.hidden = true;
  $('settingsFrame').before(settingsHint);
  function presentSettings() {
    const dialog = $('settingsDialog'), docked = settingsPage === 'calibrate' && window.innerWidth >= 1000;
    const presentation = docked ? 'docked' : 'modal';
    dialog.classList.toggle('docked-calibration', docked);
    if (docked) {
      const workspace = document.querySelector('.workspace'), panel = document.querySelector('.motion-panel');
      const left = Math.max(12, workspace.getBoundingClientRect().left + parseFloat(getComputedStyle(workspace).paddingLeft));
      const top = Math.max(12, document.querySelector('.topbar').getBoundingClientRect().bottom + 12);
      dialog.style.setProperty('--settings-left', left + 'px');
      dialog.style.setProperty('--settings-width', Math.max(280, panel.getBoundingClientRect().left - left - 16) + 'px');
      dialog.style.setProperty('--settings-top', top + 'px');
    }
    settingsHint.hidden = settingsPage !== 'calibrate';
    settingsHint.textContent = docked ? '右侧运动控制可直接微动；对准后在此记录坐标。' : '窄屏模式：先关闭此窗口微动，再打开“全局标定”继续记录。';
    // Changing dialog modality requires close + show. Preserve the iframe and its form state.
    changingSettingsPresentation = true;
    try {
      if (dialog.open && settingsPresentation !== presentation) dialog.close();
      if (!dialog.open) { if (docked) dialog.show(); else dialog.showModal(); }
      settingsPresentation = presentation;
    } finally { changingSettingsPresentation = false; }
  }
  function openSettings(name) {
    if (busy() || !pages[name]) return;
    observeAll(); S.epoch++; render();
    document.querySelectorAll('[data-settings]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.settings === name)));
    $('settingsExternal').href = pages[name].split('?')[0];
    settingsPage = name;
    $('settingsFrame').hidden = false;
    if ($('settingsFrame').getAttribute('src') !== pages[name]) $('settingsFrame').src = pages[name];
    presentSettings();
  }
  $('settingsOpen').addEventListener('click', () => openSettings('head'));
  $('globalCalibrationOpen').addEventListener('click', () => openSettings('calibrate'));
  document.querySelectorAll('[data-settings]').forEach(b => b.addEventListener('click', () => openSettings(b.dataset.settings)));
  $('settingsFrame').addEventListener('load', () => {
    try { $('settingsFrame').contentWindow.addEventListener('keydown', e => { if (e.key === 'Escape') { e.preventDefault(); e.stopImmediatePropagation(); if (!e.repeat) emergencyStop(); } }, true); } catch (_) {}
  });
  $('settingsClose').addEventListener('click', () => $('settingsDialog').close());
  $('settingsDialog').addEventListener('cancel', e => { e.preventDefault(); });
  $('settingsDialog').addEventListener('close', () => {
    // A queued close event from a modality switch must not erase the newly reopened page.
    if (changingSettingsPresentation || $('settingsDialog').open) return;
    settingsPresentation = ''; $('settingsDialog').classList.remove('docked-calibration'); settingsHint.hidden = true;
    $('settingsFrame').src = 'about:blank'; $('settingsFrame').hidden = true; S.headAt = 0; S.bridgeAt = 0; render(); kick();
  });
  window.addEventListener('resize', () => { if ($('settingsDialog').open) presentSettings(); });
  new ResizeObserver(() => { ['head', 'global'].forEach(name => { S.view[name].gesture = null; transform(name); }); drawOverlays(); }).observe($('cameraGrid'));
  window.addEventListener('blur', () => { S.view.head.gesture = null; S.view.global.gesture = null; });
  // Each poll runs at most one request at a time; kick() restarts both at once instead of waiting for the timers.
  const polls = {};
  function schedulable(name, interval, fetchState) {
    const p = polls[name] = { timer: 0, running: false, kicked: false };
    p.run = async function () {
      clearTimeout(p.timer); p.timer = 0;
      if (p.running) { p.kicked = true; return; }
      p.running = true;
      const epoch = S.epoch;
      try { await fetchState(epoch); } finally { p.running = false; }
      render();
      const delay = p.kicked ? 0 : inProgress() ? 200 : interval;
      p.kicked = false; p.timer = setTimeout(p.run, delay);
    };
    return p.run;
  }
  function kick() { Object.values(polls).forEach(p => p.run()); }
  const pollBridge = schedulable('bridge', 900, async epoch => {
    try { const d = await request('/api/workbench/state'); if (epoch === S.epoch && !S.pending && !S.stopping) { S.bridge = d; S.bridgeAt = Date.now(); } }
    catch (_) { if (epoch === S.epoch) S.bridgeAt = 0; }
  });
  const pollHead = schedulable('head', 700, async epoch => {
    try { const d = await request('/api/head/center/state', 'GET', undefined, {}, 3000); if (epoch === S.epoch && !S.pending && !S.stopping) applyHead(d); }
    catch (_) { if (epoch === S.epoch) S.headAt = 0; }
  });
  async function pollCameras() {
    await Promise.allSettled(['head', 'global'].map(async name => {
      try { const d = await request(name === 'head' ? '/api/state' : '/api/global/state', 'GET', undefined, {}, 3000); S.cameras[name] = d.camera; S.cameraAt[name] = Date.now(); }
      catch (_) { S.cameraAt[name] = 0; }
    }));
    for (const name of ['head', 'global']) {
      if (cameraFresh(name) && S.streamError[name] && Date.now() - S.streamRetry[name] > 5000) {
        S.streamRetry[name] = Date.now(); $(name + 'Video').src = (name === 'head' ? '/stream.mjpg' : '/stream_global.mjpg') + '?preview=1&t=' + Date.now();
      }
    }
    render(); setTimeout(pollCameras, 1500);
  }
  // Expiry checks run even during a stalled poll; stale state never leaves a clickable image.
  setInterval(render, 700);
  pollBridge(); pollHead(); pollCameras(); render();
})(typeof globalThis !== 'undefined' ? globalThis : this);
