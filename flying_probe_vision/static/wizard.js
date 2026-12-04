/* Continuous calibration capture. This page only READS machine status. */
(() => {
  'use strict';
  const API = '/api/global/wizard';
  const $ = id => document.getElementById(id);
  const image = $('referenceImage'), canvas = $('overlay'), ctx = canvas.getContext('2d');
  const zoom = $('zoom'), zoomCtx = zoom.getContext('2d');
  const DEFAULT_ORDER = [1, 2, 3, 4, 5, 6, 7, 0];
  let state = null, machine = null, selected = null, busy = false, pickingCenter = false;
  let generation = 0, statePolling = false, machinePolling = false;
  let referenceKey = '', imageReady = false, imageLoadSerial = 0, lastMachineTime = 0;

  const number = value => typeof value === 'number' && Number.isFinite(value);
  const pair = value => Array.isArray(value) && value.length === 2 && value.every(number);
  const format = (value, digits = 2) => number(value) ? value.toFixed(digits) : '—';
  const order = () => state && Array.isArray(state.order) ? state.order : DEFAULT_ORDER;
  const markers = () => state && state.reference && Array.isArray(state.reference.markers) ? state.reference.markers : [];
  const samples = () => state && Array.isArray(state.samples) ? state.samples : [];
  const marker = id => markers().find(p => p.id === id);
  const sample = id => samples().find(p => p.id === id);
  const complete = () => order().every(id => !!sample(id));
  const changed = () => state && ((state.camera_monitor && state.camera_monitor.status === 'changed')
    || (state.reference && state.reference_applies === false));
  const resolutionMatches = () => !state || !state.reference || !Array.isArray(state.camera_resolution)
    || state.camera_resolution.every((value, i) => value === state.reference.resolution[i]);
  const ready = () => machine && Date.now() - lastMachineTime < 6000 && machine.connected && machine.homed
    && machine.state === 'Idle' && !machine.homing && !machine.target && number(machine.x) && number(machine.y);

  function message(text, type = 'info') {
    const element = $('message');
    element.textContent = text;
    element.className = 'message ' + type;
    element.hidden = !text;
  }

  async function request(path, body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 20000);
    try {
      const options = {cache: 'no-store', signal: controller.signal};
      if (body !== undefined) {
        options.method = 'POST';
        options.headers = {'Content-Type': 'application/json'};
        options.body = JSON.stringify(body);
      }
      const response = await fetch(API + path, options);
      const result = await response.json();
      if (!response.ok || result.error) {
        const error = new Error(result.error || `请求失败 (${response.status})`);
        error.status = response.status;
        throw error;
      }
      return result;
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('请求超时。请保持位置，刷新状态后再确认是否已保存。');
      throw error;
    } finally { clearTimeout(timer); }
  }

  function nextId() {
    if (state && order().includes(state.current_id) && !sample(state.current_id)) return state.current_id;
    return order().find(id => !sample(id));
  }

  function applyState(next, advance = false) {
    if (!next || !number(next.revision)) throw new Error('标定状态格式不正确');
    if (state && next.revision < state.revision) return;
    state = next;
    if (advance || selected === null || !order().includes(selected)) {
      const id = nextId();
      selected = id === undefined ? (selected === null ? order()[0] : selected) : id;
    }
    if (!state.fit) pickingCenter = false;
    updateImage();
    render();
  }

  function updateImage() {
    const ref = state.reference;
    if (!ref) {
      imageReady = false; referenceKey = ''; image.hidden = true; canvas.hidden = true;
      $('imageEmpty').hidden = false;
      return;
    }
    const key = JSON.stringify([ref.captured_at, ref.url, ref.resolution, ref.markers]);
    if (key === referenceKey) return;
    referenceKey = key;
    imageReady = false;
    const serial = ++imageLoadSerial;
    const source = ref.url || API + '/reference.png';
    image.onload = () => {
      if (serial !== imageLoadSerial) return;
      imageReady = true; image.hidden = false; canvas.hidden = false; $('imageEmpty').hidden = true;
      const size = ref.resolution || [image.naturalWidth, image.naturalHeight];
      canvas.width = size[0]; canvas.height = size[1];
      draw(); renderButtons();
    };
    image.onerror = () => {
      if (serial !== imageLoadSerial) return;
      imageReady = false;
      image.hidden = true; canvas.hidden = true; $('imageEmpty').hidden = false;
      $('imageEmpty').textContent = '参考图加载失败，请重新拍图或刷新页面。';
      renderButtons();
    };
    image.src = source + (source.includes('?') ? '&' : '?') + 'v=' + encodeURIComponent(ref.captured_at || state.revision);
  }

  function select(id) {
    if (busy || !order().includes(id)) return;
    selected = id;
    pickingCenter = false;
    render();
  }

  function render() {
    if (!state) return;
    const current = marker(selected), stored = sample(selected);
    $('currentPoint').textContent = current ? 'ID ' + selected + (stored ? ' · 已记录' : ' · 待记录') : '等待标签识别';
    $('targetHint').textContent = current
      ? '对准放大图橙圈标出的黑色外框角，不是白纸角或码中心。'
      : '先移开机头，拍图识别全部 8 张码。';
    $('progress').textContent = samples().filter(p => order().includes(p.id)).length + ' / 8 已记录';
    $('referenceTime').textContent = state.reference ? '拍摄于 ' + displayTime(state.reference.captured_at) : '尚未拍图';
    const monitor = state.camera_monitor || {};
    $('cameraMonitor').className = 'monitor' + (changed() || !resolutionMatches() ? ' changed' : '');
    $('cameraMonitor').textContent = !resolutionMatches()
      ? '相机分辨率已改变，请重新拍图识别，再重新计算。'
      : changed() ? '参考图已失效。可以继续采集实体点的机器 XY；计算前请移开机头，重新拍图识别。'
      : monitor.message || (monitor.status === 'changed' ? '相机画面已变化，请重新拍图识别，再重新计算。'
        : monitor.status === 'stable' || monitor.status === 'same' ? '当前可见标签与参考图位置一致。'
        : '移开遮挡可检查相机位置；相机挪动后请重新拍图识别。');
    const buttonBox = $('pointButtons');
    const focusedId = buttonBox.contains(document.activeElement) ? document.activeElement.dataset.id : undefined;
    buttonBox.textContent = '';
    const rows = $('sampleRows'); rows.textContent = '';
    order().forEach(id => {
      const entry = sample(id);
      const button = document.createElement('button');
      button.type = 'button'; button.textContent = 'ID ' + id + (entry ? ' ✓' : '');
      button.dataset.id = String(id);
      button.className = (entry ? 'done ' : '') + (selected === id ? 'selected' : '');
      button.setAttribute('aria-pressed', String(selected === id));
      button.disabled = busy;
      button.addEventListener('click', () => select(id));
      buttonBox.appendChild(button);
      const row = document.createElement('tr');
      if (selected === id) row.className = 'active';
      ['ID ' + id, entry && pair(entry.xy) ? format(entry.xy[0]) : '—',
        entry && pair(entry.xy) ? format(entry.xy[1]) : '—', entry ? '已记录' : '待记录'].forEach(text => {
        const cell = document.createElement('td'); cell.textContent = text; row.appendChild(cell);
      });
      rows.appendChild(row);
    });
    if (focusedId !== undefined) {
      const focused = [...buttonBox.children].find(button => button.dataset.id === focusedId);
      if (focused && !focused.disabled) focused.focus({preventScroll: true});
    }
    const fit = state.fit;
    $('fitResult').className = 'result ' + (fit ? '' : 'muted');
    $('fitResult').textContent = fit
      ? `已保存 · 拟合 RMS ${format(fit.rms_mm, 3)} mm\n最大拟合误差 ${format(fit.max_err_mm, 3)} mm${fit.max_err_mm <= 2 ? '（≤ 2 mm，可以直接使用）' : '（超过 2 mm，请检查采点）'}`
      : '尚无有效标定。采点或参考图变更后，需要重新计算。';
    $('centerHint').textContent = pair(state.center_px)
      ? `已选检查点。请让针尖对准纸上的同一交点，然后检查误差。`
      : '检查点不参与标定拟合。';
    const v = state.validation;
    $('validationResult').className = 'result ' + (!v ? 'muted' : v.error_mm <= 2 ? 'good' : 'warn');
    $('validationResult').textContent = v && v.method === 'tag_residual'
      ? `自动检查：8 张码最大拟合误差 ${format(v.error_mm, 3)} mm${v.error_mm <= 2 ? '（≤ 2 mm）' : '（超过 2 mm）'}\n未做针尖对准检查。`
      : v
      ? `此点误差 ${format(v.error_mm, 3)} mm${v.error_mm <= 2 ? '（≤ 2 mm）' : '（超过 2 mm）'}\n预测 XY：${pair(v.predicted_xy) ? v.predicted_xy.map(n => format(n)).join(', ') : '—'}\n实际 XY：${pair(v.actual_xy) ? v.actual_xy.map(n => format(n)).join(', ') : '—'}`
      : '尚未检查';
    renderMachine(); renderButtons(); draw();
  }

  function displayTime(value) {
    if (!value) return '—';
    const date = new Date(value);
    return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString('zh-CN', {hour12: false});
  }

  function renderMachine() {
    const fresh = machine && Date.now() - lastMachineTime < 6000;
    const connected = fresh && machine.connected;
    $('machineX').textContent = connected ? format(machine.x) : '—';
    $('machineY').textContent = connected ? format(machine.y) : '—';
    $('machineBadge').className = 'badge ' + (ready() ? 'good' : 'bad');
    $('machineBadge').textContent = !connected ? '未连接' : ready() ? '已停稳' : machine.state || '未就绪';
    $('machineHint').textContent = !connected ? '无法读取机头状态，请确认运动服务正在运行。'
      : !machine.homed ? '控制器尚未确认回零。请到机头控制页处理。'
      : !ready() ? '等待机头停稳。移动期间不记录坐标。'
      : '可记录当前位置；后端会再次检查是否停稳。';
  }

  function renderButtons() {
    const ref = state && state.reference;
    $('btnReference').disabled = busy || !state;
    $('btnReference').textContent = busy && $('btnReference').dataset.active ? '拍图识别中…' : '重新拍图并识别 8 张码';
    const outOfOrder = !sample(selected) && selected !== nextId();
    $('btnCapture').disabled = busy || !ref || !imageReady || !marker(selected) || !ready() || outOfOrder;
    $('btnCapture').textContent = sample(selected) ? `重新记录 ID ${selected} 的 XY`
      : outOfOrder && nextId() !== undefined ? `请先记录 ID ${nextId()}`
      : `针尖已对准 ID ${selected === null ? '—' : selected}，记录当前 XY`;
    $('btnUndo').disabled = busy || !sample(selected);
    $('btnRefresh').disabled = busy || !state || !complete();
    $('btnFit').disabled = busy || !ref || !complete() || changed() || !resolutionMatches() || state.reference_after_samples === false;
    $('btnFit').textContent = complete() && state.reference_after_samples === false
      ? '请先移开机头，重新拍图识别' : '计算并保存标定';
    $('fitDistortion').disabled = busy;
    $('btnChooseCenter').disabled = busy || !imageReady || !state || !state.fit || changed() || !resolutionMatches();
    $('btnChooseCenter').textContent = pickingCenter ? '取消选择检查点' : pair(state && state.center_px) ? '重新选择独立检查点' : '在图上选择中心十字交点';
    $('btnChooseCenter').setAttribute('aria-pressed', String(pickingCenter));
    $('btnValidate').disabled = busy || !state || !state.fit || !pair(state.center_px) || !ready() || changed() || !resolutionMatches();
    $('imageWrap').classList.toggle('picking', pickingCenter);
    $('pickHint').hidden = !pickingCenter;
    [...$('pointButtons').children].forEach(button => { button.disabled = busy; });
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    zoomCtx.clearRect(0, 0, zoom.width, zoom.height);
    if (!imageReady) return;
    const screenWidth = canvas.getBoundingClientRect().width;
    if (!screenWidth) return;
    const scale = canvas.width / screenWidth;
    ctx.lineWidth = 2 * scale;
    const compactLabels = screenWidth < 600;
    ctx.font = `600 ${(compactLabels ? 12 : 14) * scale}px system-ui,sans-serif`;
    ctx.textBaseline = 'bottom';
    markers().forEach(point => {
      if (!pair(point.px)) return;
      const isSelected = point.id === selected;
      const color = isSelected ? '#ffb24b' : sample(point.id) ? '#66d5a0' : '#dce8f5';
      ctx.strokeStyle = color;
      if (Array.isArray(point.corners_px) && point.corners_px.length === 4) {
        ctx.beginPath(); point.corners_px.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); ctx.stroke();
      }
      const [x, y] = point.px;
      cross(ctx, x, y, (isSelected ? 10 : 6) * scale, color, 2 * scale);
      const label = 'ID ' + point.id + (sample(point.id) && !compactLabels ? ' ✓' : '');
      const textWidth = ctx.measureText(label).width;
      const lx = Math.max(3 * scale, Math.min(x - 4 * scale, canvas.width - textWidth - 6 * scale));
      const ly = y < 36 * scale ? y + 33 * scale : y - 12 * scale;
      ctx.fillStyle = 'rgba(10,15,21,.85)'; ctx.fillRect(lx - 3 * scale, ly - 19 * scale, textWidth + 6 * scale, 22 * scale);
      ctx.fillStyle = color; ctx.fillText(label, lx, ly);
    });
    if (pair(state.center_px)) cross(ctx, state.center_px[0], state.center_px[1], 11 * scale, '#65cfff', 2 * scale);
    const selectedMarker = marker(selected);
    if (selectedMarker && pair(selectedMarker.px)) {
      const [x, y] = selectedMarker.px;
      const sourceWidth = 120, sourceHeight = 72;
      zoomCtx.drawImage(image, x - sourceWidth / 2, y - sourceHeight / 2, sourceWidth, sourceHeight, 0, 0, zoom.width, zoom.height);
      cross(zoomCtx, zoom.width / 2, zoom.height / 2, 12, '#ffb24b', 2);
    }
  }

  function cross(context, x, y, radius, color, width) {
    context.strokeStyle = color; context.lineWidth = width;
    context.beginPath(); context.arc(x, y, radius, 0, Math.PI * 2);
    context.moveTo(x - radius - 5 * width, y); context.lineTo(x + radius + 5 * width, y);
    context.moveTo(x, y - radius - 5 * width); context.lineTo(x, y + radius + 5 * width);
    context.stroke();
  }

  async function mutate(path, data, successText, advance = false) {
    if (busy || !state) return;
    busy = true; generation++; renderButtons(); message('处理中，请保持机头停稳…');
    try {
      const next = await request(path, {...data, revision: state.revision});
      applyState(next, advance);
      message(typeof successText === 'function' ? successText(next) : successText, '');
    } catch (error) {
      message(error.message, 'error');
      // Refresh after errors too: a request may have saved successfully before the connection broke.
      try { applyState(await request('/state')); } catch (_) { /* preserve the action error */ }
      if (error.status === 409) message('状态刚刚更新，已重新载入。请确认当前目标，再点击一次。', 'info');
    } finally { busy = false; generation++; delete $('btnReference').dataset.active; render(); }
  }

  $('btnReference').addEventListener('click', () => {
    if (busy) return;
    if (state && state.fit && !confirm('重新拍图会使当前标定和检查结果失效，已采集的机器 XY 保留。确认标签和固定针未移动，并且 8 张码都已露出？')) return;
    pickingCenter = false; $('btnReference').dataset.active = '1';
    mutate('/reference', {}, '已重新识别 8 张码。机器 XY 已保留；采满后请重新计算。');
  });
  $('btnCapture').addEventListener('click', () => {
    const id = selected, replace = !!sample(id);
    if (replace && !confirm(`重新记录 ID ${id} 会覆盖原 XY，并使现有标定失效。确认针尖已经重新对准橙圈黑框角？`)) return;
    mutate('/capture', {id, replace}, () => {
      const value = sample(id);
      return `ID ${id} 已保存：X ${value && pair(value.xy) ? format(value.xy[0]) : '—'}，Y ${value && pair(value.xy) ? format(value.xy[1]) : '—'}。` + (complete() ? '8 点已齐，移开机头后重新拍图，再计算。' : `下一点 ID ${nextId()}。`);
    }, true);
  });
  $('btnUndo').addEventListener('click', () => {
    const id = selected;
    if (!sample(id) || !confirm(`撤销 ID ${id} 的机器坐标记录？现有标定会失效，其他点保留。`)) return;
    mutate('/undo', {id}, `ID ${id} 已撤销，请重新对准后记录。`);
  });
  $('btnRefresh').addEventListener('click', () => { pickingCenter = false; mutate('/refresh', {}, '已按保存的 8 个机械坐标重新标定，无需再对针。'); });
  $('btnFit').addEventListener('click', () => mutate('/fit', {fit_distortion: $('fitDistortion').checked}, '标定已保存，全局点击移动可以使用了。'));
  $('btnChooseCenter').addEventListener('click', () => {
    pickingCenter = !pickingCenter;
    renderButtons();
    if (pickingCenter) $('imageWrap').scrollIntoView({block: 'center'});
  });
  $('btnValidate').addEventListener('click', () => mutate('/validate', {}, '已记录此独立点的实际误差。'));
  canvas.addEventListener('click', event => {
    if (busy || !imageReady) return;
    const rect = canvas.getBoundingClientRect();
    const px = [(event.clientX - rect.left) * canvas.width / rect.width, (event.clientY - rect.top) * canvas.height / rect.height];
    if (pickingCenter) {
      pickingCenter = false;
      mutate('/center', {px: px.map(n => Math.round(n * 100) / 100)}, '检查点已选好。请将针尖对准纸上的同一交点，再点击检查误差。');
      return;
    }
    const nearest = markers().filter(p => pair(p.px)).map(p => ({p, d: Math.hypot(p.px[0] - px[0], p.px[1] - px[1]) * rect.width / canvas.width})).sort((a, b) => a.d - b.d)[0];
    if (nearest && nearest.d < 45) select(nearest.p.id);
  });

  async function pollState() {
    if (busy || statePolling) return;
    statePolling = true;
    const epoch = generation;
    try { const next = await request('/state'); if (!busy && epoch === generation) applyState(next); }
    catch (error) { if (!state) message('无法载入标定页面：' + error.message, 'error'); }
    finally { statePolling = false; }
  }
  async function pollMachine() {
    if (machinePolling) return;
    machinePolling = true;
    try { machine = await request('/machine'); lastMachineTime = Date.now(); }
    catch (_) { machine = null; lastMachineTime = 0; }
    finally { machinePolling = false; renderMachine(); renderButtons(); }
  }
  window.addEventListener('resize', draw);
  pollState(); pollMachine();
  setInterval(pollState, 5000);
  setInterval(pollMachine, 1500);
})();
