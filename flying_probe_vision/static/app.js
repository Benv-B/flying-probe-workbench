/* 飞针测试机视觉调试台 - 前端(原生 JS,无依赖)
 *
 * 结构:
 *   state            单一状态对象(服务端状态 s、相机参数 ctl、测距点 measure)
 *   render*()        根据 state 刷新界面;正在交互的控件(busy)不会被覆盖
 *   Channel          节流提交队列(约 80ms 合并一次 POST,同一时刻只有一个请求在途)
 *   pollState()      约 4Hz 轮询 /api/state;pollControls() 约 0.7Hz 轮询 /api/controls
 *
 * 注意:十字准星/网格/FPS 文字/视觉箭头等都由后端画进视频流,
 * 这里的 canvas 只画测距用的点和连线。
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const THROTTLE_MS = 80;

  /* ---------------------------------------------------------------- 状态 */
  const state = {
    s: null,            // 最近一次完整状态 (/api/state)
    ctl: null,          // 最近一次相机参数 (/api/controls)
    online: null,       // null=尚未连接, true/false=轮询是否成功
    modeSwitching: false,
    saving: false,      // 标定保存请求进行中
    modeSig: '',        // 当前模式下拉框的选项签名,避免无谓重建
    measure: { pts: [], drag: -1 }, // 测距点,图像像素坐标 [x, y]
    headXY: null,       // 只读的局部像素→机械 XY 结果
    headXYError: '',
    headXYCheckedAt: 0,
    center: { mode: 'measure', data: null, checkedAt: 0, error: '', pending: '', stopping: false,
      uncertain: false, actionMessage: '', loadedId: null, loadingKey: '', generation: 0, gesture: null },
  };

  // 交互保护:拖动中 / 已排队待提交 / 刚被用户触碰 的控件,不被轮询结果覆盖
  const held = new Set();
  const pendingIds = new Set();
  const touched = {};
  let renderSince = 0;      // 当前正在渲染的数据是何时开始请求的
  let epoch = 0;            // POST 返回后自增,使飞行中的旧轮询结果作废
  let ctlEpoch = 0;

  const touch = (id) => { touched[id] = Date.now(); };
  const busy = (id) =>
    held.has(id) || pendingIds.has(id) ||
    Date.now() - (touched[id] || 0) < 600 || (!!touched[id] && touched[id] >= renderSince);

  /* ---------------------------------------------------------------- 工具 */
  function fmtNum(v, d) {
    if (v === null || v === undefined || typeof v !== 'number' || !isFinite(v)) return '--';
    let s = v.toFixed(d);
    if (/^-0(\.0+)?$/.test(s)) s = s.slice(1); // 避免 "-0.00"
    return s;
  }
  const pad2 = (n) => String(n).padStart(2, '0');
  function fmtTime(iso) {
    const d = new Date(iso);
    if (!iso || isNaN(d.getTime())) return iso || '--';
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ` +
           `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  }
  const isObj = (o) => o && typeof o === 'object' && !Array.isArray(o);
  function deepMerge(t, src) {
    for (const k of Object.keys(src)) {
      if (isObj(src[k])) { if (!isObj(t[k])) t[k] = {}; deepMerge(t[k], src[k]); }
      else t[k] = src[k];
    }
    return t;
  }
  const decimals = (step) => {
    const s = String(step || 1);
    return s.indexOf('.') < 0 ? 0 : s.length - s.indexOf('.') - 1;
  };

  /* toast:非阻塞错误提示 */
  function toast(msg, kind) {
    const box = $('toasts');
    for (const el of box.children) if (el.textContent === msg) return; // 去重
    const el = document.createElement('div');
    el.className = 'toast ' + (kind || 'err');
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), 4500);
  }
  function setMsg(el, text, kind) {
    el.textContent = text || '';
    el.className = 'note' + (kind ? ' ' + kind : '');
    el.hidden = !text;
  }

  /* JSON 请求封装:失败时抛出带可读信息的 Error */
  async function api(method, url, body, timeout) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeout || 8000);
    try {
      const opt = { method, cache: 'no-store', signal: ctrl.signal };
      if (body !== undefined) {
        opt.headers = { 'Content-Type': 'application/json' };
        opt.body = JSON.stringify(body);
      }
      const r = await fetch(url, opt);
      let data = null;
      try { data = await r.json(); } catch (e) { /* 非 JSON */ }
      if (!r.ok) throw new Error((data && data.error) || ('HTTP ' + r.status));
      return data;
    } catch (e) {
      if (e.name === 'AbortError') throw new Error('请求超时');
      if (e instanceof TypeError) throw new Error('无法连接后端');
      throw e;
    } finally {
      clearTimeout(timer);
    }
  }

  /* ------------------------------------------------- 节流提交队列 Channel */
  class Channel {
    constructor(url, onResult) {
      this.url = url;
      this.onResult = onResult;
      this.patch = null;
      this.ids = new Set();
      this.timer = 0;
      this.busy = false;
      this.last = 0;
    }
    // patch: 部分字段;ids: 涉及的控件 id(提交期间受保护)
    push(patch, ids) {
      this.patch = deepMerge(this.patch || {}, patch);
      for (const id of ids || []) { this.ids.add(id); pendingIds.add(id); }
      this.schedule();
    }
    schedule() {
      if (this.timer || this.busy) return;
      const wait = Math.max(0, THROTTLE_MS - (Date.now() - this.last));
      this.timer = setTimeout(() => { this.timer = 0; this.flush(); }, wait);
    }
    flush() {
      if (this.busy || !this.patch) return;
      const patch = this.patch, ids = this.ids, sentAt = Date.now();
      this.patch = null; this.ids = new Set();
      this.busy = true; this.last = sentAt;
      api('POST', this.url, patch).then((resp) => {
        this.onResult(resp, sentAt);
      }).catch((err) => {
        toast('提交失败:' + err.message);
        ids.forEach((id) => { touched[id] = 0; }); // 让下一次轮询把控件还原为服务端值
      }).finally(() => {
        this.busy = false;
        ids.forEach((id) => { if (!this.ids.has(id)) pendingIds.delete(id); });
        if (this.patch) this.schedule(); else renderAll();
      });
    }
  }

  // 返回的是提交时刻的最新值;期间又排队的新改动(this.patch)要叠加回去,避免被旧值覆盖
  const chSettings = new Channel('/api/settings', (resp, sentAt) => {
    epoch++;
    if (chSettings.patch) deepMerge(resp, chSettings.patch);
    applyState(resp, sentAt);
  });
  const chCtl = new Channel('/api/controls', (resp, sentAt) => {
    ctlEpoch++;
    state.ctl = resp;
    renderSince = sentAt;
    renderControls();
  });

  /* 乐观更新本地状态并提交 settings(overlay / vision / stream 的部分字段) */
  function sendSettings(patch, ids) {
    if (!state.s) return;
    if (centerBusy()) { toast('居中任务进行中，请先停止再调整相机设置'); return; }
    deepMerge(state.s, patch);
    chSettings.push(patch, ids);
  }
  function sendControls(patch, ids) {
    if (!state.ctl) return;
    if (centerBusy()) { toast('居中任务进行中，请先停止再调整相机参数'); return; }
    chCtl.push(patch, ids);
  }

  /* ---------------------------------------------------------- 控件辅助 */
  /* 滑块注册表:id -> {el, out, fmt, toPos(value)->滑块位置, fromPos(位置)->value} */
  const SL = {};
  const LOG_STEPS = 1000;

  function logMap(getMin, getMax) {
    const lo = () => Math.max(1e-9, getMin()), hi = () => Math.max(lo() * 1.0001, getMax());
    return {
      toPos: (v) => {
        const a = lo(), b = hi();
        const t = Math.log(Math.max(a, Math.min(b, v)) / a) / Math.log(b / a);
        return Math.round(t * LOG_STEPS);
      },
      fromPos: (p) => {
        const a = lo(), b = hi();
        return a * Math.pow(b / a, p / LOG_STEPS);
      },
    };
  }

  function regSlider(id, opt) {
    const el = $(id);
    const lin = { toPos: (v) => v, fromPos: (p) => p };
    const m = opt.log ? logMap(opt.log.min, opt.log.max) : lin;
    const rec = { el, out: $(id + '_val'), fmt: opt.fmt || String, toPos: m.toPos, fromPos: m.fromPos };
    if (opt.log) { el.min = 0; el.max = LOG_STEPS; el.step = 1; }
    else {
      if (opt.min !== undefined) el.min = opt.min;
      if (opt.max !== undefined) el.max = opt.max;
      if (opt.step !== undefined) el.step = opt.step;
    }
    SL[id] = rec;
    el.addEventListener('pointerdown', () => held.add(id));
    el.addEventListener('input', () => {
      let v = rec.fromPos(Number(el.value));
      if (opt.round) v = Math.round(v);
      touch(id);
      rec.out.textContent = rec.fmt(v);
      opt.onInput(v);
    });
    return rec;
  }
  // 松开鼠标/手指后解除"拖动中"保护
  window.addEventListener('pointerup', () => held.clear());
  window.addEventListener('pointercancel', () => held.clear());

  // 把值写入滑块(用户正在操作的滑块跳过)
  function setSlider(id, value) {
    const r = SL[id];
    if (value === null || value === undefined) return;
    if (busy(id)) return;
    r.el.value = r.toPos(value);
    r.out.textContent = r.fmt(value);
  }
  function setCheck(id, v) { if (!busy(id)) $(id).checked = !!v; }
  function setSelect(id, v) {
    if (busy(id)) return;
    const el = $(id), sv = String(v);
    if (![...el.options].some((o) => o.value === sv)) {
      const o = document.createElement('option');
      o.value = sv; o.textContent = sv; el.appendChild(o);
    }
    el.value = sv;
  }
  // 禁用/灰显一组控件
  function setGroup(groupId, enabled, ids) {
    $(groupId).classList.toggle('off', !enabled);
    ids.forEach((id) => { $(id).disabled = !enabled; });
  }

  function bindCheck(id, fn) {
    $(id).addEventListener('change', (e) => { touch(id); fn(e.target.checked); renderAll(); });
  }

  /* ------------------------------------------------------ 设置类控件绑定 */
  function sectionSlider(id, section, key, o) {
    return regSlider(id, Object.assign({
      onInput: (v) => sendSettings({ [section]: { [key]: v } }, [id]),
    }, o));
  }

  // 叠加层
  ['crosshair', 'grid', 'info'].forEach((k) =>
    bindCheck('ov_' + k, (v) => sendSettings({ overlay: { [k]: v } }, ['ov_' + k])));
  sectionSlider('ov_grid_step', 'overlay', 'grid_step', { min: 20, max: 400, step: 1, round: true });

  // 图传
  $('stream_max_fps').addEventListener('change', (e) => {
    touch('stream_max_fps');
    sendSettings({ stream: { max_fps: Number(e.target.value) } }, ['stream_max_fps']);
  });
  sectionSlider('stream_quality', 'stream', 'quality', { min: 50, max: 95, step: 1, round: true });

  // 视觉
  const AREA_MAX = 500000;
  bindCheck('v_enabled', (v) => sendSettings({ vision: { enabled: v } }, ['v_enabled']));
  bindCheck('v_auto_threshold', (v) => sendSettings({ vision: { auto_threshold: v } }, ['v_auto_threshold']));
  bindCheck('v_invert', (v) => sendSettings({ vision: { invert: v } }, ['v_invert']));
  bindCheck('v_show_mask', (v) => sendSettings({ vision: { show_mask: v } }, ['v_show_mask']));
  $('v_mode').addEventListener('change', (e) => {
    touch('v_mode');
    sendSettings({ vision: { mode: e.target.value } }, ['v_mode']);
    renderAll();
  });
  sectionSlider('v_threshold', 'vision', 'threshold', { min: 0, max: 255, step: 1, round: true });
  sectionSlider('v_min_circularity', 'vision', 'min_circularity',
    { min: 0, max: 1, step: 0.01, fmt: (v) => v.toFixed(2) });
  sectionSlider('v_hough_param2', 'vision', 'hough_param2', { min: 5, max: 100, step: 1, round: true });
  sectionSlider('v_search_radius', 'vision', 'search_radius', { min: 10, max: 1000, step: 1, round: true });
  sectionSlider('v_lock_px', 'vision', 'lock_px', { min: 0.5, max: 10, step: 0.1, fmt: (v) => v.toFixed(1) });

  // 面积滑块(对数刻度);保持 min_area <= max_area,拖动一个越过另一个时把另一个一并推开
  const areaLog = { min: () => 1, max: () => AREA_MAX };
  regSlider('v_min_area', {
    log: areaLog, round: true,
    onInput: (v) => {
      const patch = { min_area: v };
      if (state.s && v > state.s.vision.max_area) {
        patch.max_area = v;
        pushAreaSlider('v_max_area', v);
      }
      sendSettings({ vision: patch }, ['v_min_area', 'v_max_area']);
    },
  });
  regSlider('v_max_area', {
    log: areaLog, round: true,
    onInput: (v) => {
      const patch = { max_area: v };
      if (state.s && v < state.s.vision.min_area) {
        patch.min_area = v;
        pushAreaSlider('v_min_area', v);
      }
      sendSettings({ vision: patch }, ['v_min_area', 'v_max_area']);
    },
  });
  function pushAreaSlider(id, v) { // 直接改另一个滑块的显示,并保护它不被轮询覆盖
    const r = SL[id];
    r.el.value = r.toPos(v);
    r.out.textContent = r.fmt(v);
    touch(id);
  }

  // 相机模式切换
  $('modeSelect').addEventListener('change', async (e) => {
    if (centerBusy()) { renderCamera(); return; }
    const m = /^(\d+)x(\d+)@([\d.]+)$/.exec(e.target.value);
    if (!m) return;
    state.modeSwitching = true;
    renderCamera();
    try {
      const resp = await api('POST', '/api/camera/mode',
        { width: Number(m[1]), height: Number(m[2]), fps: Number(m[3]) }, 30000);
      epoch++;
      state.modeSwitching = false;
      applyState(resp, Date.now());
      reloadStream();
      refreshControls();
    } catch (err) {
      state.modeSwitching = false;
      toast('切换分辨率失败:' + err.message);
      renderAll();
    }
  });

  /* ------------------------------------------------------- 相机参数控件 */
  const expRange = () => {
    const e = state.ctl && state.ctl.exposure;
    return e ? { min: Math.max(1, e.min_us || 1), max: Math.max(2, e.max_us || 2) } : { min: 1, max: 1000000 };
  };
  const fmtExposure = (us) => us < 1000 ? Math.round(us) + ' µs' : (us / 1000).toFixed(1) + ' ms';

  regSlider('ctl_exposure', {
    log: { min: () => expRange().min, max: () => expRange().max },
    fmt: fmtExposure,
    onInput: (v) => {
      const e = state.ctl && state.ctl.exposure;
      if (!e) return;
      v = Math.max(expRange().min, Math.min(expRange().max, Math.round(v)));
      e.auto = false; e.value_us = v;           // 提供 exposure_us 即隐含切到手动曝光
      $('ctl_exp_manual').checked = true;
      sendControls({ exposure_us: v }, ['ctl_exposure', 'ctl_exp_manual']);
    },
  });
  bindCheck('ctl_exp_manual', (manual) => {
    if (state.ctl) state.ctl.exposure.auto = !manual;
    sendControls({ auto_exposure: !manual }, ['ctl_exp_manual']);
  });
  regSlider('ctl_gain', {
    onInput: (v) => {
      const g = state.ctl && state.ctl.gain;
      if (!g) return;
      g.value = v = Number(v.toFixed(decimals(g.step)));
      sendControls({ gain: v }, ['ctl_gain']);
    },
  });
  regSlider('ctl_focus', {
    onInput: (v) => {
      const f = state.ctl && state.ctl.focus;
      if (!f) return;
      f.value = v = Number(v.toFixed(decimals(f.step))); f.auto = false;  // 提供 focus 即隐含关闭自动对焦
      $('ctl_focus_manual').checked = true;
      sendControls({ focus: v }, ['ctl_focus', 'ctl_focus_manual']);
    },
  });
  bindCheck('ctl_focus_manual', (manual) => {
    if (state.ctl) state.ctl.focus.auto = !manual;
    sendControls({ auto_focus: !manual }, ['ctl_focus_manual']);
  });

  /* ============================================================ 渲染 */
  function renderAll() {
    renderStatus();
    renderOverlayPanel();
    renderCamera();
    renderControls();
    renderCalibration();
    renderHeadXY();
    renderMeasure();
    renderVision();
    renderCenter();
  }

  function applyState(s, since) {
    const prev = state.s && state.s.camera;
    state.s = s;
    renderSince = since || Date.now();
    const c = s.camera || {};
    syncCanvas(c);
    if (prev && !prev.running && c.running) reloadStream(); // 相机恢复后重连视频流
    renderAll();
  }

  function renderStatus() {
    const s = state.s, c = s && s.camera;
    $('st_res').textContent = c ? `${c.width}×${c.height}` + (c.fps_target ? ` @${c.fps_target}` : '') : '--';
    $('st_fpscam').textContent = c ? fmtNum(c.fps_cam, 1) : '--';
    $('st_fpsview').textContent = c ? fmtNum(c.fps_view, 1) : '--';
    const cam = $('st_cam');
    cam.textContent = c ? `${c.name || '未知相机'} · ${(c.kind || '?').toUpperCase()}` : '--';
    cam.title = c ? [c.device, c.backend].filter(Boolean).join(' / ') : '';

    const b = $('st_conn');
    if (state.online === null) { b.textContent = '连接中…'; b.className = 'badge'; }
    else if (!state.online) { b.textContent = '连接中断'; b.className = 'badge bad'; }
    else if (c && !c.running) { b.textContent = '相机未运行'; b.className = 'badge warn'; }
    else { b.textContent = '已连接'; b.className = 'badge ok'; }

    const bar = $('errBar');
    if (c && c.error) { bar.textContent = '相机错误:' + c.error; bar.hidden = false; }
    else bar.hidden = true;
  }

  function renderOverlayPanel() {
    const s = state.s;
    if (!s) return;
    setCheck('ov_crosshair', s.overlay.crosshair);
    setCheck('ov_grid', s.overlay.grid);
    setCheck('ov_info', s.overlay.info);
    setSlider('ov_grid_step', s.overlay.grid_step);
  }

  function renderCamera() {
    const s = state.s, sel = $('modeSelect');
    if (!s) return;
    const c = s.camera;
    // 模式列表:每个 mode 的每个 fps 一项
    const items = [];
    (c.modes || []).forEach((m) => (m.fps || []).forEach((f) => items.push({ w: m.width, h: m.height, f })));
    const key = (i) => `${i.w}x${i.h}@${i.f}`;
    const cur = { w: c.width, h: c.height, f: c.fps_target };
    if (cur.w && !items.some((i) => key(i) === key(cur))) items.unshift(cur); // 当前模式不在列表时补一项
    const sig = items.map(key).join(',');
    if (sig !== state.modeSig) {
      state.modeSig = sig;
      sel.textContent = '';
      items.forEach((i) => {
        const o = document.createElement('option');
        o.value = key(i);
        o.textContent = `${i.w}x${i.h} @${i.f}fps`;
        sel.appendChild(o);
      });
    }
    if (!state.modeSwitching) sel.value = key(cur);
    sel.disabled = state.modeSwitching || items.length === 0 || centerBusy();
    $('modeBusy').hidden = !state.modeSwitching;

    setSelect('stream_max_fps', s.stream.max_fps);
    setSlider('stream_quality', s.stream.quality);
  }

  function renderControls() {
    const c = state.ctl;
    const e = c && c.exposure, g = c && c.gain, f = c && c.focus;

    // 曝光
    const eOk = !!(e && e.supported);
    setGroup('grp_exposure', eOk, ['ctl_exp_manual', 'ctl_exposure']);
    if (eOk) {
      setCheck('ctl_exp_manual', e.auto === false);
      setSlider('ctl_exposure', e.value_us);
    }
    // 增益
    const gOk = !!(g && g.supported);
    setGroup('grp_gain', gOk, ['ctl_gain']);
    if (gOk) {
      const el = $('ctl_gain');
      if (!busy('ctl_gain')) {
        el.min = g.min; el.max = g.max; el.step = g.step || 1;
        SL.ctl_gain.fmt = (v) => v.toFixed(decimals(g.step));
      }
      setSlider('ctl_gain', g.value);
    }
    // 对焦:不支持时只显示灰色说明
    const fOk = !!(f && f.supported);
    $('grp_focus').hidden = !fOk;
    $('focusNone').hidden = !(c && !fOk);
    if (fOk) {
      setGroup('grp_focus', true, ['ctl_focus_manual', 'ctl_focus']);
      const el = $('ctl_focus');
      if (!busy('ctl_focus')) {
        el.min = f.min; el.max = f.max; el.step = f.step || 1;
        SL.ctl_focus.fmt = (v) => v.toFixed(decimals(f.step));
      }
      setCheck('ctl_focus_manual', f.auto === false);
      setSlider('ctl_focus', f.value);
    }
  }

  function renderVision() {
    const s = state.s;
    if (!s) return;
    const v = s.vision;
    setCheck('v_enabled', v.enabled);
    setSelect('v_mode', v.mode);
    setCheck('v_auto_threshold', v.auto_threshold);
    setCheck('v_invert', v.invert);
    setCheck('v_show_mask', v.show_mask);
    setSlider('v_threshold', v.threshold);
    setSlider('v_min_area', v.min_area);
    setSlider('v_max_area', v.max_area);
    setSlider('v_min_circularity', v.min_circularity);
    setSlider('v_hough_param2', v.hough_param2);
    setSlider('v_search_radius', v.search_radius);
    setSlider('v_lock_px', v.lock_px);

    // 按模式显示/隐藏控件;自动阈值时禁用阈值滑块
    const mode = v.mode;
    document.querySelectorAll('[data-mode]').forEach((el) => { el.hidden = el.dataset.mode !== mode; });
    const autoT = !!v.auto_threshold;
    $('v_threshold').disabled = autoT;
    $('v_threshold').closest('.row').classList.toggle('off', autoT);

    // 实时读数
    const r = v.result || {};
    const found = $('r_found');
    if (!v.enabled) { found.textContent = '视觉识别未启用'; found.className = 'muted'; }
    else if (r.found) { found.textContent = '已找到焊盘'; found.className = 'okc'; }
    else { found.textContent = '未找到焊盘'; found.className = 'warnc'; }
    $('lockedBadge').hidden = !(v.enabled && r.found && r.locked);
    $('r_cx').textContent = fmtNum(r.cx, 1);
    $('r_cy').textContent = fmtNum(r.cy, 1);
    $('r_dx').textContent = fmtNum(r.dx, 2);
    $('r_dy').textContent = fmtNum(r.dy, 2);
    $('r_dist').textContent = fmtNum(r.dist_px, 2);
    $('r_dx_mm').textContent = fmtNum(r.dx_mm, 4);
    $('r_dy_mm').textContent = fmtNum(r.dy_mm, 4);
    $('r_dist_mm').textContent = fmtNum(r.dist_mm, 4);
    $('r_area').textContent = fmtNum(r.area, 1);
    $('r_circ').textContent = fmtNum(r.circularity, 3);
    $('r_hint').hidden = !(v.enabled && r.found && r.dist_mm == null);
  }

  function renderCalibration() {
    const s = state.s;
    if (!s) return;
    const cal = s.calibration || {}, saved = cal.saved;
    $('cal_none').hidden = !!saved;
    $('cal_info').hidden = !saved;
    if (saved) {
      const mm = saved.mm_per_pixel != null ? saved.mm_per_pixel : cal.mm_per_pixel;
      $('cal_mmpp').textContent = typeof mm === 'number' ? mm.toPrecision(6) : '--';
      $('cal_res').textContent = Array.isArray(saved.resolution) ? saved.resolution.join('×') : '--';
      $('cal_time').textContent = fmtTime(saved.saved_at);
    }
    $('cal_warn').hidden = !(saved && !cal.applies);
  }

  function renderHeadXY() {
    const result = state.headXY;
    const saved = result && result.calibration;
    const current = state.s && state.s.camera;
    let label = '读取中…', kind = '', reason = '正在读取已保存的局部标定结果。';
    if (saved && saved.accepted === false) {
      label = '实测结果 · 未通过精细验收'; kind = 'warn';
      reason = result.reason || '已完成测量，但精细验收未通过。';
    } else if (state.headXYError) {
      label = '状态不可用'; kind = 'warn'; reason = '读取失败：' + state.headXYError;
    } else if (result && !saved) {
      label = '未标定'; kind = 'warn'; reason = result.reason || '尚未保存头相机局部 XY 标定结果。';
    } else if (saved) {
      label = '已保存 · 当前不适用'; kind = 'warn';
      if (Date.now() - state.headXYCheckedAt > 8000) reason = '标定状态已过期，等待重新读取。';
      else if (!state.online || !current) reason = '等待当前相机状态，暂不能确认结果适用。';
      else if (state.modeSwitching) reason = '相机正在切换模式，等待确认分辨率。';
      else if (!current.running || current.kind === 'none') reason = '头相机未运行，暂不能使用已保存结果。';
      else if (current.name !== saved.camera.name || current.device !== saved.camera.device) reason = '当前相机与标定时不同，请重新标定。';
      else if (current.width !== saved.resolution[0] || current.height !== saved.resolution[1]) reason = '当前分辨率与标定时不同，请恢复原分辨率或重新标定。';
      else if (saved.accepted !== true || !result.calibrated || !result.applies) reason = result.reason || '当前相机状态不适用此结果。';
      else { label = saved.motion_strategy ? '局部有效 · 需正向靠近' : '局部标定有效'; kind = 'ok'; reason = result.reason; }
    }
    $('headXYStatus').textContent = label;
    $('headXYStatus').className = 'badge' + (kind ? ' ' + kind : '');
    $('headXYReason').textContent = reason || '';
    $('headXYInfo').hidden = !saved;
    $('headXYMatrices').hidden = !saved;
    $('headXYStrategy').hidden = !saved;
    if (!saved) return;
    $('headXYStrategy').className = saved.motion_strategy ? 'note warnbox' : 'note';
    $('headXYStrategy').textContent = saved.motion_strategy
      ? '本次测量采用先退让 0.5 mm、再沿 X/Y 正向靠近的方式；精度以验收结果为准。'
      : '本次测量采用普通直接移动；精度以验收结果为准。';
    const validation = saved.validation;
    $('headXYPrediction').textContent = fmtNum(validation.max_prediction_mm, 3) + ' mm';
    $('headXYClosure').textContent = fmtNum(validation.closure_max_mm, 3) + ' mm';
    $('headXYJitter').textContent = fmtNum(validation.jitter_px, 3) + ' px';
    $('headXYResolution').textContent = saved.resolution.join('×');
    $('headXYTime').textContent = fmtTime(saved.saved_at);
    const matrixText = (matrix) => matrix.map(row => '[ ' + row.map(v => fmtNum(v, 6)).join('  ') + ' ]').join('\n');
    $('headXYMatrixM').textContent = matrixText(saved.machine_delta_per_pixel);
    $('headXYMatrixJ').textContent = matrixText(saved.pixel_shift_per_machine_mm);
    $('headXYGeometry').textContent = `${saved.camera.name} · ${saved.camera.device}；` +
      `准星 [${saved.aim_px.join(', ')}] px；区域 [${saved.roi_px.join(', ')}] px；` +
      `标定原点 [${saved.origin_xy_mm.join(', ')}] mm。`;
  }

  /* ============================================================ 视频与画布 */
  const video = $('video');
  const cv = $('overlay');
  const ctx = cv.getContext('2d');

  /* ---------------------------------------------- 点击焊点居中：冻结图 + 单次任务 */
  const centerImage = $('centerReference');
  let centerEpoch = 0;
  const centerBusy = () => !!(state.center.pending || state.center.stopping ||
    state.center.uncertain || (state.center.data && state.center.data.busy));
  const centerFresh = () => !!state.center.data && !state.center.error &&
    Date.now() - state.center.checkedAt < 4000;
  function centerReferenceCurrent() {
    const d = state.center.data;
    if (!d || !d.reference_id || !d.reference_url) return false;
    const expires = d.reference_expires_at;
    return expires == null || (Number.isFinite(expires) && Date.now() < expires * 1000);
  }
  function centerReferenceMatchesMode() {
    const c = state.center, d = c.data;
    return !!(d && ((c.mode === 'calibrate' && d.reference_purpose === 'calibration' &&
      ['selecting', 'target_ready'].includes(d.phase)) ||
      (c.mode === 'center' && d.reference_purpose === 'centering' && d.prepared)));
  }
  function centerReferenceReady() {
    const c = state.center, d = c.data;
    // Empty IDs compare equal too; only replace the live stream with a decoded reference.
    return !!(centerReferenceCurrent() && centerReferenceMatchesMode() &&
      c.loadedId === d.reference_id && centerImage.complete &&
      centerImage.naturalWidth > 0 && centerImage.naturalWidth === d.width &&
      centerImage.naturalHeight === d.height);
  }
  function centerInputReady() {
    const c = state.center, d = c.data, camera = state.s && state.s.camera;
    return !centerBusy() && centerFresh() && centerReferenceReady() && !!(camera && camera.running &&
      camera.width === d.width && camera.height === d.height && !state.modeSwitching);
  }
  const centerCanClick = () => state.center.mode === 'center' && centerInputReady();
  const centerCanSelect = () => state.center.mode === 'calibrate' && centerInputReady();
  function centerCanPrepare() {
    const d = state.center.data, target = d && d.calibration_target;
    return centerCanSelect() && d.phase === 'target_ready' && !!(target &&
      Array.isArray(target.point_px) && target.point_px.length === 2 && target.point_px.every(Number.isFinite));
  }
  function resetCenterImage() {
    const c = state.center;
    c.generation++; c.loadedId = null; c.loadingKey = ''; c.gesture = null;
    centerImage.hidden = true;
  }
  function applyCenter(data) {
    if (!data || typeof data !== 'object' || typeof data.token !== 'string') throw new Error('点击居中状态格式错误');
    const c = state.center, prev = c.data;
    const newServer = prev && data.token !== prev.token;
    if (!newServer && prev && Number.isFinite(prev.revision) && Number.isFinite(data.revision) && data.revision < prev.revision) return;
    if (newServer || (prev && (prev.reference_id !== data.reference_id || prev.reference_purpose !== data.reference_purpose))) resetCenterImage();
    c.data = data; c.checkedAt = Date.now(); c.error = ''; c.uncertain = false;
    // Completion changes the view, never starts a movement. Explicit clicks remain required.
    if ((c.pending === 'prepare' || (prev && prev.busy)) && !data.busy && data.prepared && data.reference_purpose === 'centering' && c.mode === 'calibrate') {
      c.mode = 'center'; c.gesture = null;
    }
    renderCenter();
  }
  function loadCenterImage() {
    const c = state.center, d = c.data;
    if (!centerReferenceCurrent() || !centerReferenceMatchesMode() || d.busy || c.pending || c.error) return;
    const key = d.reference_id + '|' + d.reference_url;
    if (c.loadedId === d.reference_id || c.loadingKey === key) return;
    let url;
    try {
      url = new URL(d.reference_url, window.location.href);
      if (url.origin !== window.location.origin) throw new Error('参考图必须来自当前相机服务');
    } catch (error) { c.error = error.message; return; }
    c.loadingKey = key; c.loadedId = null;
    const generation = ++c.generation, referenceId = d.reference_id, mode = c.mode;
    // 先独立加载，只有属于当前版本的图才能进入可点击状态。
    const preload = new Image();
    preload.onload = async () => {
      if (generation !== c.generation || c.mode !== mode || !c.data || c.data.reference_id !== referenceId) return;
      if (preload.naturalWidth !== d.width || preload.naturalHeight !== d.height) {
        c.error = '参考图尺寸不匹配，请重新拍图'; c.loadingKey = ''; renderCenter(); return;
      }
      centerImage.src = url.href;
      try { if (centerImage.decode) await centerImage.decode(); }
      catch (_) { c.error = '参考图解码失败，请重新拍图'; c.loadingKey = ''; renderCenter(); return; }
      if (generation !== c.generation || c.mode !== mode || !c.data || c.data.reference_id !== referenceId) return;
      c.loadedId = referenceId; c.loadingKey = ''; renderCenter();
    };
    preload.onerror = () => {
      if (generation !== c.generation) return;
      c.error = '参考图加载失败，请重新拍图'; c.loadingKey = ''; renderCenter();
    };
    preload.src = url.href;
  }
  function renderCenter() {
    const c = state.center, d = c.data, inCenter = c.mode === 'center', inCalibrate = c.mode === 'calibrate', active = centerBusy();
    const labels = { idle: '尚未标定', selecting: '请在冻结图上选标记', target_ready: '标记已锁定 · 等待启动',
      preparing: '正在标定与检查', calibrating: '正在标定与检查', ready: '局部检查通过 · 试运行',
      running: '正在居中', centering: '正在居中', success: '已居中（视觉）', error: '未完成 · 查看原因',
      failed: '未完成', stopped: '已停止', capturing: '正在拍图', capturing_selection: '正在拍图 · 不移动' };
    for (const [id, mode] of [['modeMeasure', 'measure'], ['modeCalibrate', 'calibrate'], ['modeCenter', 'center']]) {
      $(id).setAttribute('aria-pressed', String(c.mode === mode));
      $(id).classList.toggle('ghost', c.mode !== mode);
      $(id).disabled = active;
    }
    $('centerSelection').disabled = active || !centerFresh() || state.modeSwitching;
    $('centerPrepare').disabled = !centerCanPrepare() || !$('centerClearance').checked;
    $('centerClearance').disabled = active;
    $('centerRadius').disabled = active;
    $('centerCapture').disabled = active || !centerFresh() || !(d && d.prepared && d.reference_purpose === 'centering');
    $('centerStop').disabled = c.stopping || !(d && d.token);
    const frozen = (inCenter || inCalibrate) && !active && centerFresh() && centerReferenceReady();
    centerImage.hidden = !frozen;
    video.hidden = !!frozen;
    cv.style.cursor = inCenter || inCalibrate ? (centerInputReady() ? 'crosshair' : 'not-allowed') : 'crosshair';
    $('centerModeHint').textContent = c.mode === 'measure'
      ? '测距模式：点击画面设置 P1、P2，不会移动机头。'
      : active ? '正在运动或处理请求，显示实时画面；暂时不能选新点。Esc 可停止。'
      : inCalibrate && centerCanSelect() ? '标定选点：点击同一平面的清晰标记，蓝框内只保留该平面的纹理。选点不会移动；选好后再点击“② 自动标定”。'
      : inCalibrate ? '实时预览：请先点击“① 拍图选标记”。此模式点击只选标记，不移动机头；参考图过期后重新拍图。'
      : centerCanClick() ? '冻结参考图：点击焊点将立即启动小步居中。绿色十字是相机中心；重新拍图可更新画面。'
      : d && d.prepared ? '实时预览：参考图尚未加载或已经过期，请点击“重新拍图”；当前点击不会移动。'
      : '实时预览：尚未通过本次局部检查。请先拍图选标记，再启动自动标定；当前点击不会移动。';
    $('centerModeHint').className = 'note' + (inCenter || inCalibrate ? ' warn' : '');
    const status = $('centerStatus');
    status.textContent = c.stopping ? '正在停止…' : c.pending ? '请求处理中…' : c.error ? '服务或图像不可用' : d ? (labels[d.phase] || d.phase || '试运行') : '连接中…';
    status.className = 'badge ' + (c.error || (d && ['error', 'failed', 'stopped'].includes(d.phase)) ? 'warn' : d && d.phase === 'success' ? 'ok' : '');
    $('centerMessage').textContent = c.error || (d && d.message) || '正在连接点击居中服务。';
    $('centerActionMessage').textContent = c.actionMessage;
    $('centerActionMessage').className = 'note' + (c.actionMessage ? ' warn' : '');
    const target = d && d.calibration_target;
    $('centerTarget').textContent = target && Array.isArray(target.point_px)
      ? '标记 (' + target.point_px.map(v => fmtNum(v, 1)).join(', ') + ') px · 半径 ' + fmtNum(target.radius_px, 0) + ' px'
      : '尚未选定标记。拍图后，在画面中点击一次。';
    $('calStepSelect').classList.toggle('current', !target && !(d && d.prepared));
    $('calStepSelect').classList.toggle('done', !!target);
    $('calStepPrepare').classList.toggle('current', !!target && !(d && d.prepared));
    $('calStepPrepare').classList.toggle('done', !!(d && d.prepared));
    $('calStepCenter').classList.toggle('current', !!(d && d.prepared));
    const xy = d && d.current_xy;
    $('centerXY').textContent = Array.isArray(xy) ? xy.map(v => fmtNum(v, 2)).join(', ') + ' mm' : '--';
    const error = d && d.error_px;
    $('centerError').textContent = Number.isFinite(error) ? fmtNum(error, 2) + ' px' : '--';
    $('centerProgress').textContent = d && Array.isArray(d.history)
      ? d.history.filter(item => item.kind === 'move').length + ' 次小步移动' : '--';
    const validation = d && d.validation;
    const check = validation && (validation.max_prediction_mm ?? validation.prediction_mm ?? validation.validation_mm);
    $('centerValidation').textContent = Number.isFinite(check)
      ? '独立 ' + fmtNum(check, 3) + ' mm' + (Number.isFinite(validation.closure_mm) ? ' / 回程 ' + fmtNum(validation.closure_mm, 3) + ' mm' : '')
      : validation ? '已记录（见状态说明）' : '--';
    const mm = value => Number.isFinite(value) ? fmtNum(value, 3) + ' mm' : '--';
    $('centerRepeatability').textContent = validation ? mm(validation.fit_max_mm) + ' / ' + mm(validation.repeatability_mm) : '--';
    const backlash = validation && validation.backlash;
    $('centerBacklash').textContent = backlash ? mm(backlash.x_mm) + ' / ' + mm(backlash.y_mm) : '--';
    $('centerApproach').textContent = validation ? mm(validation.approach_mm) : '--';
    const settling = validation && validation.settling;
    $('centerSettling').textContent = settling
      ? (Number.isFinite(settling.max_motion_px ?? settling.max_drift_px) ? '最大漂移 ' + fmtNum(settling.max_motion_px ?? settling.max_drift_px, 3) + ' px' : '连续帧检查已记录') : '--';
    $('centerAcceptance').textContent = d && d.prepared && validation && validation.passed === true
      ? '本次局部检查通过，可试运行相机居中；镜头畸变与针尖落点精度尚未验收。'
      : validation && validation.passed === false ? '本次局部检查未通过，点选移动保持关闭。调整固定或光照后，从①重新拍图。'
      : '尚未完成本次局部检查；完整精度与针尖落点仍待实机验收。';
    const report = $('centerReport');
    report.hidden = true; report.removeAttribute('href');
    if (d && typeof d.report_url === 'string') {
      try {
        const url = new URL(d.report_url, window.location.href);
        if (url.origin === window.location.origin && url.pathname.startsWith('/api/head/center/')) {
          report.href = url.href; report.hidden = false;
        }
      } catch (_) { /* Invalid report links stay hidden. */ }
    }
    loadCenterImage();
    drawOverlay();
  }
  async function centerPost(action, body) {
    const c = state.center, token = c.data && c.data.token;
    if (!token) throw new Error('尚未取得控制会话，请等待状态连接');
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 10000);
    try {
      const r = await fetch('/api/head/center/' + action, { method: 'POST', cache: 'no-store',
        signal: controller.signal, headers: { 'Content-Type': 'application/json', 'X-Center-Token': token },
        body: JSON.stringify(body || {}) });
      const data = await r.json();
      if (!r.ok) throw new Error(data.error || ('HTTP ' + r.status));
      return data;
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('请求超时，动作可能已开始；正在读取真实状态，请勿重复点击');
      throw error;
    } finally { clearTimeout(timer); }
  }
  async function centerAction(action, body) {
    const c = state.center;
    if (centerBusy()) return;
    c.pending = action; c.actionMessage = ''; c.gesture = null; centerEpoch++;
    renderCenter();
    try { applyCenter(await centerPost(action, body)); }
    catch (error) { c.actionMessage = error.message; c.uncertain = true; }
    finally { c.pending = ''; centerEpoch++; renderCenter(); }
  }
  async function stopCenter() {
    const c = state.center;
    if (c.stopping || !(c.data && c.data.token)) return;
    c.stopping = true; c.gesture = null; c.actionMessage = '正在停止；停止后需要重新回零。'; centerEpoch++;
    renderCenter();
    try { applyCenter(await centerPost('stop', {})); }
    catch (error) { c.actionMessage = '停止请求未确认：' + error.message; c.uncertain = true; }
    finally { c.stopping = false; centerEpoch++; renderCenter(); }
  }
  function selectCenterMode(mode) {
    if (centerBusy()) return;
    if (!['measure', 'calibrate', 'center'].includes(mode)) return;
    if (state.center.mode !== mode) resetCenterImage();
    state.center.mode = mode; state.center.gesture = null; state.measure.drag = -1;
    renderCenter();
  }
  $('modeMeasure').addEventListener('click', () => selectCenterMode('measure'));
  $('modeCalibrate').addEventListener('click', () => selectCenterMode('calibrate'));
  $('modeCenter').addEventListener('click', () => selectCenterMode('center'));
  $('centerClearance').addEventListener('change', renderCenter);
  $('centerSelection').addEventListener('click', () => {
    if (centerBusy() || !centerFresh()) return;
    if (chCtl.busy || chCtl.patch || state.modeSwitching) { toast('请等待相机设置提交完成'); return; }
    selectCenterMode('calibrate'); resetCenterImage();
    $('centerClearance').checked = false;
    centerAction('selection', {});
  });
  $('centerRadius').addEventListener('change', () => {
    const d = state.center.data, target = d && d.calibration_target;
    if (!centerCanSelect() || !target || !Array.isArray(target.point_px)) { drawOverlay(); return; }
    const radius = Number($('centerRadius').value);
    if (!Number.isInteger(radius) || radius < 16 || radius > 64) return;
    $('centerClearance').checked = false;
    centerAction('target', { reference_id: d.reference_id, point: target.point_px, radius_px: radius });
  });
  $('centerPrepare').addEventListener('click', () => {
    if (!$('centerClearance').checked || !centerCanPrepare()) return;
    if (chCtl.busy || chCtl.patch || state.modeSwitching) { toast('请等待相机设置提交完成'); return; }
    const referenceId = state.center.data.reference_id;
    resetCenterImage();
    $('centerClearance').checked = false; // 下一次重新准备需按新的起点重新确认空间。
    centerAction('prepare', { clearance_confirmed: true, reference_id: referenceId });
  });
  $('centerCapture').addEventListener('click', () => {
    if (!centerFresh()) return;
    selectCenterMode('center'); resetCenterImage(); centerAction('capture', {});
  });
  $('centerStop').addEventListener('click', stopCenter);

  // 图传断开时 1 秒后自动重连
  let reconnectTimer = 0;
  video.addEventListener('error', () => {
    if (reconnectTimer) return;
    reconnectTimer = setTimeout(() => { reconnectTimer = 0; reloadStream(); }, 1000);
  });
  function reloadStream() { video.src = '/stream.mjpg?t=' + Date.now(); }

  // canvas 内部分辨率 = 相机帧像素尺寸;分辨率变化时同步,并清掉旧分辨率下的测距点
  function syncCanvas(c) {
    if (!c || !c.width || !c.height) return;
    $('videoWrap').style.setProperty('--ar', c.width / c.height);
    if (cv.width !== c.width || cv.height !== c.height) {
      cv.width = c.width;   // 设置 width/height 会同时清空画布
      cv.height = c.height;
      if (state.measure.pts.length) {
        state.measure.pts = [];
        state.measure.drag = -1;
        toast('分辨率已变化,测距点已清除', 'info');
      }
      renderMeasure();
    }
  }

  /* ------------------------------------------------------------ 测距 */
  const HIT_PX = 10; // 端点命中半径(屏幕像素)
  const scale = () => { const r = cv.getBoundingClientRect(); return r.width > 0 ? cv.width / r.width : 1; };

  function toImg(e) {
    const r = cv.getBoundingClientRect();
    const x = (e.clientX - r.left) * cv.width / r.width;
    const y = (e.clientY - r.top) * cv.height / r.height;
    const c1 = (v, max) => Math.round(Math.max(0, Math.min(max, v)) * 10) / 10;
    return [c1(x, cv.width), c1(y, cv.height)];
  }
  function hitTest(p) {
    const k = scale();
    let best = -1, bd = HIT_PX;
    state.measure.pts.forEach((q, i) => {
      const d = Math.hypot(q[0] - p[0], q[1] - p[1]) / k;
      if (d <= bd) { bd = d; best = i; }
    });
    return best;
  }

  cv.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    e.preventDefault();
    if (state.center.mode !== 'measure') {
      if (!centerCanClick() && !centerCanSelect()) return;
      const r = cv.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0 || e.clientX < r.left || e.clientX >= r.right || e.clientY < r.top || e.clientY >= r.bottom) return;
      state.center.gesture = { id: e.pointerId, clientX: e.clientX, clientY: e.clientY,
        point: toImg(e), referenceId: state.center.data.reference_id, mode: state.center.mode };
      cv.setPointerCapture(e.pointerId);
      return;
    }
    if (centerBusy()) return;
    const m = state.measure, p = toImg(e);
    const hit = m.pts.length === 2 ? hitTest(p) : -1; // 只有两点都已设置时才可抓取端点
    if (hit >= 0) m.drag = hit;                // 抓住已有端点微调
    else {
      if (m.pts.length >= 2) m.pts = [];       // 第三次点击:重新开始
      m.pts.push(p);
      m.drag = m.pts.length - 1;               // 按住可继续微调刚放下的点
    }
    cv.setPointerCapture(e.pointerId);
    renderMeasure();
  });
  cv.addEventListener('pointermove', (e) => {
    if (state.center.mode !== 'measure') {
      const gesture = state.center.gesture;
      if (gesture && Math.hypot(e.clientX - gesture.clientX, e.clientY - gesture.clientY) > 6) state.center.gesture = null;
      return;
    }
    const m = state.measure;
    if (m.drag >= 0) { m.pts[m.drag] = toImg(e); renderMeasure(); }
    else cv.style.cursor = hitTest(toImg(e)) >= 0 ? 'grab' : 'crosshair';
  });
  const endDrag = (e) => {
    state.measure.drag = -1;
    const c = state.center, gesture = c.gesture;
    c.gesture = null;
    if (e.type === 'pointercancel' || !gesture || gesture.id !== e.pointerId || gesture.mode !== c.mode ||
        (!centerCanClick() && !centerCanSelect()) || gesture.referenceId !== c.data.reference_id ||
        Math.hypot(e.clientX - gesture.clientX, e.clientY - gesture.clientY) > 6) return;
    if (c.mode === 'calibrate' && centerCanSelect()) {
      const radius = Number($('centerRadius').value);
      if (!Number.isInteger(radius) || radius < 16 || radius > 64) return;
      $('centerClearance').checked = false;
      centerAction('target', { reference_id: gesture.referenceId, point: gesture.point, radius_px: radius });
    } else if (c.mode === 'center' && centerCanClick()) {
      centerAction('start', { reference_id: gesture.referenceId, point: gesture.point });
    }
  };
  cv.addEventListener('pointerup', endDrag);
  cv.addEventListener('pointercancel', endDrag);

  function clearMeasure() {
    state.measure.pts = [];
    state.measure.drag = -1;
    setMsg($('calMsg'), '');
    renderMeasure();
  }
  $('btnClear').addEventListener('click', clearMeasure);
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape' || e.repeat) return;
    e.preventDefault();
    if (state.center.mode === 'center' || centerBusy()) stopCenter();
    else if (state.center.mode === 'calibrate') { state.center.gesture = null; renderCenter(); }
    else clearMeasure();
  });
  $('realMm').addEventListener('input', renderMeasure);

  // 由两点计算 dx/dy/距离/夹角
  function calcMeasure() {
    const p = state.measure.pts;
    if (p.length < 2) return null;
    const dx = p[1][0] - p[0][0], dy = p[1][1] - p[0][1];
    const dist = Math.hypot(dx, dy);
    // 屏幕上逆时针为正:atan2(-dy, dx);用 0-dy 避免 -0 导致 -180
    let ang = Math.atan2(0 - dy, dx) * 180 / Math.PI;
    if (Math.abs(ang + 180) < 0.005) ang = 180;
    return { dx, dy, dist, ang };
  }

  function renderMeasure() {
    const pts = state.measure.pts, m = calcMeasure();
    const pt = (p) => p ? `(${p[0].toFixed(1)}, ${p[1].toFixed(1)})` : '--';
    $('m_p1').textContent = pt(pts[0]);
    $('m_p2').textContent = pt(pts[1]);
    $('m_dx').textContent = m ? fmtNum(m.dx, 1) : '--';
    $('m_dy').textContent = m ? fmtNum(m.dy, 1) : '--';
    $('m_dist').textContent = m ? fmtNum(m.dist, 2) + ' px' : '--';
    $('m_angle').textContent = m ? fmtNum(m.ang, 2) + '°' : '--';

    const real = parseFloat($('realMm').value);
    const mmpp = m && m.dist > 0 && real > 0 ? real / m.dist : null;
    $('m_mmpp').textContent = mmpp ? mmpp.toPrecision(6) : '--';
    $('btnSaveCal').disabled = !mmpp || state.saving;

    // 若已有有效标定,额外显示按标定换算的毫米距离
    const cal = state.s && state.s.calibration;
    const useCal = m && cal && cal.applies && typeof cal.mm_per_pixel === 'number';
    $('m_calmm_row').hidden = !useCal;
    if (useCal) $('m_calmm').textContent = (m.dist * cal.mm_per_pixel).toFixed(3);

    drawOverlay();
  }

  // canvas 只画测距点和连线;线宽/字号按 (canvas 像素 / 屏幕像素) 换算,保证屏幕上大小恒定
  function drawOverlay() {
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (state.center.mode !== 'measure') { drawCenterOverlay(); return; }
    const pts = state.measure.pts;
    if (!pts.length) return;
    const k = scale();
    const YEL = '#ffe600', BLK = 'rgba(0,0,0,0.9)';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    if (pts.length === 2) {
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.strokeStyle = BLK; ctx.lineWidth = 4.5 * k; ctx.stroke();
      ctx.strokeStyle = YEL; ctx.lineWidth = 1.75 * k; ctx.stroke();
    }
    // 端点:小圆 + 十字
    pts.forEach((p) => {
      const arm = 9 * k, r = 4 * k;
      const path = () => {
        ctx.beginPath();
        ctx.moveTo(p[0] - arm, p[1]); ctx.lineTo(p[0] + arm, p[1]);
        ctx.moveTo(p[0], p[1] - arm); ctx.lineTo(p[0], p[1] + arm);
        ctx.moveTo(p[0] + r, p[1]); ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
      };
      path(); ctx.strokeStyle = BLK; ctx.lineWidth = 4 * k; ctx.stroke();
      path(); ctx.strokeStyle = YEL; ctx.lineWidth = 1.6 * k; ctx.stroke();
    });

    // 文字标签(黄字黑描边)
    ctx.font = `bold ${13 * k}px sans-serif`;
    ctx.textBaseline = 'alphabetic';
    const label = (text, x, y) => {
      const w = ctx.measureText(text).width;
      // 靠近边缘时翻转到另一侧,避免被裁掉
      let tx = x + 8 * k, ty = y - 8 * k;
      if (tx + w > cv.width - 2 * k) tx = x - 8 * k - w;
      if (ty < 14 * k) ty = y + 18 * k;
      ctx.lineWidth = 3.5 * k; ctx.strokeStyle = BLK; ctx.strokeText(text, tx, ty);
      ctx.fillStyle = YEL; ctx.fillText(text, tx, ty);
    };
    pts.forEach((p, i) => label('P' + (i + 1), p[0], p[1]));
    if (pts.length === 2) {
      const m = calcMeasure();
      label(m.dist.toFixed(2) + ' px', (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2 + 22 * k);
    }
  }

  function drawCenterOverlay() {
    const c = state.center, d = c.data;
    if (!d) return;
    const k = scale(), aim = Array.isArray(d.aim_px) ? d.aim_px : [cv.width / 2, cv.height / 2];
    const cross = (point, color, radius, title) => {
      if (!Array.isArray(point) || point.length !== 2 || !point.every(Number.isFinite)) return;
      ctx.beginPath(); ctx.moveTo(point[0] - radius * k, point[1]); ctx.lineTo(point[0] + radius * k, point[1]);
      ctx.moveTo(point[0], point[1] - radius * k); ctx.lineTo(point[0], point[1] + radius * k);
      ctx.lineWidth = 4 * k; ctx.strokeStyle = '#111'; ctx.stroke();
      ctx.lineWidth = 1.8 * k; ctx.strokeStyle = color; ctx.stroke();
      if (title) {
        ctx.font = `bold ${12 * k}px sans-serif`; ctx.lineWidth = 3 * k; ctx.strokeStyle = '#111';
        const x = Math.min(cv.width - 90 * k, point[0] + 10 * k), y = Math.max(18 * k, point[1] - 10 * k);
        ctx.strokeText(title, x, y); ctx.fillStyle = color; ctx.fillText(title, x, y);
      }
    };
    cross(aim, '#3ddc84', 18, '相机中心');
    // 活动画面与轮询不同步，运动中只画固定准星，避免显示滞后的目标位置。
    if (!centerImage.hidden && centerReferenceReady()) {
      if (c.mode === 'calibrate') {
        const target = d.calibration_target;
        if (target && Array.isArray(target.point_px) && target.point_px.length === 2 && target.point_px.every(Number.isFinite)) {
          const point = target.point_px, radius = Number(target.radius_px);
          if (Number.isFinite(radius) && radius >= 16 && radius <= 64) {
            ctx.lineWidth = 2 * k; ctx.strokeStyle = '#3ea6ff';
            ctx.strokeRect(point[0] - radius, point[1] - radius, radius * 2, radius * 2);
          }
          cross(point, '#3ea6ff', 8, '标定标记 · 不移动');
        }
      } else cross(d.target_px, '#ffb648', 9, '所选位置');
    }
  }

  // 画布显示尺寸变化(窗口缩放/布局变化)时重画,以保持线宽恒定
  if (window.ResizeObserver) new ResizeObserver(drawOverlay).observe(cv);
  window.addEventListener('resize', drawOverlay);

  /* ------------------------------------------------------ 标定保存 */
  $('btnSaveCal').addEventListener('click', async () => {
    const msg = $('calMsg'), btn = $('btnSaveCal');
    const m = calcMeasure(), pts = state.measure.pts;
    const real = parseFloat($('realMm').value);
    if (!m || !(m.dist > 0)) { setMsg(msg, '请先在画面上标出两个不重合的点', 'err'); return; }
    if (!(real > 0)) { setMsg(msg, '请输入大于 0 的真实物理距离 (mm)', 'err'); return; }
    state.saving = true;
    btn.disabled = true;
    setMsg(msg, '保存中…', '');
    try {
      const resp = await api('POST', '/api/calibration', {
        pixel_distance: Number(m.dist.toFixed(4)),
        real_distance_mm: real,
        points: [pts[0].slice(), pts[1].slice()],
      });
      epoch++;
      applyState(resp, Date.now());
      setMsg(msg, '已保存', 'ok');
    } catch (err) {
      setMsg(msg, '保存失败:' + err.message, 'err');
      toast('保存标定失败:' + err.message);
    } finally {
      state.saving = false;
      renderMeasure();
    }
  });

  /* ------------------------------------------------------ 快照 */
  $('btnSnap').addEventListener('click', async () => {
    const msg = $('snapMsg'), btn = $('btnSnap');
    btn.disabled = true;
    setMsg(msg, '保存中…', '');
    try {
      const r = await api('POST', '/api/snapshot', {});
      msg.textContent = '已保存:' + (r.path || r.filename || '') + ' ';
      if (r.url) {
        const a = document.createElement('a');
        a.href = r.url; a.target = '_blank'; a.rel = 'noopener';
        a.textContent = '打开图片';
        msg.appendChild(a);
      }
      msg.className = 'note ok';
      msg.hidden = false;
    } catch (err) {
      setMsg(msg, '快照失败:' + err.message, 'err');
      toast('快照失败:' + err.message);
    } finally {
      btn.disabled = false;
    }
  });

  /* ------------------------------------------------------ 轮询 */
  async function pollState() {
    const e0 = epoch, t0 = Date.now();
    try {
      const s = await api('GET', '/api/state', undefined, 2500);
      if (state.online === false) reloadStream(); // 后端恢复后重连视频流
      state.online = true;
      if (e0 === epoch) applyState(s, t0); // POST 在期间返回过则丢弃这份旧数据
      else renderStatus();
    } catch (err) {
      // 切换分辨率期间后端重启采集,轮询短暂失败属正常,不报"连接中断"
      if (!state.modeSwitching) state.online = false;
      renderStatus();
      renderHeadXY();
    }
    setTimeout(pollState, state.online ? 250 : 1000);
  }

  async function refreshControls() {
    if (chCtl.busy || chCtl.patch) return;
    const e0 = ctlEpoch, t0 = Date.now();
    try {
      const c = await api('GET', '/api/controls', undefined, 3000);
      if (e0 === ctlEpoch && !chCtl.busy && !chCtl.patch) {
        state.ctl = c;
        renderSince = t0;
        renderControls();
      }
      setMsg($('ctlMsg'), '');
    } catch (err) {
      if (!state.ctl) setMsg($('ctlMsg'), '读取相机参数失败:' + err.message, 'err');
    }
  }
  async function pollControls() {
    await refreshControls();
    setTimeout(pollControls, 1500);
  }

  async function pollHeadXY() {
    try {
      state.headXY = await api('GET', '/api/head/xy-calibration', undefined, 2500);
      state.headXYCheckedAt = Date.now();
      state.headXYError = '';
    } catch (err) {
      state.headXYError = err.message;
    }
    renderHeadXY();
    setTimeout(pollHeadXY, 3000);
  }

  async function pollCenter() {
    const e0 = centerEpoch;
    try {
      const result = await api('GET', '/api/head/center/state', undefined, 2500);
      if (e0 === centerEpoch && !state.center.pending && !state.center.stopping) applyCenter(result);
    } catch (error) {
      if (e0 === centerEpoch) { state.center.error = error.message; renderCenter(); }
    }
    setTimeout(pollCenter, state.center.mode !== 'measure' || centerBusy() ? 500 : 2000);
  }

  /* ------------------------------------------------------ 启动 */
  renderAll();
  pollState();
  pollControls();
  pollHeadXY();
  pollCenter();
})();
