/* 飞针测试机 - 全局俯拍相机页面(原生 JS,无依赖,自包含)
 *
 * 结构:
 *   state            单一状态对象(服务端状态 s、相机参数 ctl、标定点表 cal、基准点表 fid ...)
 *   render*()        根据 state 刷新界面;正在交互的控件(busy / 聚焦)不会被覆盖
 *   Channel          节流提交队列(约 80ms 合并一次 POST,同一时刻只有一个请求在途)
 *   pollState()      约 3Hz 轮询 /api/global/state;pollControls() 约 1Hz 轮询 /api/global/controls
 *
 * 注意:网格 / FPS 文字 / PCB 外框 / 坐标轴 / 基准点标记都由后端画进视频流,
 * 这里的 canvas 只画「标定点」。
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const API = '/api/global';
  const THROTTLE_MS = 80;

  /* ---------------------------------------------------------------- 状态 */
  const state = {
    s: null,              // 最近一次完整状态 (/api/global/state)
    ctl: null,            // 最近一次相机参数 (/api/global/controls)
    online: null,         // null=尚未连接, true/false=轮询是否成功
    act: 'none',          // 点击动作: none / add / pick
    modeSwitching: false,
    modeSig: '',          // 相机模式下拉框的选项签名,避免无谓重建
    locating: false,      // 定位请求进行中
    bgBusy: false,        // 采集/清除背景进行中
    calBusy: false,       // 标定提交进行中
    picking: false,       // 吸取颜色请求进行中
    fidSaving: false,
    tgtSig: null,         // 目标列表的签名
    // 标定点表:px 为图像像素,mm 为用户填写的机床坐标(null=未填)
    cal: { pts: [], res: null, sel: -1, drag: -1, edited: false, loaded: false },
    // 基准点表:本地编辑副本,dirty=有未保存修改
    fid: { rows: [], dirty: false, seq: 0 },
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
  const isNum = (v) => typeof v === 'number' && isFinite(v);
  function fmtNum(v, d) {
    if (!isNum(v)) return '--';
    let s = v.toFixed(d);
    if (/^-0(\.0+)?$/.test(s)) s = s.slice(1); // 避免 "-0.00"
    return s;
  }
  const isPair = (a) => Array.isArray(a) && a.length >= 2 && isNum(a[0]) && isNum(a[1]);
  const fmtPx = (a) => isPair(a) ? `(${fmtNum(a[0], 1)}, ${fmtNum(a[1], 1)})` : '--';
  const fmtMmPair = (a) => isPair(a) ? `X ${fmtNum(a[0], 2)}  Y ${fmtNum(a[1], 2)}` : '--';
  const pad2 = (n) => String(n).padStart(2, '0');
  function fmtTime(iso) {
    if (isNum(iso)) iso = iso < 1e11 ? iso * 1000 : iso; // 兼容 epoch 秒/毫秒
    const d = new Date(iso);
    if (!iso || isNaN(d.getTime())) return iso || '--';
    return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ` +
           `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())}`;
  }
  const fmtRes = (r) => Array.isArray(r) ? r.join('×') : (r ? String(r) : '--');
  const isObj = (o) => o && typeof o === 'object' && !Array.isArray(o);
  function deepMerge(t, src) {
    for (const k of Object.keys(src)) {
      if (isObj(src[k])) { if (!isObj(t[k])) t[k] = {}; deepMerge(t[k], src[k]); }
      else t[k] = src[k];                       // 数组整体替换
    }
    return t;
  }
  const decimals = (step) => {
    const s = String(step || 1);
    return s.indexOf('.') < 0 ? 0 : s.length - s.indexOf('.') - 1;
  };

  /* toast:非阻塞提示 */
  function toast(msg, kind) {
    const box = $('toasts');
    for (const el of box.children) if (el.textContent === msg) return; // 去重
    const el = document.createElement('div');
    el.className = 'toast ' + (kind || 'err');
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => el.remove(), kind === 'err' || !kind ? 5000 : 4500);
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
  const chSettings = new Channel(API + '/settings', (resp, sentAt) => {
    epoch++;
    if (chSettings.patch) deepMerge(resp, chSettings.patch);
    applyState(resp, sentAt);
  });
  const chCtl = new Channel(API + '/controls', (resp, sentAt) => {
    ctlEpoch++;
    state.ctl = resp;
    renderSince = sentAt;
    renderControls();
  });

  /* 乐观更新本地状态并提交 settings(stream / overlay / locate / board 的部分字段) */
  function sendSettings(patch, ids) {
    if (!state.s) return;
    deepMerge(state.s, patch);
    chSettings.push(patch, ids);
  }
  function sendControls(patch, ids) {
    if (!state.ctl) return;
    chCtl.push(patch, ids);
  }
  // 非节流类 POST(定位/背景/标定/基准点...)返回完整 state:作废在途的旧轮询并应用
  function applyPost(resp) {
    epoch++;
    if (resp && typeof resp === 'object' && resp.camera) applyState(resp, Date.now());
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
      if (opt.post) v = opt.post(v);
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
    if (!isNum(value)) return;
    if (busy(id)) return;
    r.el.value = r.toPos(value);
    r.out.textContent = r.fmt(value);
  }
  function setCheck(id, v) { if (!busy(id)) $(id).checked = !!v; }
  function setSelect(id, v) {
    if (busy(id) || v === null || v === undefined) return;
    const el = $(id), sv = String(v);
    if (![...el.options].some((o) => o.value === sv)) {
      const o = document.createElement('option');
      o.value = sv; o.textContent = sv; el.appendChild(o);
    }
    el.value = sv;
  }
  // 数字输入框:聚焦时不覆盖
  function setInput(id, v) {
    const el = $(id);
    if (document.activeElement === el || busy(id)) return;
    const str = isNum(v) ? String(v) : '';
    if (el.value === str) return;
    if (str !== '' && parseFloat(el.value) === v) return;
    el.value = str;
  }
  // 禁用/灰显一组控件
  function setGroup(groupId, enabled, ids) {
    $(groupId).classList.toggle('off', !enabled);
    ids.forEach((id) => { $(id).disabled = !enabled; });
  }

  function bindCheck(id, fn) {
    $(id).addEventListener('change', (e) => { touch(id); fn(e.target.checked); renderAll(); });
  }
  function bindSelect(id, section, key, conv) {
    $(id).addEventListener('change', (e) => {
      touch(id);
      sendSettings({ [section]: { [key]: conv ? conv(e.target.value) : e.target.value } }, [id]);
      renderAll();
    });
  }

  /* ------------------------------------------------------ 设置类控件绑定 */
  function sectionSlider(id, section, key, o) {
    return regSlider(id, Object.assign({
      onInput: (v) => sendSettings({ [section]: { [key]: v } }, [id]),
    }, o));
  }

  // --- 定位参数 (locate)
  bindCheck('loc_live', (v) => sendSettings({ locate: { live: v } }, ['loc_live']));
  bindCheck('loc_auto_threshold', (v) => sendSettings({ locate: { auto_threshold: v } }, ['loc_auto_threshold']));
  bindCheck('loc_invert', (v) => sendSettings({ locate: { invert: v } }, ['loc_invert']));
  bindCheck('loc_flip_180', (v) => sendSettings({ locate: { flip_180: v } }, ['loc_flip_180']));
  bindSelect('loc_mode', 'locate', 'mode');
  bindSelect('loc_long_axis', 'locate', 'expect_long_axis');

  sectionSlider('loc_diff_threshold', 'locate', 'diff_threshold', { min: 5, max: 120, step: 1, round: true });
  sectionSlider('loc_threshold', 'locate', 'threshold', { min: 0, max: 255, step: 1, round: true });
  // blur:仅奇数(最小 1,步长 2)
  sectionSlider('loc_blur', 'locate', 'blur', {
    min: 1, max: 31, step: 2, round: true,
    post: (v) => (v % 2 === 0 ? v + 1 : v),
  });

  // HSV:每个分量一个滑块,提交时整个数组一起发
  ['lo', 'hi'].forEach((which) => {
    [179, 255, 255].forEach((max, i) => {
      const id = `loc_hsv_${which}_${i}`, key = 'hsv_' + which;
      regSlider(id, {
        min: 0, max, step: 1, round: true,
        onInput: (v) => {
          const cur = state.s && state.s.locate && state.s.locate[key];
          const arr = Array.isArray(cur) && cur.length === 3 ? cur.slice() : [0, 0, 0];
          arr[i] = v;
          sendSettings({ locate: { [key]: arr } }, [id]);
          renderAll();
        },
      });
    });
  });

  // 面积占比滑块(对数刻度 0.1–90 %);保持 min <= max,拖动一个越过另一个时把另一个一并推开
  const areaLog = { min: () => 0.1, max: () => 90 };
  const fmtPct = (v) => v.toFixed(1) + ' %';
  const round2 = (v) => Math.round(v * 100) / 100;
  regSlider('loc_min_area', {
    log: areaLog, fmt: fmtPct, post: round2,
    onInput: (v) => {
      const patch = { min_area_pct: v };
      const mx = state.s && state.s.locate && state.s.locate.max_area_pct;
      if (isNum(mx) && v > mx) { patch.max_area_pct = v; pushSlider('loc_max_area', v); }
      sendSettings({ locate: patch }, ['loc_min_area', 'loc_max_area']);
    },
  });
  regSlider('loc_max_area', {
    log: areaLog, fmt: fmtPct, post: round2,
    onInput: (v) => {
      const patch = { max_area_pct: v };
      const mn = state.s && state.s.locate && state.s.locate.min_area_pct;
      if (isNum(mn) && v < mn) { patch.min_area_pct = v; pushSlider('loc_min_area', v); }
      sendSettings({ locate: patch }, ['loc_min_area', 'loc_max_area']);
    },
  });
  function pushSlider(id, v) { // 直接改另一个滑块的显示,并保护它不被轮询覆盖
    const r = SL[id];
    r.el.value = r.toPos(v);
    r.out.textContent = r.fmt(v);
    touch(id);
  }

  // --- 板子设置 (board)
  function bindBoardSize(id, key) {
    $(id).addEventListener('change', () => {
      const raw = $(id).value.trim();
      let v = raw === '' ? null : Number(raw);
      if (v !== null && !(isFinite(v) && v > 0)) { toast('标称尺寸必须是大于 0 的数,或留空'); v = null; }
      touch(id);
      sendSettings({ board: { [key]: v } }, [id]);
      renderAll();
    });
  }
  bindBoardSize('board_width', 'width_mm');
  bindBoardSize('board_height', 'height_mm');
  bindSelect('board_origin', 'board', 'origin');
  const numOr0 = (id) => { const v = Number($(id).value); return $(id).value.trim() !== '' && isFinite(v) ? v : 0; };
  ['board_head_x', 'board_head_y'].forEach((id) => $(id).addEventListener('change', () => {
    touch('board_head_x'); touch('board_head_y');
    sendSettings({ board: { head_offset_mm: [numOr0('board_head_x'), numOr0('board_head_y')] } },
      ['board_head_x', 'board_head_y']);
    renderAll();
  }));

  // --- 叠加层 / 图传 (overlay / stream)
  ['grid', 'info'].forEach((k) =>
    bindCheck('ov_' + k, (v) => sendSettings({ overlay: { [k]: v } }, ['ov_' + k])));
  sectionSlider('ov_grid_step', 'overlay', 'grid_step', { min: 20, max: 400, step: 1, round: true });
  bindSelect('stream_max_fps', 'stream', 'max_fps', Number);
  sectionSlider('stream_quality', 'stream', 'quality', { min: 50, max: 95, step: 1, round: true });

  // --- 相机模式切换(可能耗时 1–4 s)
  $('modeSelect').addEventListener('change', async (e) => {
    const m = /^(\d+)x(\d+)@([\d.]+)$/.exec(e.target.value);
    if (!m) return;
    state.modeSwitching = true;
    renderCamera();
    try {
      const resp = await api('POST', API + '/camera/mode',
        { width: Number(m[1]), height: Number(m[2]), fps: Number(m[3]) }, 30000);
      state.modeSwitching = false;
      applyPost(resp);          // applyState 内 syncCanvas 会检测分辨率变化并处理标定点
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
    if (state.ctl && state.ctl.exposure) state.ctl.exposure.auto = !manual;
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
    if (state.ctl && state.ctl.focus) state.ctl.focus.auto = !manual;
    sendControls({ auto_focus: !manual }, ['ctl_focus_manual']);
  });

  /* ============================================================ 渲染 */
  function renderAll() {
    renderStatus();
    renderAction();
    renderLocate();
    renderResult();
    renderBoard();
    renderFidSync();
    renderFidUI();
    renderTargets();
    renderCalibration();
    updateCalUI();
    renderCamera();
    renderControls();
    renderBusy();
  }

  function applyState(s, since) {
    const prev = state.s && state.s.camera;
    state.s = s;
    renderSince = since || Date.now();
    const c = s.camera || {};
    syncCanvas(c);
    maybeLoadCalPoints(s);
    if (prev && !prev.running && c.running) reloadStream(); // 相机恢复后重连视频流
    renderAll();
  }

  function renderStatus() {
    const s = state.s, c = s && s.camera;
    $('st_res').textContent = c && c.width ? `${c.width}×${c.height}` + (c.fps_target ? ` @${c.fps_target}` : '') : '--';
    $('st_fpscam').textContent = c ? fmtNum(c.fps_cam, 1) : '--';
    $('st_fpsview').textContent = c ? fmtNum(c.fps_view, 1) : '--';
    const cam = $('st_cam');
    cam.textContent = c ? `${c.name || '未知相机'} · ${(c.kind || '?').toUpperCase()}` : '--';
    cam.title = c ? [c.device, c.backend].filter(Boolean).join(' / ') : '';

    const present = !s || s.present !== false;
    const b = $('st_conn');
    if (state.online === null) { b.textContent = '连接中…'; b.className = 'badge'; }
    else if (!state.online) { b.textContent = '连接中断'; b.className = 'badge bad'; }
    else if (!present) { b.textContent = '相机未连接'; b.className = 'badge bad'; }
    else if (c && !c.running) { b.textContent = '相机未运行'; b.className = 'badge warn'; }
    else { b.textContent = '已连接'; b.className = 'badge ok'; }

    const bar = $('errBar');
    if (s && !present) {
      bar.textContent = (c && c.error ? c.error : '未检测到全局相机') + '。请接好相机后在树莓派上执行 ./run.sh restart';
      bar.hidden = false;
    } else if (c && c.error) {
      bar.textContent = '相机错误:' + c.error;
      bar.hidden = false;
    } else bar.hidden = true;
  }

  /* 点击动作 */
  const ACT_HINT = {
    none: '点击画面不执行操作;可拖动已有标定点微调。',
    add: '点击画面追加标定点;可拖动已有点微调。',
    pick: '点击板子上的绿油墨区域吸取颜色,自动设置 HSV 范围。',
  };
  function renderAction() {
    document.querySelectorAll('#actionBar .radio').forEach((el) => {
      el.classList.toggle('on', el.dataset.act === state.act);
    });
    $('actHint').textContent = ACT_HINT[state.act] || '';
    const w = $('videoWrap');
    w.classList.toggle('act-add', state.act === 'add');
    w.classList.toggle('act-pick', state.act === 'pick');
  }
  [['act_none', 'none'], ['act_add', 'add'], ['act_pick', 'pick']].forEach(([id, act]) => {
    $(id).addEventListener('change', (e) => {
      if (!e.target.checked) return;
      state.act = act;
      renderAction();
    });
  });

  /* 定位参数 */
  function renderLocate() {
    const s = state.s;
    if (!s) return;
    const L = s.locate || {};
    setCheck('loc_live', L.live);
    setSelect('loc_mode', L.mode);
    setSelect('loc_long_axis', L.expect_long_axis);
    setCheck('loc_auto_threshold', L.auto_threshold);
    setCheck('loc_invert', L.invert);
    setCheck('loc_flip_180', L.flip_180);
    setSlider('loc_diff_threshold', L.diff_threshold);
    setSlider('loc_threshold', L.threshold);
    setSlider('loc_blur', L.blur);
    setSlider('loc_min_area', L.min_area_pct);
    setSlider('loc_max_area', L.max_area_pct);
    ['lo', 'hi'].forEach((which) => {
      const arr = L['hsv_' + which];
      if (Array.isArray(arr)) arr.forEach((v, i) => setSlider(`loc_hsv_${which}_${i}`, v));
    });

    // 按方法显示/隐藏控件
    const mode = L.mode || 'background';
    document.querySelectorAll('[data-method]').forEach((el) => { el.hidden = el.dataset.method !== mode; });
    // 自动阈值时禁用阈值滑块
    const autoT = !!L.auto_threshold;
    $('loc_threshold').disabled = autoT;
    $('loc_threshold').closest('.row').classList.toggle('off', autoT);
    // H 下限 > 上限:色相环绕
    const lo = L.hsv_lo, hi = L.hsv_hi;
    $('hsvWrap').hidden = !(Array.isArray(lo) && Array.isArray(hi) && lo[0] > hi[0]);

    // 背景状态
    const bg = s.background || {};
    const st = $('bgStatus');
    if (bg.has) {
      st.textContent = `已采集背景:${fmtRes(bg.resolution)},${bg.saved_at ? fmtTime(bg.saved_at) : '时间未知'}`;
      st.className = 'note ' + (bg.applies ? 'ok' : 'muted');
    } else {
      st.textContent = '尚未采集背景';
      st.className = 'note warn';
    }
    $('bgWarn').hidden = !(bg.has && !bg.applies);
  }

  /* 定位结果读数 */
  function renderResult() {
    const s = state.s;
    if (!s) return;
    const r = s.result || {}, cal = s.calibration || {};
    const st = $('res_status'), msg = $('res_msg');
    $('res_age').textContent = isNum(r.age_s) ? `${r.age_s.toFixed(1)} 秒前` : '';

    if (!r.found) {
      st.textContent = '未找到 PCB'; st.className = 'warnc';
      setMsg(msg, r.message || '', 'warn');
      $('res_box').hidden = true;
      return;
    }
    st.textContent = '已找到 PCB'; st.className = 'okc';
    setMsg(msg, r.message || '', 'warn');      // 找到时 message 也可能非空(如板子碰到图像边缘)
    $('res_box').hidden = false;

    $('res_center_px').textContent = fmtPx(r.center_px);
    $('res_size_px').textContent = isPair(r.size_px) ? `${fmtNum(r.size_px[0], 1)} × ${fmtNum(r.size_px[1], 1)}` : '--';
    $('res_angle_img').textContent = isNum(r.angle_img_deg) ? fmtNum(r.angle_img_deg, 2) + '°' : '--';
    $('res_area').textContent = isNum(r.area_pct) ? fmtNum(r.area_pct, 1) + ' %' : '--';
    const fillBad = isNum(r.fill_ratio) && r.fill_ratio < 0.75;
    $('res_fill').textContent = fmtNum(r.fill_ratio, 2);
    $('res_fill').classList.toggle('warnc', fillBad);
    $('res_fill_warn').hidden = !fillBad;
    $('res_ambig').hidden = r.angle_ambiguity !== 90;

    const mmOk = !!(cal.has && cal.applies && isPair(r.center_mm));
    $('res_cx_mm').textContent = mmOk ? fmtNum(r.center_mm[0], 2) : '--';
    $('res_cy_mm').textContent = mmOk ? fmtNum(r.center_mm[1], 2) : '--';
    $('res_size_mm').textContent = mmOk && isPair(r.size_mm)
      ? `${fmtNum(r.size_mm[0], 2)} × ${fmtNum(r.size_mm[1], 2)}` : '--';
    $('res_angle_mm').textContent = mmOk && isNum(r.angle_deg) ? fmtNum(r.angle_deg, 2) + '°' : '--';
    $('res_u_axis').textContent = mmOk && isNum(r.u_axis_deg) ? fmtNum(r.u_axis_deg, 2) + '°' : '--';
    const axis = s.locate && s.locate.expect_long_axis;
    $('res_axis_ref').textContent = axis === 'y' ? '(+Y)' : axis === 'x' ? '(+X)' : '';
    const nocal = $('res_nocal');
    nocal.hidden = mmOk;
    if (!mmOk) {
      nocal.textContent = cal.has && !cal.applies
        ? '标定分辨率与当前不同,无法换算 mm,请重新标定'
        : '尚未标定平台,无法换算 mm';
    }
  }

  /* 板子设置 */
  function renderBoard() {
    const s = state.s;
    if (!s || !s.board) return;
    const b = s.board;
    setInput('board_width', b.width_mm);
    setInput('board_height', b.height_mm);
    setSelect('board_origin', b.origin);
    const h = Array.isArray(b.head_offset_mm) ? b.head_offset_mm : [0, 0];
    setInput('board_head_x', h[0]);
    setInput('board_head_y', h[1]);
  }

  /* ------------------------------------------------------ 基准点表 */
  function fidRowsFromServer(s) {
    return (Array.isArray(s.fiducials) ? s.fiducials : []).map((f) => ({
      name: f && f.name != null ? String(f.name) : '',
      x: f && isNum(f.x) ? f.x : null,
      y: f && isNum(f.y) ? f.y : null,
    }));
  }
  // 没有未保存修改、且焦点不在表里时,用服务端数据刷新本地副本
  function renderFidSync() {
    const s = state.s, f = state.fid;
    if (!s || f.dirty || state.fidSaving) return;
    if ($('fidBody').contains(document.activeElement)) return;
    const rows = fidRowsFromServer(s);
    if (JSON.stringify(rows) !== JSON.stringify(f.rows)) {
      f.rows = rows;
      renderFidTable();
    }
  }
  function renderFidTable() {
    const body = $('fidBody');
    body.textContent = '';
    state.fid.rows.forEach((row, i) => {
      const tr = document.createElement('tr');
      tr.dataset.i = i;
      const cell = (el) => { const td = document.createElement('td'); td.appendChild(el); tr.appendChild(td); return td; };
      const inp = (type, field, val) => {
        const el = document.createElement('input');
        el.type = type; el.dataset.f = field;
        if (type === 'number') el.step = 'any';
        el.value = val === null || val === undefined ? '' : String(val);
        return el;
      };
      const name = inp('text', 'name', row.name);
      name.placeholder = 'F' + (i + 1);
      cell(name);
      cell(inp('number', 'x', row.x));
      cell(inp('number', 'y', row.y));
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'ghost del'; del.textContent = '×'; del.title = '删除此行';
      del.dataset.act = 'del';
      cell(del);
      body.appendChild(tr);
    });
    renderFidUI();
  }
  function renderFidUI() {
    const f = state.fid;
    $('fidEmpty').hidden = f.rows.length > 0;
    $('fidTable').hidden = f.rows.length === 0;
    $('fidDirty').hidden = !f.dirty;
  }
  function markFidDirty() { state.fid.dirty = true; state.fid.seq++; renderFidUI(); }

  $('fidBody').addEventListener('input', (e) => {
    const el = e.target, tr = el.closest('tr');
    if (!tr || !el.dataset.f) return;
    const row = state.fid.rows[Number(tr.dataset.i)];
    if (!row) return;
    if (el.dataset.f === 'name') row.name = el.value;
    else { const v = el.value.trim() === '' ? NaN : Number(el.value); row[el.dataset.f] = isFinite(v) ? v : null; }
    markFidDirty();
  });
  $('fidBody').addEventListener('click', (e) => {
    const b = e.target.closest('button[data-act="del"]');
    if (!b) return;
    state.fid.rows.splice(Number(b.closest('tr').dataset.i), 1);
    markFidDirty();
    renderFidTable();
  });
  $('btnFidAdd').addEventListener('click', () => {
    const rows = state.fid.rows;
    rows.push({ name: 'F' + (rows.length + 1), x: 0, y: 0 });
    markFidDirty();
    renderFidTable();
    const last = $('fidBody').lastElementChild;
    if (last) { const n = last.querySelector('input'); n.focus(); n.select(); }
  });
  $('btnFidSave').addEventListener('click', async () => {
    const f = state.fid, msg = $('fidMsg');
    if (state.fidSaving) return;
    const out = [];
    for (let i = 0; i < f.rows.length; i++) {
      const r = f.rows[i];
      if (!isNum(r.x) || !isNum(r.y)) {
        setMsg(msg, `第 ${i + 1} 行的 x / y 不是有效数字`, 'err');
        toast(`第 ${i + 1} 行基准点的 x / y 不是有效数字`);
        return;
      }
      out.push({ name: (r.name || '').trim() || 'F' + (i + 1), x: r.x, y: r.y });
    }
    const seq = f.seq;
    state.fidSaving = true; renderBusy();
    setMsg(msg, '保存中…', '');
    try {
      const resp = await api('POST', API + '/fiducials', { fiducials: out });
      if (f.seq === seq) f.dirty = false;       // 保存期间又改过则仍保持"未保存"
      state.fidSaving = false;
      applyPost(resp);
      if (!f.dirty) { f.rows = fidRowsFromServer(state.s); renderFidTable(); }
      setMsg(msg, '已保存', 'ok');
    } catch (err) {
      setMsg(msg, '保存失败:' + err.message, 'err');
      toast('保存基准点失败:' + err.message);
    } finally {
      state.fidSaving = false; renderBusy();
    }
  });

  /* ------------------------------------------------------ 目标列表 */
  function renderTargets() {
    const s = state.s;
    if (!s) return;
    const r = s.result || {};
    const list = r.found && Array.isArray(r.targets) ? r.targets : [];
    const empty = $('tgtEmpty');
    empty.hidden = list.length > 0;
    if (!list.length) {
      empty.textContent = !r.found
        ? '没有定位结果。'
        : '没有目标。添加并保存基准点后,再点一次「拍照并定位 PCB」。';
    }
    const sig = JSON.stringify(list);
    if (sig === state.tgtSig) return;           // 内容没变就不重建,避免闪烁/丢失选中
    state.tgtSig = sig;
    const box = $('tgtList');
    box.textContent = '';
    list.forEach((t) => {
      const el = document.createElement('div');
      el.className = 'tgt';
      const line = (k, v) => {
        const d = document.createElement('div'); d.className = 'tl';
        const a = document.createElement('span'); a.className = 'k'; a.textContent = k;
        const b = document.createElement('span'); b.textContent = v;
        d.appendChild(a); d.appendChild(b);
        return d;
      };
      const head = document.createElement('div'); head.className = 'thead';
      const n = document.createElement('b'); n.className = 'tn'; n.textContent = t.name != null ? String(t.name) : '--';
      const px = document.createElement('span'); px.className = 'tpx muted'; px.textContent = '图像 ' + fmtPx(t.px);
      head.appendChild(n); head.appendChild(px);
      el.appendChild(head);
      el.appendChild(line('机床坐标 mm', fmtMmPair(t.mm)));
      el.appendChild(line('打印头目标', fmtMmPair(t.head_mm)));
      const g = document.createElement('div'); g.className = 'tg';
      const code = document.createElement('code');
      const gcode = typeof t.gcode === 'string' && t.gcode ? t.gcode : '';
      code.textContent = gcode || '--';
      if (!gcode) code.className = 'none';
      g.appendChild(code);
      const cp = document.createElement('button');
      cp.type = 'button'; cp.className = 'ghost sm'; cp.textContent = '复制'; cp.disabled = !gcode;
      cp.addEventListener('click', async () => {
        const ok = await copyText(gcode);
        cp.textContent = ok ? '已复制' : '复制失败';
        setTimeout(() => { cp.textContent = '复制'; }, 1200);
        if (!ok) toast('复制失败,请手动选中 G-code 复制');
      });
      g.appendChild(cp);
      el.appendChild(g);
      box.appendChild(el);
    });
  }
  async function copyText(text) {
    try {
      if (navigator.clipboard && window.isSecureContext) { await navigator.clipboard.writeText(text); return true; }
    } catch (e) { /* 回退到 execCommand */ }
    const ta = document.createElement('textarea');
    ta.value = text; ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;left:-9999px;top:0;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (e) { ok = false; }
    ta.remove();
    return ok;
  }

  /* ------------------------------------------------------ 标定(结果展示) */
  function renderCalibration() {
    const s = state.s;
    if (!s) return;
    const cal = s.calibration || {};
    const has = !!cal.has;
    $('cal_none').hidden = has;
    $('cal_info').hidden = !has;
    const n = isNum(cal.n_points) ? cal.n_points : (Array.isArray(cal.points) ? cal.points.length : null);
    if (has) {
      $('cal_rms').textContent = isNum(cal.rms_mm) ? fmtNum(cal.rms_mm, 3) + ' mm' : '--';
      $('cal_max').textContent = isNum(cal.max_err_mm) ? fmtNum(cal.max_err_mm, 3) + ' mm' : '--';
      $('cal_n').textContent = n != null ? String(n) : '--';
      $('cal_k1').textContent = isNum(cal.k1) ? fmtNum(cal.k1, 5) : '--';
      $('cal_mmpp').textContent = isNum(cal.mm_per_pixel) ? '≈ ' + cal.mm_per_pixel.toPrecision(4) : '--';
      $('cal_res').textContent = fmtRes(cal.resolution);
      $('cal_time').textContent = cal.saved_at ? fmtTime(cal.saved_at) : '--';
    }
    $('cal_few').hidden = !(has && n === 4);
    $('cal_errwarn').hidden = !(has && isNum(cal.max_err_mm) && cal.max_err_mm > 1.0);
    $('cal_warn').hidden = !(has && !cal.applies);
  }

  /* 按钮的"进行中"状态 */
  function renderBusy() {
    const loc = $('btnLocate');
    loc.disabled = state.locating;
    loc.textContent = state.locating ? '定位中…' : '拍照并定位 PCB';
    const bg = $('btnBackground');
    bg.disabled = state.bgBusy;
    bg.textContent = state.bgBusy ? '处理中…' : '采集空平台背景';
    $('btnBgClear').disabled = state.bgBusy;
    $('btnFidSave').disabled = state.fidSaving;
    $('btnCalClear').disabled = state.calBusy;
  }

  /* ------------------------------------------------------ 相机 / 图传 */
  function renderCamera() {
    const s = state.s, sel = $('modeSelect');
    if (!s) return;
    const c = s.camera || {};
    // 模式列表:每个 mode 的每个 fps 一项
    const items = [];
    (c.modes || []).forEach((m) => (m.fps || []).forEach((f) => items.push({ w: m.width, h: m.height, f })));
    const key = (i) => `${i.w}x${i.h}@${i.f}`;
    const cur = { w: c.width, h: c.height, f: c.fps_target };
    if (cur.w && cur.f && !items.some((i) => key(i) === key(cur))) items.unshift(cur); // 当前模式不在列表时补一项
    const sig = items.map(key).join(',');
    if (sig !== state.modeSig) {
      state.modeSig = sig;
      sel.textContent = '';
      if (!items.length) {
        const o = document.createElement('option');
        o.textContent = '--';
        sel.appendChild(o);
      }
      items.forEach((i) => {
        const o = document.createElement('option');
        o.value = key(i);
        o.textContent = `${i.w}x${i.h} @${i.f}fps`;
        sel.appendChild(o);
      });
    }
    if (!state.modeSwitching && cur.w && cur.f) sel.value = key(cur);
    sel.disabled = state.modeSwitching || items.length === 0;
    $('modeBusy').hidden = !state.modeSwitching;

    const st = s.stream || {}, ov = s.overlay || {};
    setSelect('stream_max_fps', st.max_fps);
    setSlider('stream_quality', st.quality);
    setCheck('ov_grid', ov.grid);
    setCheck('ov_info', ov.info);
    setSlider('ov_grid_step', ov.grid_step);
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

  /* ============================================================ 视频与画布 */
  const video = $('video');
  const cv = $('overlay');
  const ctx = cv.getContext('2d');

  // 图传断开时 1 秒后加时间戳自动重连
  let reconnectTimer = 0;
  video.addEventListener('error', () => {
    if (reconnectTimer) return;
    reconnectTimer = setTimeout(() => { reconnectTimer = 0; reloadStream(); }, 1000);
  });
  function reloadStream() { video.src = '/stream_global.mjpg?t=' + Date.now(); }

  // 标定点是否属于别的分辨率(此时不画、不允许提交)
  function calStale() {
    const c = state.cal;
    return c.pts.length > 0 && !!c.res && (c.res[0] !== cv.width || c.res[1] !== cv.height);
  }

  // canvas 内部分辨率 = 相机帧像素尺寸;分辨率变化时同步
  function syncCanvas(c) {
    if (!c || !c.width || !c.height) return;
    $('videoWrap').style.setProperty('--ar', c.width / c.height);
    if (cv.width !== c.width || cv.height !== c.height) {
      cv.width = c.width;   // 设置 width/height 会同时清空画布
      cv.height = c.height;
      if (calStale()) {
        state.cal.drag = -1;
        toast('分辨率变了,标定需要重新做:旧标定点已停用,可清空后重新添加', 'info');
      }
      renderCalTable();
      updateCalUI();
    }
  }

  /* ------------------------------------------------------ 标定点表 */
  const HIT_PX = 10; // 命中半径(屏幕像素)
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
    state.cal.pts.forEach((q, i) => {
      const d = Math.hypot(q.px[0] - p[0], q.px[1] - p[1]) / k;
      if (d <= bd) { bd = d; best = i; }
    });
    return best;
  }

  function renderCalTable() {
    const body = $('calBody'), c = state.cal, stale = calStale();
    body.textContent = '';
    c.pts.forEach((p, i) => {
      const tr = document.createElement('tr');
      tr.dataset.i = i;
      if (i === c.sel) tr.className = 'sel';
      const td = (cls) => { const d = document.createElement('td'); if (cls) d.className = cls; tr.appendChild(d); return d; };
      td('idx').textContent = String(i + 1);
      const px = td('px' + (stale ? ' stale' : ''));
      px.textContent = fmtPx(p.px);
      [0, 1].forEach((k) => {
        const el = document.createElement('input');
        el.type = 'number'; el.step = 'any'; el.dataset.k = k;
        el.placeholder = k === 0 ? 'X' : 'Y';
        el.value = isNum(p.mm[k]) ? String(p.mm[k]) : '';
        td().appendChild(el);
      });
      const del = document.createElement('button');
      del.type = 'button'; del.className = 'ghost del'; del.textContent = '×'; del.title = '删除此点';
      del.dataset.act = 'del';
      td().appendChild(del);
      body.appendChild(tr);
    });
  }
  function selectCal(i) {
    state.cal.sel = i;
    [...$('calBody').children].forEach((tr) => tr.classList.toggle('sel', Number(tr.dataset.i) === i));
    drawOverlay();
  }
  function updateCalPxCell(i) {
    const tr = $('calBody').children[i];
    if (tr) tr.querySelector('td.px').textContent = fmtPx(state.cal.pts[i].px);
  }

  $('calBody').addEventListener('input', (e) => {
    const el = e.target, tr = el.closest('tr');
    if (!tr || el.dataset.k === undefined) return;
    const p = state.cal.pts[Number(tr.dataset.i)];
    if (!p) return;
    const v = el.value.trim() === '' ? NaN : Number(el.value);
    p.mm[Number(el.dataset.k)] = isFinite(v) ? v : null;
    state.cal.edited = true;
    updateCalUI();
  });
  $('calBody').addEventListener('focusin', (e) => {
    const tr = e.target.closest('tr');
    if (tr) selectCal(Number(tr.dataset.i));
  });
  $('calBody').addEventListener('click', (e) => {
    const tr = e.target.closest('tr');
    if (!tr) return;
    const i = Number(tr.dataset.i);
    const b = e.target.closest('button[data-act="del"]');
    if (b) {
      const c = state.cal;
      c.pts.splice(i, 1);
      c.sel = -1; c.drag = -1; c.edited = true;
      if (!c.pts.length) c.res = null;
      renderCalTable();
      updateCalUI();
    } else selectCal(i);
  });
  $('cal_fit').addEventListener('change', updateCalUI);

  $('btnCalPtsClear').addEventListener('click', () => {
    const c = state.cal;
    if (c.pts.length && !confirm('清空表格里所有标定点?(不影响已保存的标定)')) return;
    c.pts = []; c.res = null; c.sel = -1; c.drag = -1; c.edited = true;
    setMsg($('calMsg'), '');
    renderCalTable();
    updateCalUI();
  });

  // 页面加载时,若后端已有标定点且用户还没编辑表格,载入一次
  function maybeLoadCalPoints(s) {
    const c = state.cal, cal = s.calibration || {};
    if (c.loaded || c.edited || c.pts.length) return;
    if (!s.camera || !s.camera.width) return;
    const pts = Array.isArray(cal.points) ? cal.points : [];
    if (!pts.length || !cal.applies) return;      // 分辨率不同的旧点没有意义,不载入
    const out = [];
    pts.forEach((p) => {
      if (p && isPair(p.px) && isPair(p.mm)) out.push({ px: [p.px[0], p.px[1]], mm: [p.mm[0], p.mm[1]] });
    });
    if (!out.length) return;
    c.pts = out; c.res = [cv.width, cv.height]; c.loaded = true; c.sel = -1;
    if (isNum(cal.k1) && cal.k1 !== 0) $('cal_fit').checked = true;
    renderCalTable();
  }

  // 提交按钮可用性 + 提示 + 画布
  function updateCalUI() {
    const c = state.cal, n = c.pts.length, stale = calStale();
    $('calEmpty').hidden = n > 0;
    $('calTable').hidden = n === 0;
    $('cal_stale').hidden = !stale;
    const missing = c.pts.findIndex((p) => !isNum(p.mm[0]) || !isNum(p.mm[1]));
    const fit = $('cal_fit').checked;
    let hint = '', kind = '';
    if (n > 0 && n < 4) { hint = `至少需要 4 个点,还差 ${4 - n} 个`; }
    else if (missing >= 0) { hint = `第 ${missing + 1} 个点还没填完机床坐标 X、Y`; }
    else if (fit && n >= 4 && n < 6) { hint = `畸变拟合需要 ≥6 个点,当前 ${n} 个`; kind = 'warn'; }
    setMsg($('calHint'), hint, kind);
    $('btnCalibrate').disabled = !(n >= 4 && missing < 0 && !stale && !state.calBusy);
    $('btnCalibrate').textContent = state.calBusy ? '计算中…' : '计算并保存标定';
    drawOverlay();
  }

  /* ------------------------------------------------------ 画布交互 */
  cv.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    const c = state.cal, p = toImg(e);
    if (state.act === 'pick') { e.preventDefault(); pickColor(p); return; }
    const hit = calStale() ? -1 : hitTest(p);
    if (hit >= 0) {                              // 抓住已有点微调(任何动作下都可以)
      e.preventDefault();
      c.drag = hit;
      selectCal(hit);
      cv.setPointerCapture(e.pointerId);
      cv.style.cursor = 'grabbing';
      return;
    }
    if (state.act === 'add') {
      e.preventDefault();
      const cam = state.s && state.s.camera;
      if (!cam || !cam.width) { toast('相机未连接,无法添加标定点'); return; }
      if (calStale()) {                          // 旧分辨率的点:重新开始
        c.pts = [];
        toast('已清除旧分辨率下的标定点', 'info');
      }
      c.pts.push({ px: p, mm: [null, null] });
      c.res = [cv.width, cv.height];
      c.edited = true;
      c.sel = c.drag = c.pts.length - 1;         // 按住可继续微调刚放下的点
      cv.setPointerCapture(e.pointerId);
      renderCalTable();
      updateCalUI();
    } else if (c.sel >= 0) {
      selectCal(-1);                             // 点空白处取消高亮
    }
  });
  cv.addEventListener('pointermove', (e) => {
    const c = state.cal;
    if (c.drag >= 0) {
      const p = c.pts[c.drag];
      if (p) { p.px = toImg(e); c.edited = true; updateCalPxCell(c.drag); drawOverlay(); }
    } else {
      cv.style.cursor = state.act !== 'pick' && !calStale() && hitTest(toImg(e)) >= 0 ? 'grab' : '';
    }
  });
  const endDrag = () => { state.cal.drag = -1; cv.style.cursor = ''; };
  cv.addEventListener('pointerup', endDrag);
  cv.addEventListener('pointercancel', endDrag);

  // canvas 只画标定点;线宽/字号按 (canvas 像素 / 屏幕像素) 换算,保证屏幕上大小恒定
  function drawOverlay() {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const pts = state.cal.pts;
    if (!pts.length || calStale()) return;
    const k = scale();
    const YEL = '#ffe600', CYAN = '#00e5ff', BLK = 'rgba(0,0,0,0.9)';
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    pts.forEach((pt, i) => {
      const p = pt.px, sel = i === state.cal.sel;
      const arm = (sel ? 13 : 9) * k, r = (sel ? 5.5 : 4) * k, col = sel ? CYAN : YEL;
      const path = () => {
        ctx.beginPath();
        ctx.moveTo(p[0] - arm, p[1]); ctx.lineTo(p[0] + arm, p[1]);
        ctx.moveTo(p[0], p[1] - arm); ctx.lineTo(p[0], p[1] + arm);
        ctx.moveTo(p[0] + r, p[1]); ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
        if (sel) { ctx.moveTo(p[0] + 11 * k, p[1]); ctx.arc(p[0], p[1], 11 * k, 0, Math.PI * 2); }
      };
      path(); ctx.strokeStyle = BLK; ctx.lineWidth = (sel ? 5 : 4) * k; ctx.stroke();
      path(); ctx.strokeStyle = col; ctx.lineWidth = (sel ? 2.2 : 1.6) * k; ctx.stroke();
    });

    // 编号标签(黄字黑描边;选中为青色)
    ctx.font = `bold ${14 * k}px sans-serif`;
    ctx.textBaseline = 'alphabetic';
    pts.forEach((pt, i) => {
      const p = pt.px, text = String(i + 1), w = ctx.measureText(text).width;
      // 靠近边缘时翻转到另一侧,避免被裁掉
      let tx = p[0] + 10 * k, ty = p[1] - 10 * k;
      if (tx + w > cv.width - 2 * k) tx = p[0] - 10 * k - w;
      if (ty < 14 * k) ty = p[1] + 20 * k;
      ctx.lineWidth = 3.5 * k; ctx.strokeStyle = BLK; ctx.strokeText(text, tx, ty);
      ctx.fillStyle = i === state.cal.sel ? CYAN : YEL; ctx.fillText(text, tx, ty);
    });
  }
  // 画布显示尺寸变化(窗口缩放/布局变化)时重画,以保持线宽恒定
  if (window.ResizeObserver) new ResizeObserver(drawOverlay).observe(cv);
  window.addEventListener('resize', drawOverlay);

  /* ------------------------------------------------------ 吸取颜色 */
  async function pickColor(p) {
    if (state.picking) return;
    const cam = state.s && state.s.camera;
    if (!cam || !cam.width) { toast('相机未连接,无法吸取颜色'); return; }
    state.picking = true;
    try {
      const resp = await api('POST', API + '/pick_color', { x: p[0], y: p[1] }, 10000);
      applyPost(resp);
      const L = resp.locate || {};
      const f = (a) => Array.isArray(a) ? a.join(',') : '--';
      let t = `已设置 HSV 范围:下限 ${f(L.hsv_lo)},上限 ${f(L.hsv_hi)}`;
      if (L.mode !== 'color') t += '。当前分割方法不是「颜色分割」,切换后才会使用';
      toast(t, 'info');
    } catch (err) {
      toast('吸取颜色失败:' + err.message);
    } finally {
      state.picking = false;
    }
  }

  /* ------------------------------------------------------ 定位 / 背景 */
  $('btnLocate').addEventListener('click', async () => {
    if (state.locating) return;
    state.locating = true; renderBusy();
    try {
      applyPost(await api('POST', API + '/locate', {}, 20000));
    } catch (err) {
      toast('定位失败:' + err.message);
    } finally {
      state.locating = false; renderBusy();
    }
  });
  $('btnBackground').addEventListener('click', async () => {
    if (state.bgBusy) return;
    state.bgBusy = true; renderBusy();
    try {
      applyPost(await api('POST', API + '/background', {}, 20000));
      toast('背景已采集', 'info');
    } catch (err) {
      toast('采集背景失败:' + err.message);
    } finally {
      state.bgBusy = false; renderBusy();
    }
  });
  $('btnBgClear').addEventListener('click', async () => {
    if (state.bgBusy) return;
    if (!confirm('清除已采集的背景?')) return;
    state.bgBusy = true; renderBusy();
    try {
      applyPost(await api('POST', API + '/background/clear', {}));
    } catch (err) {
      toast('清除背景失败:' + err.message);
    } finally {
      state.bgBusy = false; renderBusy();
    }
  });

  /* ------------------------------------------------------ 标定提交 / 清除 */
  $('btnCalibrate').addEventListener('click', async () => {
    const c = state.cal, msg = $('calMsg');
    if (state.calBusy || $('btnCalibrate').disabled) return;
    const points = c.pts.map((p) => ({ px: p.px.slice(), mm: p.mm.slice() }));
    state.calBusy = true; updateCalUI(); renderBusy();
    setMsg(msg, '计算中…', '');
    try {
      const resp = await api('POST', API + '/calibration',
        { points, fit_distortion: $('cal_fit').checked }, 20000);
      applyPost(resp);
      const cal = resp.calibration || {};
      setMsg(msg, '标定已保存' + (isNum(cal.rms_mm) ? `:RMS ${fmtNum(cal.rms_mm, 3)} mm,最大 ${fmtNum(cal.max_err_mm, 3)} mm` : ''), 'ok');
    } catch (err) {
      setMsg(msg, '标定失败:' + err.message, 'err');
      toast('标定失败:' + err.message);
    } finally {
      state.calBusy = false; updateCalUI(); renderBusy();
    }
  });
  $('btnCalClear').addEventListener('click', async () => {
    if (state.calBusy) return;
    if (!confirm('清除已保存的平台标定?清除后无法换算 mm。')) return;
    state.calBusy = true; renderBusy();
    try {
      applyPost(await api('POST', API + '/calibration/clear', {}));
      setMsg($('calMsg'), '标定已清除(表格里的点仍保留)', '');
    } catch (err) {
      toast('清除标定失败:' + err.message);
    } finally {
      state.calBusy = false; renderBusy(); updateCalUI();
    }
  });

  /* ------------------------------------------------------ 快照 */
  $('btnSnap').addEventListener('click', async () => {
    const msg = $('snapMsg'), btn = $('btnSnap');
    btn.disabled = true;
    setMsg(msg, '保存中…', '');
    try {
      const r = await api('POST', API + '/snapshot', {}, 15000);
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
      const s = await api('GET', API + '/state', undefined, 2500);
      if (state.online === false) reloadStream(); // 后端恢复后重连视频流
      state.online = true;
      if (e0 === epoch) applyState(s, t0); // POST 在期间返回过则丢弃这份旧数据
      else renderStatus();
    } catch (err) {
      // 切换分辨率期间后端重启采集,轮询短暂失败属正常,不报"连接中断"
      if (!state.modeSwitching) state.online = false;
      renderStatus();
    }
    setTimeout(pollState, state.online ? 330 : 1000);
  }

  async function refreshControls() {
    if (chCtl.busy || chCtl.patch) return;
    const e0 = ctlEpoch, t0 = Date.now();
    try {
      const c = await api('GET', API + '/controls', undefined, 3000);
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
    setTimeout(pollControls, 1000);
  }

  /* ------------------------------------------------------ 启动 */
  renderAll();
  pollState();
  pollControls();
})();
