/* Offline UI state/gesture regression checks. No browser, camera, or motion calls. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '..');
const source = fs.readFileSync(path.join(root, 'flying_probe_vision/static/app.js'), 'utf8');
const html = fs.readFileSync(path.join(root, 'flying_probe_vision/static/index.html'), 'utf8');
const ids = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
const elements = new Map();
function element(id) {
  assert(ids.has(id), 'UI element must exist in actual HTML: ' + id);
  if (!elements.has(id)) elements.set(id, {
    hidden:false, disabled:false, checked:false, value:id === 'centerRadius' ? '32' : '',
    style:{}, classList:{toggle(){}}, textContent:'', listeners:{},
    complete:false, naturalWidth:0, naturalHeight:0, width:1280, height:720,
    setAttribute(name,value) { this[name] = value; }, removeAttribute(name) { delete this[name]; },
    addEventListener(type,fn) { this.listeners[type] = fn; }, setPointerCapture(){},
    getBoundingClientRect() { return {left:10,top:20,right:650,bottom:380,width:640,height:360}; },
  });
  return elements.get(id);
}
const state = {s:{camera:{running:true,width:1280,height:720}},modeSwitching:false,
  measure:{pts:[],drag:-1}, center:{}};
const calls = [];
const context = {state, calls, $:element, video:element('video'), cv:element('overlay'),
  drawOverlay(){}, renderMeasure(){}, fmtNum:(v,n)=>typeof v==='number'?v.toFixed(n):'--',
  chCtl:{busy:false,patch:null}, toast(){}, Date, URL,
  window:{location:{href:'http://camera/',origin:'http://camera'}}, Image:function(){},
};
vm.createContext(context);
const logic = source.slice(source.indexOf("  const centerImage = $('centerReference');"), source.indexOf('  // 图传断开时'));
const gestures = source.slice(source.indexOf('  const HIT_PX ='), source.indexOf('  function clearMeasure()'));
vm.runInContext(logic + '\n' + gestures + `
this.ui = {render:renderCenter, canSelect:centerCanSelect, canClick:centerCanClick,
  canPrepare:centerCanPrepare, apply:applyCenter, mode:selectCenterMode};
centerAction = (action,body) => calls.push({action,body});
`, context);
const ui = context.ui;
function setup(purpose='calibration') {
  calls.length = 0;
  Object.assign(state.center,{mode:purpose==='calibration'?'calibrate':'center',
    data:{token:'test-token',revision:1,phase:purpose==='calibration'?'selecting':'ready',
      prepared:purpose==='centering',reference_id:'ref-a',reference_url:'/api/head/center/reference.png?reference_id=ref-a',
      reference_purpose:purpose,reference_expires_at:Date.now()/1000+120,width:1280,height:720,
      calibration_target:null,busy:false},
    checkedAt:Date.now(),error:'',pending:'',stopping:false,uncertain:false,
    loadedId:'ref-a',loadingKey:'',generation:0,gesture:null,actionMessage:''});
  Object.assign(element('centerReference'),{complete:true,naturalWidth:1280,naturalHeight:720});
  element('centerClearance').checked = false;
  element('centerRadius').value = '32';
  state.measure = {pts:[],drag:-1}; state.modeSwitching=false;
}
function event(type, x=260, y=170, extra={}) {
  element('overlay').listeners[type]({type,pointerId:1,pointerType:'mouse',button:0,
    clientX:x,clientY:y,preventDefault(){},...extra});
}
function click() { event('pointerdown'); event('pointerup'); }
const tests = [];
function test(name, fn) { tests.push([name,fn]); }
test('null reference falls back to live stream', () => {
  setup(); Object.assign(state.center.data,{reference_id:null,reference_url:null,phase:'idle'});
  state.center.loadedId=null; ui.render();
  assert.equal(element('video').hidden,false); assert.equal(element('centerReference').hidden,true);
  assert.equal(ui.canSelect(),false); click(); assert.equal(calls.length,0);
});
test('unprepared calibration reference is selectable but never movable', () => {
  setup(); ui.render(); assert.equal(element('video').hidden,true);
  assert.equal(ui.canSelect(),true); assert.equal(ui.canClick(),false);
  click(); assert.equal(calls.length,1); assert.equal(calls[0].action,'target');
  assert.deepEqual(JSON.parse(JSON.stringify(calls[0].body)),{reference_id:'ref-a',point:[500,300],radius_px:32});
});
test('calibration reference cannot authorize centering', () => {
  setup(); state.center.mode='center'; state.center.data.prepared=true; ui.render(); click();
  assert.equal(ui.canClick(),false); assert.equal(element('video').hidden,false); assert.equal(calls.length,0);
});
test('decoded centering reference authorizes one start', () => {
  setup('centering'); ui.render(); click(); assert.equal(ui.canClick(),true);
  assert.equal(calls.length,1); assert.equal(calls[0].action,'start');
});
test('centering reference cannot be reused for target selection', () => {
  setup('centering'); state.center.mode='calibrate'; ui.render(); click();
  assert.equal(ui.canSelect(),false); assert.equal(calls.length,0);
});
test('expired reference blocks clicks and leaves live image', () => {
  setup(); state.center.data.reference_expires_at=Date.now()/1000-1; ui.render(); click();
  assert.equal(element('video').hidden,false); assert.equal(calls.length,0);
});
test('stale API state blocks clicks', () => {
  setup('centering'); state.center.checkedAt-=5000; ui.render(); click();
  assert.equal(element('video').hidden,false); assert.equal(calls.length,0);
});
test('busy state blocks all input and uses live preview', () => {
  setup(); state.center.data.busy=true; ui.render(); click();
  assert.equal(element('video').hidden,false); assert.equal(element('centerSelection').disabled,true);
  assert.equal(calls.length,0);
});
test('wrong decoded dimensions are not displayed or clicked', () => {
  setup(); element('centerReference').naturalWidth=640; ui.render(); click();
  assert.equal(element('video').hidden,false); assert.equal(calls.length,0);
});
test('prepare requires both a selected target and explicit clearance', () => {
  setup(); element('centerClearance').checked=true; ui.render();
  element('centerPrepare').listeners.click(); assert.equal(calls.length,0);
  Object.assign(state.center.data,{phase:'target_ready',calibration_target:{point_px:[500,300],radius_px:32}});
  element('centerClearance').checked=false; ui.render();
  element('centerPrepare').listeners.click(); assert.equal(calls.length,0);
  element('centerClearance').checked=true; ui.render(); assert.equal(element('centerPrepare').disabled,false);
  element('centerPrepare').listeners.click(); assert.equal(calls.length,1); assert.equal(calls[0].action,'prepare');
  assert.equal(calls[0].body.reference_id,'ref-a'); assert.equal(calls[0].body.clearance_confirmed,true);
  assert.equal(element('centerClearance').checked,false);
});
test('photo selection dispatches no motion action', () => {
  setup('centering'); element('centerSelection').listeners.click();
  assert.equal(state.center.mode,'calibrate'); assert.equal(calls.length,1); assert.equal(calls[0].action,'selection');
});
test('drag and pointer cancellation do not click', () => {
  setup('centering'); event('pointerdown'); event('pointermove',280,170); event('pointerup',280,170);
  event('pointerdown'); event('pointercancel'); assert.equal(calls.length,0);
});
test('mode or reference changes invalidate pointer gesture', () => {
  setup(); event('pointerdown'); state.center.mode='center'; event('pointerup'); assert.equal(calls.length,0);
  setup('centering'); event('pointerdown'); state.center.data.reference_id='ref-b'; event('pointerup'); assert.equal(calls.length,0);
});
test('new server session invalidates decoded reference', () => {
  setup(); ui.apply({...state.center.data,token:'different-token',revision:0});
  assert.equal(state.center.loadedId,null); assert.equal(ui.canSelect(),false);
});
test('old response cannot overwrite a newer state', () => {
  setup(); state.center.data.revision=10; ui.apply({...state.center.data,revision:9,phase:'ready'});
  assert.equal(state.center.data.phase,'selecting');
});
test('ready calibration switches view without movement', () => {
  setup(); state.center.data.busy=true;
  ui.apply({...state.center.data,revision:2,busy:false,prepared:true,phase:'ready',reference_purpose:'centering',reference_id:'ref-b'});
  assert.equal(state.center.mode,'center'); assert.equal(calls.length,0); assert.equal(ui.canClick(),false);
});
test('measurement mode creates measurements and never sends motion', () => {
  setup(); state.center.mode='measure'; click(); assert.equal(state.measure.pts.length,1); assert.equal(calls.length,0);
});
test('report links are constrained to local centering API', () => {
  setup(); state.center.data.report_url='https://outside.example/report'; ui.render(); assert.equal(element('centerReport').hidden,true);
  state.center.data.report_url='/api/head/center/report'; ui.render(); assert.equal(element('centerReport').hidden,false);
});
for (const [name,fn] of tests) { fn(); console.log('PASS '+name); }
console.log(`${tests.length} UI regression checks passed; no hardware accessed.`);
