import { uiCopy } from "./copy.js";
import { uiState } from "./state.js";

// Every interface text goes through ui(). A "context|Text" key shows Text in English; {name} placeholders take values.
function ui(key, values) {
  if (typeof key !== "string") return key; // a value missing from a label table shows as it is
  const shown = uiState.uiLanguage === "zh" && uiCopy[key] || key.replace(/^[a-z]+\|/, "");
  return values ? shown.replace(/\{(\w+)\}/g, (match, name) => name in values ? values[name] : match) : shown;
}

function docsPath(page) { return (uiState.uiLanguage === "zh" ? "/docs/zh/" : "/docs/") + page; }

function locale() { return uiState.uiLanguage === "zh" ? "zh-CN" : "en"; }

// A number in the interface language with at most two decimals; — for a missing value.
function formatNumber(value) {
  return value == null ? "—" : new Intl.NumberFormat(locale(), {maximumFractionDigits: 2}).format(value);
}

function registerStaticUI() {
  const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
  while(walker.nextNode()) {
    const n=walker.currentNode, key=n.textContent.trim();
    if(uiCopy[key])uiState.staticText.push([n,key,n.textContent.match(/^\s*/)[0],n.textContent.match(/\s*$/)[0]]);
  }
  document.querySelectorAll('[placeholder],[aria-label]').forEach(n=>{
    for(const name of ['placeholder','aria-label']) { const key=n.getAttribute(name); if(uiCopy[key])uiState.staticAttributes.push([n,name,key]); }
  });
}

function translateStaticUI() {
  document.documentElement.lang=uiState.uiLanguage;
  document.title=ui('Studio — Embodied Studio');
  for(const [n,key,before,after] of uiState.staticText)if(n.isConnected)n.textContent=before+ui(key)+after;
  for(const [n,name,key] of uiState.staticAttributes)if(n.isConnected)n.setAttribute(name,ui(key));
  document.querySelectorAll('[data-language]').forEach(n=>n.setAttribute('aria-pressed',String(n.dataset.language===uiState.uiLanguage)));
  document.querySelectorAll('.camera-view').forEach(frame=>{
    const id=frame.dataset.camera || Object.keys(cameraSlots).find(slot=>frame.classList.contains(slot));
    if(!id)return;
    frame.querySelector('figcaption').textContent=cameraTitle(id);
    frame.querySelector('video')?.setAttribute('aria-label',cameraTitle(id));
    frame.querySelector('img')?.setAttribute('alt',cameraTitle(id));
  });
  document.querySelectorAll('[data-recording-camera]').forEach(link=>link.textContent=cameraTitle(link.dataset.recordingCamera)+' ↓');
}

// Robot camera slots in display order, with their titles.
const cameraSlots = {left_wrist: 'Left wrist', head: 'Head', right_wrist: 'Right wrist'};

// A camera key is "<slot>", "cam_<slot>" or "<robot id>_cam_<slot>".
function cameraKey(key) {
  const match=key?.match(/^(?:(?:([A-Za-z][A-Za-z0-9_]*)_)?cam_)?([a-z_]+)$/);
  return match && Object.hasOwn(cameraSlots,match[2]) ? {robot:match[1]||'',slot:match[2]} : null;
}

function cameraTitle(key) {
  const camera=cameraKey(key);
  return camera ? (camera.robot?camera.robot+' · ':'')+ui(cameraSlots[camera.slot]) : key;
}

export { cameraKey, cameraSlots, cameraTitle, docsPath, formatNumber, locale, registerStaticUI, translateStaticUI, ui };
