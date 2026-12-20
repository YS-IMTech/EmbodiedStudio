import { $, node, notice, uiNode } from "../../core/dom.js";
import { cameraTitle, ui } from "../../core/i18n.js";
import { playbackState, workspaceState } from "../../core/state.js";
import { renderCameraGroups } from "../scene/cameras.js";

function syncRecordingSelection() {
  // A newly selected run must not inherit another episode's videos or links.
  if(playbackState.recordingJob!==workspaceState.selected)showRecordings([]);
}

function showRecordings(items) {
  const key=workspaceState.selected+JSON.stringify(items);
  if(key===playbackState.recordingKey)return;
  playbackState.recordingJob=workspaceState.selected;
  playbackState.recordingKey=key;
  const grid=$('record-grid');grid.querySelectorAll('video').forEach(v=>v.pause());grid.replaceChildren();$('record-downloads').replaceChildren();
  let videos=[];
  const firstEpisode=items.find(x=>x.episode!==undefined)?.episode;
  const episodeItems=firstEpisode===undefined?items:items.filter(x=>x.episode===firstEpisode);
  renderCameraGroups(grid,episodeItems,(f,item,id)=>{
    if(item) {
      const v=document.createElement('video');v.src=item.url;v.muted=true;v.playsInline=true;v.preload='metadata';v.setAttribute('aria-label',cameraTitle(id));f.append(v);videos.push(v);
      const link=node('a',cameraTitle(id)+' ↓');link.href=item.url;link.download=item.name;link.dataset.recordingCamera=id;$('record-downloads').append(link);
    } else f.append(uiNode('div','No recording yet','camera-placeholder'));
  }, workspaceState.jobs.find(job => job.id === workspaceState.selected)?.request?.robots || []);
  const speed = $('record-speed');
  speed.disabled = videos.length === 0;
  for (const video of videos) video.playbackRate = Number(speed.value) || 1;
  const head=videos[0];$('record-play').disabled=!head;$('record-seek').disabled=!head;$('record-seek').value='0';$('record-time').textContent='00:00';
  if(!head)return;
  head.addEventListener('loadedmetadata',()=>{if(head.isConnected)$('record-seek').max=String(head.duration||1);});
  head.addEventListener('timeupdate',()=>{
    if(!head.isConnected)return;
    const t=Math.floor(head.currentTime);$('record-time').textContent=String(Math.floor(t/60)).padStart(2,'0')+':'+String(t%60).padStart(2,'0');$('record-seek').value=String(head.currentTime);
    if(!head.paused)for(const v of videos.slice(1))if(v.readyState>=2 && Math.abs(v.currentTime-head.currentTime)>.2)v.currentTime=head.currentTime;
  });
  head.addEventListener('ended',()=>{
    videos.forEach(v=>v.pause());
    for(const v of videos.slice(1))if(Number.isFinite(v.duration))v.currentTime=Math.min(head.currentTime,v.duration);
    $('record-play').textContent=ui('Play');
  });
}

function setupPlayback() {
  $('record-speed').onchange = event => {
    for (const video of $('record-grid').querySelectorAll('video')) video.playbackRate = Number(event.target.value);
  };
  $('record-play').onclick=async()=>{
      const videos=Array.from($('record-grid').querySelectorAll('video')),head=videos[0];if(!head)return;
      if(head.paused){if(head.ended)videos.forEach(v=>v.currentTime=0);try{await Promise.all(videos.map(v=>v.play()));if(head.isConnected)$('record-play').textContent=ui('Pause');else videos.forEach(v=>v.pause());}catch(e){videos.forEach(v=>v.pause());notice(e);}}
      else{videos.forEach(v=>v.pause());$('record-play').textContent=ui('Play');}
    };
  $('record-seek').oninput=e=>{for(const v of $('record-grid').querySelectorAll('video'))if(Number.isFinite(v.duration))v.currentTime=Math.min(Number(e.target.value),v.duration);};
}

export { setupPlayback, showRecordings, syncRecordingSelection };
