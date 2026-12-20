import { api } from "../../core/api.js";
import { $, uiNode } from "../../core/dom.js";
import { cameraTitle, locale, ui } from "../../core/i18n.js";
import { activeStates, evaluationTaskValue } from "../../core/runs.js";
import { liveState, uiState, workspaceState } from "../../core/state.js";
import { emptyCameras, renderCameraGroups } from "../scene/cameras.js";

function evaluationMatchesSelectedTask(job) {
  const value = $("task").value;
  if (!job || !value) return !!job;
  return value === evaluationTaskValue(job);
}

function syncLiveSelection() {
  const job=workspaceState.jobs.find(j=>j.id===workspaceState.selected && j.project_id===workspaceState.project && j.kind==="evaluation" &&
    (uiState.workflowStage !== "evaluate" || evaluationMatchesSelectedTask(j)));
  const next=job?.id || "";
  if(liveState.liveJob!==next){
    liveState.liveJob=next;liveState.liveSequence="";++liveState.liveGeneration;
    emptyCameras($("live-grid"));$("live-caption").textContent="";
    $("live-status").textContent=ui(job?"No observation yet":"Waiting for an evaluation");
  }
  return job;
}

async function refreshLive() {
  const job=syncLiveSelection(), generation=liveState.liveGeneration;
  if(liveState.liveBusy || !job)return;
  liveState.liveBusy=true;
  try {
    const records=await api(`jobs/${job.id}/live`);
    if(workspaceState.selected!==job.id || workspaceState.project!==job.project_id || generation!==liveState.liveGeneration)return;
    const record=records.sort((a,b)=>b.captured_at-a.captured_at)[0];
    if(!record){$("live-status").textContent=ui("No observation yet");return;}
    const sequence=job.id+record.snapshot;
    if(sequence===liveState.liveSequence)return;
    const images=await Promise.all(record.images.map(item=>new Promise((resolve,reject)=>{
      const image=new Image();const timer=setTimeout(()=>reject(new Error(ui("Observation image timed out"))),5000);
      image.onload=()=>{clearTimeout(timer);resolve(image);};image.onerror=()=>{clearTimeout(timer);reject(new Error(ui("Observation image unavailable")));};image.src=item.url;
    })));
    if(workspaceState.selected!==job.id || workspaceState.project!==job.project_id || generation!==liveState.liveGeneration)return;
    liveState.liveSequence=sequence;
    renderCameraGroups($("live-grid"),record.images,(f,item,id)=>{
      const index=record.images.findIndex(i=>i.camera===item?.camera);
      if(index>=0){images[index].alt=cameraTitle(id);f.append(images[index]);}
      else f.append(uiNode("div","No observation yet","camera-placeholder"));
    }, job.request.robots);
    $("live-status").textContent=activeStates.includes(workspaceState.jobs.find(j=>j.id===workspaceState.selected)?.state)
      ? ui("Live observations · held during model wait")
      : ui("Last captured observation");
    $("live-caption").textContent=ui("{task} · step {step} · sim {seconds} s · {time}",{task:record.task,step:record.action_step,
      seconds:record.simulation_time_s.toFixed(2),time:new Date(record.captured_at*1000).toLocaleTimeString(locale())});
  } finally {liveState.liveBusy=false;}
}

export { evaluationMatchesSelectedTask, refreshLive, syncLiveSelection };
