import { api } from "../../core/api.js";
import { $, choice, node, notice } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { activeStates, refreshRuns, selectSubmittedJob } from "../../core/runs.js";
import { modelState, sceneState, uiState, workspaceState } from "../../core/state.js";
import { refinementOverride } from "../authoring/review-options.js";

async function refreshSceneEditor(job, artifacts) {
  const sceneItems = artifacts.filter((a) => a.kind === "scene_info");
  const item = sceneItems.find((a) => a.selected_scene) || sceneItems.at(-1);
  const eligible = item && job.kind === "authoring" && job.result?.id &&
    !activeStates.includes(job.state) && job.result?.status !== "needs_user";
  $("scene-edit-panel").hidden = !eligible;
  if (!eligible) { sceneState.sceneEditor.key = ""; return; }
  const key = job.id + ":" + item.id;
  $("apply-object").disabled = !modelState.sceneReady || workspaceState.jobs.some((j) => activeStates.includes(j.state));
  if (sceneState.sceneEditor.key === key) return;
  const response = await fetch(item.url);
  if (!response.ok) throw new Error(ui("Scene properties unavailable"));
  const data = await response.json();
  if (workspaceState.selected !== job.id || workspaceState.project !== job.project_id) return;
  const objects = (data.objects || []).filter((o) => o.type === "MESH" &&
    o.matrix_world?.length === 4 && o.dimensions?.length === 3);
  sceneState.sceneEditor = {key, job, objects};
  $("scene-object").replaceChildren();
  objects.forEach((o) => choice($("scene-object"), o.name, o.name));
  $("scene-edit-source").textContent = ui("Blender build {id} · world coordinates · metres", {id: item.id.slice(0, 8)});
  $("object-changes").value = "";
  showSceneObject();
}

function showSceneObject() {
  const object = sceneState.sceneEditor.objects.find((o) => o.name === $("scene-object").value);
  if (!object) return;
  ["x", "y", "z"].forEach((axis, i) => $("object-" + axis).value = Number(object.matrix_world[i][3]).toFixed(5));
  ["width", "depth", "height"].forEach((axis, i) => $("object-" + axis).value = Number(object.dimensions[i]).toFixed(5));
  $("scene-object-info").textContent = ui("Materials: {materials}", {materials: object.materials?.join(", ") || ui("none")}) +
    (object.parent ? ui(" · parent: {parent}", {parent: object.parent}) : "");
}

function setupSceneEditor() {
    $("scene-object").onchange = showSceneObject;
    $("scene-edit-form").onsubmit = async (event) => {
      event.preventDefault();
      const job = sceneState.sceneEditor.job;
      if (!job || workspaceState.selected !== job.id || workspaceState.project !== job.project_id || !modelState.sceneReady) return;
      const vector = (keys) => keys.map((key) => Number($("object-" + key).value));
      const position = vector(["x", "y", "z"]), dimensions = vector(["width", "depth", "height"]);
      if (![...position, ...dimensions].every(Number.isFinite) || dimensions.some((v) => v <= 0)) return;
      $("apply-object").disabled = true;
      try {
        const requestedProject = workspaceState.project;
        const edit = {object: $("scene-object").value, world_position_m: position,
          dimensions_m: dimensions, additional_requirements: $("object-changes").value};
        const prompt = "User requested this local scene edit through Studio:\n" + JSON.stringify(edit, null, 2) +
          "\nUpdate editable Blender construction and affected configuration, preserving other requirements. " +
          "Rebuild, inspect appearance and rerun affected native checks. Ask before changing task meaning or scoring.";
        const next = await api(`projects/${workspaceState.project}/authoring`, {prompt, resume: job.result.id, task_selection: null,
          model: $("scene-model").value, effort: $("scene-effort").value, ...refinementOverride()});
        if (requestedProject !== workspaceState.project) return;
        selectSubmittedJob(next);
        sceneState.sceneEditor.key = ""; $("scene-edit-panel").hidden = true;
        await refreshRuns(); notice(ui("Scene modification queued with the same Agent."));
      } catch (error) { notice(error); $("apply-object").disabled = false; }
    };
}

function scenePreviews(items) {
  const images=items.filter(x=>x.kind==="image");
  const key="scene:"+uiState.uiLanguage+JSON.stringify(images);if(key===sceneState.mediaKey)return;sceneState.mediaKey=key;
  $("primary-video").pause();$("primary-video").hidden=true;$("primary-image").hidden=true;$("empty-view").hidden=false;$("camera-label").hidden=true;$("cameras").replaceChildren();
  let more=$("older-scene-views");if(!more){more=node("details");more.id="older-scene-views";$("scene-composer").before(more);}more.replaceChildren();
  const reversed=[...images].reverse();
  const groups=[
    ["scene",ui("Scene"),reversed.find(x=>x.name.startsWith("Task camera")&&x.name.endsWith("-camera-0.png")) || reversed.find(x=>x.name==="IsaacLab preview") || reversed.find(x=>x.name==="Blender preview")],
    ["reference",ui("Reference"),images.find(x=>x.role==="reference")],
    ["clay",ui("Clay"),reversed.find(x=>x.name==="Blender clay")],
  ];
  function display(item,label){$("primary-image").src=item.url;$("primary-image").hidden=false;$("empty-view").hidden=true;$("camera-label").hidden=false;$("camera-label").textContent=label;}
  const preferred=groups.find(g=>g[0]===sceneState.sceneView&&g[2]) || groups.find(g=>g[2]);
  for(const [id,label,item] of groups){const button=node("button",label,"view-button");button.type="button";button.disabled=!item;button.setAttribute("aria-pressed",String(preferred?.[0]===id));button.onclick=()=>{sceneState.sceneView=id;display(item,label);$("cameras").querySelectorAll("button").forEach(n=>n.setAttribute("aria-pressed",String(n===button)));};$("cameras").append(button);}
  if(preferred)display(preferred[2],preferred[1]);
  const extras=images.filter(x=>!groups.some(g=>g[2]?.id===x.id));more.hidden=!extras.length;
  more.append(node("summary",ui("Other views & earlier previews")));const list=node("div",undefined,"cameras");
  for(const item of extras){const button=node("button",undefined,"camera");button.type="button";const image=node("img");image.src=item.url;image.alt=item.name;button.append(image,node("span",item.name));button.onclick=()=>display(item,item.name);list.append(button);}more.append(list);
}

export { refreshSceneEditor, scenePreviews, setupSceneEditor };
