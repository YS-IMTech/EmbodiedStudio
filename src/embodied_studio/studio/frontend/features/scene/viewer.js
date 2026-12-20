import { node } from "../../core/dom.js";
import { ui } from "../../core/i18n.js";
import { lifecycleStore, taskStateStore, uiState } from "../../core/state.js";
import { evaluationMatchesSelectedTask } from "../evaluation/live.js";

import * as THREE from "../../vendor/three/three.module.js";

import { OrbitControls } from "../../vendor/three/OrbitControls.js";
import { RoomEnvironment } from "../../vendor/three/RoomEnvironment.js";

// A crafted scene.json must not steer same-origin GETs: only these asset names are fetched.
const assetName = /^[a-f0-9]{32}\.(?:bin|png)$/;

async function json(url) {
  const response = await fetch(url, {cache: "no-store"});
  if (!response.ok) throw new Error("Scene data unavailable");
  return response.json();
}

async function buffer(url, name) {
  if (!assetName.test(name)) throw new Error("Invalid scene asset");
  const response = await fetch(url + name, {cache: "no-store"});
  if (!response.ok) throw new Error("Scene snapshot expired");
  return response.arrayBuffer();
}

function floats(data, spec) {
  if (!Number.isSafeInteger(spec.offset) || !Number.isSafeInteger(spec.count) ||
      spec.offset < 0 || spec.count < 0 || spec.offset % 4 || spec.offset + spec.count * 4 > data.byteLength)
    throw new Error("Invalid scene buffer");
  return new Float32Array(data, spec.offset, spec.count).slice();
}

function smoothDeformedNormals(positions, groups, normals, sums) {
  sums.fill(0);
  for (let i = 0; i < groups.length; i += 3) {
    const a = i * 3, b = a + 3, c = a + 6;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1],
      uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1],
      vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (let j = 0; j < 3; j++) {
      const offset = groups[i + j] * 3;
      sums[offset] += nx; sums[offset + 1] += ny; sums[offset + 2] += nz;
    }
  }
  for (let i = 0; i < groups.length; i++) {
    const offset = groups[i] * 3, x = sums[offset], y = sums[offset + 1], z = sums[offset + 2];
    const length = Math.hypot(x, y, z);
    // Keep the previous normal for a temporarily degenerate surface patch.
    if (length > 1e-20) {
      normals[i * 3] = x / length; normals[i * 3 + 1] = y / length; normals[i * 3 + 2] = z / length;
    }
  }
}

class SceneViewer {
  constructor(host) {
    this.host = host; this.nodes = new Map(); this.ticket = 0; this.sequence = -1;
    this.status = host.querySelector(".scene3d-status");
    this.surface = host.querySelector(".scene3d-surface");
    this.placeholder = this.surface.querySelector(".scene3d-empty");
    this.notice = host.querySelector(".scene3d-notice");
    this.resetButton = host.querySelector("[data-view-reset]");
    this.fullButton = host.querySelector("[data-view-full]");
    this.resetButton.onclick = () => this.fit();
    this.fullButton.onclick = () => this.expand(!host.classList.contains("is-expanded"));
    document.addEventListener("keydown", event => {
      if (event.key === "Escape" && host.classList.contains("is-expanded")) this.expand(false);
    });
  }
  expand(value) {
    this.host.classList.toggle("is-expanded", value);
    document.body.classList.toggle("scene3d-expanded", !!document.querySelector(".scene3d-panel.is-expanded"));
    this.fullButton.textContent = value ? ui("Collapse") : ui("Expand");
    this.fullButton.setAttribute("aria-expanded", String(value));
    this.draw();
  }
  initialize() {
    if (this.renderer) return;
    this.renderer = new THREE.WebGLRenderer({antialias: true, alpha: false, logarithmicDepthBuffer: true});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor(0xf3f3f1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.domElement.setAttribute("aria-label", ui("Interactive 3D scene. Drag to orbit, right-drag to pan, scroll to zoom."));
    this.surface.append(this.renderer.domElement);
    this.scene = new THREE.Scene();
    // Image-based room lighting: metallic robot links otherwise render as black silhouettes.
    const environment = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = environment.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.7;
    environment.dispose();
    this.camera = new THREE.PerspectiveCamera(42, 1, 0.01, 1000);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.draw());
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x777777, 1.5));
    const light = new THREE.DirectionalLight(0xffffff, 2.0);
    light.position.set(4, -5, 8); this.scene.add(light);
    this.content = new THREE.Group(); this.scene.add(this.content);
    this.resize = new ResizeObserver(() => {
      const w = this.surface.clientWidth, h = this.surface.clientHeight;
      if (!w || !h) return;
      this.renderer.setSize(w, h, false); this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix(); this.draw();
    });
    this.resize.observe(this.surface);
  }
  draw() { if (this.renderer && !this.host.hidden) this.renderer.render(this.scene, this.camera); }
  clear() {
    this.expand(false);
    this.ticket++; this.url = ""; this.revision = ""; this.sequence = -1;
    for (const mesh of this.nodes.values()) {
      mesh.geometry.dispose(); mesh.material.map?.dispose(); mesh.material.dispose();
    }
    this.nodes.clear(); this.content?.clear();
    this.status.textContent = "";
    this.notice.hidden = true; this.notice.replaceChildren();
    this.placeholder.hidden = false;
    this.resetButton.disabled = true; this.fullButton.disabled = true;
    this.draw();
  }
  fit() {
    if (!this.nodes.size) return;
    this.content.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(this.content);
    const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 0.25);
    this.controls.target.copy(center);
    const direction = this.up === "Y" ? new THREE.Vector3(1, 0.8, 1) : new THREE.Vector3(1, -1.3, 0.9);
    this.camera.position.copy(center).addScaledVector(direction.normalize(), radius / Math.sin(THREE.MathUtils.degToRad(21)) * 1.06);
    this.camera.near = Math.max(radius / 200, 0.005); this.camera.far = radius * 50;
    this.camera.updateProjectionMatrix();
    this.controls.maxDistance = radius * 30; this.controls.minDistance = radius * 0.015;
    this.controls.update(); this.draw();
  }
  async load(url, live) {
    this.initialize();
    if (this.url === url && this.revision) return this.update(live);
    this.clear(); this.url = url;
    const ticket = this.ticket;
    this.status.textContent = ui("Loading scene…");
    const manifest = await json(url + "scene.json"), data = await buffer(url, manifest.buffer);
    if (ticket !== this.ticket) return;
    if (manifest.schema !== 1 || !Array.isArray(manifest.nodes)) throw new Error("Unsupported scene format");
    this.up = manifest.up_axis;
    this.camera.up.set(0, this.up === "Y" ? 1 : 0, this.up === "Y" ? 0 : 1);
    // OrbitControls captures the camera's up axis when it is constructed.
    this.controls.dispose();
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.addEventListener("change", () => this.draw());
    const loader = new THREE.TextureLoader();
    for (const item of manifest.nodes) {
      const g = item.geometry; let geometry;
      if (g.kind === "mesh") {
        geometry = new THREE.BufferGeometry();
        geometry.setAttribute("position", new THREE.BufferAttribute(floats(data, g.position), 3));
        if (g.normal) geometry.setAttribute("normal", new THREE.BufferAttribute(floats(data, g.normal), 3));
        else geometry.computeVertexNormals();
        if (g.uv) geometry.setAttribute("uv", new THREE.BufferAttribute(floats(data, g.uv), 2));
        if (g.normal_group && g.normal) {
          const groups = floats(data, g.normal_group), count = geometry.getAttribute("position").count;
          if (groups.length !== count || count % 3 ||
              groups.some(id => !Number.isInteger(id) || id < 0 || id >= count))
            throw new Error("Invalid smooth normal groups");
          geometry.userData.normalGroups = groups;
          geometry.userData.normalSums = new Float32Array(count * 3);
        }
      } else if (g.kind === "cube") geometry = new THREE.BoxGeometry(g.size, g.size, g.size);
      else if (g.kind === "sphere") geometry = new THREE.SphereGeometry(g.radius, 24, 16);
      else {
        geometry = g.kind === "capsule" ? new THREE.CapsuleGeometry(g.radius, g.height, 8, 24) :
          g.kind === "cone" ? new THREE.ConeGeometry(g.radius, g.height, 24) :
          new THREE.CylinderGeometry(g.radius, g.radius, g.height, 24);
        if (g.axis === "Z") geometry.rotateX(Math.PI / 2);
        if (g.axis === "X") geometry.rotateZ(Math.PI / 2);
      }
      const material = new THREE.MeshStandardMaterial({
        color: new THREE.Color(...item.material.color), roughness: item.material.roughness,
        metalness: item.material.metalness, side: THREE.DoubleSide,
      });
      if (item.material.texture && assetName.test(item.material.texture)) {
        material.map = loader.load(url + item.material.texture, () => { if (ticket === this.ticket) this.draw(); });
        material.map.colorSpace = THREE.SRGBColorSpace;
        material.map.wrapS = material.map.wrapT = THREE.RepeatWrapping;
        material.map.flipY = true;
      }
      const mesh = new THREE.Mesh(geometry, material);
      mesh.name = item.name; mesh.matrixAutoUpdate = false; mesh.matrix.fromArray(item.matrix);
      this.content.add(mesh); this.nodes.set(item.id, mesh);
    }
    this.revision = manifest.revision;
    this.placeholder.hidden = true; this.resetButton.disabled = false; this.fullButton.disabled = false;
    const warnings = [...new Set(manifest.warnings || [])];
    this.notice.hidden = !warnings.length;
    if (warnings.length) {
      this.notice.append(node("summary",
        ui("3D preview has {count} issue(s) · inspect before evaluation", {count: warnings.length})));
      const list = node("ul");
      for (const warning of warnings) list.append(node("li", warning));
      this.notice.append(list);
    }
    await this.update(live);
    if (ticket === this.ticket) this.fit();
  }
  async update(live) {
    const ticket = this.ticket, url = this.url;
    const state = await json(url + "latest.json");
    if (ticket !== this.ticket) return;
    if (state.revision !== this.revision) {
      this.revision = "";
      return this.load(url, live);
    }
    if (state.sequence !== this.sequence) {
      const data = await buffer(url, state.buffer);
      if (ticket !== this.ticket) return;
      for (const item of state.nodes) {
        const mesh = this.nodes.get(item.id); if (!mesh) continue;
        mesh.matrix.fromArray(item.matrix); mesh.matrixWorldNeedsUpdate = true;
        if (item.position) {
          const values = floats(data, item.position), attribute = mesh.geometry.getAttribute("position");
          if (values.length !== attribute.array.length) throw new Error("Scene topology changed");
          attribute.array.set(values); attribute.needsUpdate = true;
          const { normalGroups, normalSums } = mesh.geometry.userData;
          if (normalGroups) {
            const normal = mesh.geometry.getAttribute("normal");
            smoothDeformedNormals(values, normalGroups, normal.array, normalSums);
            normal.needsUpdate = true;
          } else mesh.geometry.computeVertexNormals();
          mesh.geometry.computeBoundingSphere();
        }
      }
      this.sequence = state.sequence; this.draw();
    }
    this.status.textContent = live ?
      `${ui("Simulation")} ${state.simulation_time_s.toFixed(2)} s · ${ui("Step")} ${state.action_step}` :
      ui("Scene preview");
  }
}

function panel(id) {
  const root = node("section", undefined, "scene3d-panel"); root.id = id;
  const toolbar = node("div", undefined, "scene3d-toolbar");
  toolbar.append(node("strong", ui("3D scene")), node("span", "", "scene3d-status"));
  for (const [key, label] of [["reset", "Reset view"], ["full", "Expand"]]) {
    const button = node("button", ui(label)); button.type = "button";
    button.dataset["view" + key[0].toUpperCase() + key.slice(1)] = ""; button.disabled = true; toolbar.append(button);
  }
  const surface = node("div", undefined, "scene3d-surface");
  surface.append(node("div", ui("3D will appear after a native scene check."), "scene3d-empty"));
  const help = node("div", ui("Drag to orbit · Right-drag to pan · Scroll to zoom"), "scene3d-help");
  const notice = node("details", undefined, "scene3d-notice"); notice.hidden = true;
  root.append(toolbar, notice, surface, help); return root;
}

let buildHost, liveHost, buildViewer, liveViewer, toggle;

function showBuild(value) {
  buildHost.hidden = !value;
  document.getElementById("scene-area").classList.toggle("three-mode", value);
  toggle.setAttribute("aria-pressed", String(value)); buildViewer.draw();
}

function setupSceneView() {
  buildHost = panel("scene3d-build"); liveHost = panel("scene3d-live");
  buildHost.hidden = true;
  document.querySelector("#scene-area .viewport").before(buildHost);
  document.getElementById("live-scene-details").append(liveHost);
  buildViewer = new SceneViewer(buildHost); liveViewer = new SceneViewer(liveHost);
  toggle = node("button", "3D", "view-button"); toggle.type = "button"; toggle.id = "show-scene3d"; toggle.disabled = true;
  document.getElementById("cameras").after(toggle);
  toggle.onclick = () => showBuild(buildHost.hidden);
  document.getElementById("cameras").addEventListener("click", () => showBuild(false));
  document.getElementById("scene-area").addEventListener("click", e => {
    if (e.target.closest("#older-scene-views")) showBuild(false);
  });
}

let busy = false, context = "", lastSourceCheck = 0, buildSources = [], liveSources = [], fixedSources = [];

let viewerLanguage = "";

async function updateSceneView(selected, jobs, project) {
  if (viewerLanguage !== uiState.uiLanguage) {
    viewerLanguage = uiState.uiLanguage;
    for (const host of [buildHost, liveHost]) {
      host.querySelector("strong").textContent = ui("3D scene");
      host.querySelector("[data-view-reset]").textContent = ui("Reset view");
      host.querySelector("[data-view-full]").textContent = host.classList.contains("is-expanded") ?
        ui("Collapse") : ui("Expand");
      host.querySelector(".scene3d-help").textContent = ui("Drag to orbit · Right-drag to pan · Scroll to zoom");
      host.querySelector(".scene3d-empty").textContent = ui("3D will appear after a native scene check.");
      host.querySelector("canvas")?.setAttribute("aria-label", ui("Interactive 3D scene. Drag to orbit, right-drag to pan, scroll to zoom."));
    }
  }
  const current = jobs.find(j => j.id === selected);
  let build = current && current.kind !== "evaluation" ? current :
    jobs.find(j => j.kind !== "evaluation" && j.project_id === project);
  const draft = lifecycleStore.lifecycleState?.active_draft;
  if (draft && build?.created_at < draft.created_at) build = null;
  let evaluation = current?.kind === "evaluation" ? current : null;
  const selectedTask = document.getElementById("task").value;
  const fixed = lifecycleStore.lifecycleState?.versions.find(v => selectedTask === `project:${v.id}@${v.version}`);
  if (evaluation && location.hash === "#evaluate" && !evaluationMatchesSelectedTask(evaluation))
    evaluation = null;
  const parent = draft && lifecycleStore.lifecycleState?.versions.find(v =>
    v.id === draft.task_id && v.version === draft.parent_version);
  const reviewId = location.hash === "#evaluate" ? fixed?.confirmation?.review_id :
    (taskStateStore.taskState.current_review || parent?.confirmation?.review_id || fixed?.confirmation?.review_id ||
      lifecycleStore.lifecycleState?.versions[0]?.confirmation?.review_id);
  const key = `${project}:${build?.id}:${evaluation?.id}:${reviewId}:${location.hash}`;
  if (key !== context) {
    context = key; buildViewer.clear(); liveViewer.clear(); buildSources = []; liveSources = []; fixedSources = [];
    lastSourceCheck = 0; toggle.disabled = true; showBuild(false);
  }
  if (busy) return;
  busy = true;
  try {
    if (Date.now() - lastSourceCheck > 3000) {
      [buildSources, liveSources, fixedSources] = await Promise.all([
        build ? json(`/api/jobs/${build.id}/scene3d`) : [],
        evaluation ? json(`/api/jobs/${evaluation.id}/scene3d`) : [],
        project && reviewId ? json(`/api/projects/${project}/review-scene/${reviewId}/`) : [],
      ]);
      if (context !== key) return;
      lastSourceCheck = Date.now();
    }
    const source = (location.hash === "#evaluate" ? fixedSources.at(-1) :
      (buildSources.at(-1) || fixedSources.at(-1)));
    if (source && location.hash !== "#evaluate") {
      const fresh = buildViewer.url !== source.url;
      toggle.disabled = false;
      if (fresh) showBuild(true);
      await buildViewer.load(source.url, false);
    }
    if (context !== key) return;
    const live = liveSources.at(-1);
    if (location.hash === "#evaluate" && (live || source))
      await liveViewer.load((live || source).url, !!live);
  } catch {
    const viewer = evaluation ? liveViewer : buildViewer;
    viewer.status.textContent = ui("3D unavailable · retrying");
  } finally { busy = false; }
}

export { setupSceneView, updateSceneView };
