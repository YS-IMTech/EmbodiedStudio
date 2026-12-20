import { node, uiNode } from "../../core/dom.js";
import { cameraKey, cameraSlots, cameraTitle, ui } from "../../core/i18n.js";

function emptyCameras(container) {
  container.replaceChildren();
  container.classList?.remove('team-cameras','robot-enlarged');
  for(const id of Object.keys(cameraSlots)) {
    const f=node('figure',undefined,'camera-view '+id);f.append(uiNode('div',container.id==='live-grid'?'No observation yet':'No recording yet','camera-placeholder'),node('figcaption',cameraTitle(id)));container.append(f);
  }
}

// The product name of a robot preset, as the docs write it.
function robotName(preset) {
  return {arx_x5: "ARX X5", r1pro: "R1 Pro"}[preset] || preset;
}

function cameraGroups(items) {
  const groups=new Map();
  for(const item of items) {
    const key=item.camera,camera=cameraKey(key);
    if(!camera)continue;
    if(!groups.has(camera.robot))groups.set(camera.robot,new Map());
    if(!groups.get(camera.robot).has(camera.slot))groups.get(camera.robot).set(camera.slot,{...item,key});
  }
  if(!groups.size)groups.set('',new Map());
  return Array.from(groups,([identity,views])=>({identity,views}));
}

function renderCameraGroups(grid,items,render,robots=[]) {
  const previousFocus=grid.dataset?.focusedRobot;
  grid.replaceChildren();grid.classList?.remove('robot-enlarged');
  const groups=cameraGroups(items),team=groups.length>1;
  grid.classList?.toggle('team-cameras',team);
  for(const group of groups) {
    const robot = robots.find(item => item.id === group.identity) || (!group.identity && robots.length === 1 ? robots[0] : null);
    const preset = robotName(robot?.preset);
    const title = robot && preset ? preset + " (" + robot.id + ")" : group.identity;
    const panel=team?node('section',undefined,'robot-camera-group'):grid;
    if(team) {
      const header=node('div',undefined,'robot-camera-heading'),button=uiNode('button','Enlarge','text-button');
      button.type='button';
      button.onclick=()=>{
        const enlarge=!panel.classList.contains('enlarged');
        grid.dataset.focusedRobot=enlarge?group.identity:'';
        grid.querySelectorAll('.robot-camera-group').forEach(p=>{
          p.hidden=enlarge&&p!==panel;p.classList.toggle('enlarged',enlarge&&p===panel);
          p.querySelector('button').textContent=ui(enlarge&&p===panel?'Show both':'Enlarge');
        });
        grid.classList.toggle('robot-enlarged',enlarge);
      };
      header.append(node('strong',title),button);panel.append(header);grid.append(panel);
    }
    if (!team && title) grid.append(node("div", title, "robot-camera-heading"));
    for(const slot of Object.keys(cameraSlots)) {
      const item=group.views.get(slot),key=item?.key||(group.identity?group.identity+'_':'')+'cam_'+slot;
      const frame=node('figure',undefined,'camera-view '+slot);
      if(frame.dataset)frame.dataset.camera=key;
      render(frame,item,key);frame.append(node('figcaption',cameraTitle(slot)));panel.append(frame);
    }
  }
  if(previousFocus) {
    const index=groups.findIndex(group=>group.identity===previousFocus);
    if(index>=0)grid.querySelectorAll('.robot-camera-heading button')[index]?.click();
  }
}

export { emptyCameras, renderCameraGroups, robotName };
