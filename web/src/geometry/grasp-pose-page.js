import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {request} from '../shared/api.js';
import {disposeGuides, graspAngles, graspBasis, makeGuides, poseArrows, textSprite} from './grasp-pose-geometry.js';
import {loadGripperModels} from './grasp-pose-model.js';
import './grasp-pose.css';

const presets = {diagonal:[60,0,0],vertical:[90,0,0],outside:[75,25,0],
  roll:[90,0,45],sector:[-40,0,0],behind:[105,0,0]};
const views = {oblique:[-.79,-.53,.32],rear:[-1,0,0],side:[0,-1,0],top:[0,-.0001,1]};
const ruleKeys = ['abs_roll_about_z_deg','z_from_forward_down_sector_deg','z_outward_deg'];
const ruleNames = ['滚转幅度','+Z 离扇区','+Z 向外'];
const displayAngle = angle => String(Math.round(angle*10)/10)+'°';

function baseAxes() {
  const group=new THREE.Group();
  for (const [axis,label] of [[new THREE.Vector3(1,0,0),'X₀'],[new THREE.Vector3(0,1,0),'Y₀'],[new THREE.Vector3(0,0,1),'Z₀']]) {
    group.add(new THREE.ArrowHelper(axis,new THREE.Vector3(),.024,0x8298a7,.005,.0028));
    const text=textSprite(label,'#b5c7d3',.020);
    text.position.copy(axis).multiplyScalar(.034);group.add(text);
  }
  return group;
}

export function mountGraspPoseView(root) {
  const get=selector=>root.querySelector(selector), all=selector=>[...root.querySelectorAll(selector)];
  const plot=get('.grasp-plot'), result=get('[data-result]'), error=get('[data-error]');
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:false,powerPreference:'low-power'});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio,2));
  renderer.setClearColor(0x101923);
  const canvas=renderer.domElement;
  canvas.setAttribute('role','img');canvas.setAttribute('aria-label','可旋转的天机 RAG100 夹爪和三个抓取/放置姿态限制范围');
  plot.append(canvas);
  const camera=new THREE.OrthographicCamera(-.2,.2,.2,-.2,.01,4);
  camera.up.set(0,0,1);
  const controls=new OrbitControls(camera,canvas);
  controls.enablePan=false;controls.enableDamping=false;controls.minZoom=.55;controls.maxZoom=3;
  const scene=new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xf0f8ff,0x748291,1.65));
  const key=new THREE.DirectionalLight(0xffffff,2.2);key.position.set(-1,-1,2);scene.add(key);
  const groups={},posed={},guides={};
  for(const arm of ['A','B']){
    groups[arm]=new THREE.Group();posed[arm]=new THREE.Group();
    posed[arm].add(poseArrows());groups[arm].add(posed[arm]);scene.add(groups[arm]);
  }
  const compass=baseAxes();scene.add(compass);
  const selectors=all('[data-angle]'),guideInputs=all('[data-guide]');
  let arm='both',config=null,modelsLoaded=false,loading=false,active=false,frame=0;
  function setCamera(view) {
    camera.position.fromArray(views[view]).normalize().multiplyScalar(.9);
    camera.zoom=1;controls.target.set(0,0,0);camera.updateProjectionMatrix();controls.update();
    get('[data-camera]').value=view;invalidate();
  }
  function invalidate() {
    if(active && !frame) frame=requestAnimationFrame(draw);
  }
  function draw() {
    frame=0;
    if(!active || root.hidden) return;
    const arms=arm==='both' ? ['A','B'] : [arm];
    const w=plot.clientWidth;
    const stacked=arms.length===2 && w<530;
    plot.classList.toggle('stacked',stacked);
    const h=plot.clientHeight;
    if(!w || !h) return;
    renderer.setSize(w,h,false);
    const halfHeight=.20;
    renderer.setScissorTest(true);
    for(const [i,id] of arms.entries()){
      const x=stacked?0:Math.round(i*w/arms.length), right=stacked?w:Math.round((i+1)*w/arms.length);
      const y=stacked?Math.round((arms.length-1-i)*h/arms.length):0;
      const top=stacked?Math.round((arms.length-i)*h/arms.length):h;
      const halfWidth=halfHeight*(right-x)/(top-y);
      const height=Math.max(halfHeight,halfHeight*.15/halfWidth),width=height*(right-x)/(top-y);
      camera.left=-width;camera.right=width;camera.top=height;camera.bottom=-height;
      camera.updateProjectionMatrix();camera.updateMatrixWorld();
      const screenX=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0);
      const screenY=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,1);
      compass.scale.setScalar(1/camera.zoom);
      compass.position.copy(controls.target)
        .addScaledVector(screenX,(width-.056)/camera.zoom).addScaledVector(screenY,(-height+.056)/camera.zoom);
      groups.A.visible=id==='A';groups.B.visible=id==='B';
      renderer.setViewport(x,y,right-x,top-y);renderer.setScissor(x,y,right-x,top-y);
      renderer.render(scene,camera);
    }
    renderer.setScissorTest(false);
  }
  function update() {
    for(const b of all('[data-arm]')) b.setAttribute('aria-pressed',String(b.dataset.arm===arm));
    for(const label of all('[data-caption]')) label.hidden=arm!=='both' && arm!==label.dataset.caption;
    const values=selectors.map(el=>Number(el.value));
    get('[data-preset]').value=Object.keys(presets).find(id=>presets[id].every((v,i)=>v===values[i])) ?? 'custom';
    selectors.forEach((el,i)=>{
      const value=values[i], text=el.dataset.angle==='lateral' && value!==0
        ? (value<0?'向内 ':'向外 ')+displayAngle(Math.abs(value)) : displayAngle(value);
      get('[data-value="'+el.dataset.angle+'"]').textContent=text;el.setAttribute('aria-valuetext',text);
    });
    if(!config){invalidate();return;}
    let measured;
    for(const side of ['A','B']){
      const sign=config.arms[side].inward_y;
      const basis=graspBasis(...values,sign);
      posed[side].quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(basis.x,basis.y,basis.z));
      for(const input of guideInputs) guides[side][input.dataset.guide].visible=input.checked;
      const angles=graspAngles(basis,sign);
      const zeroRoll=graspBasis(values[0],values[1],0,sign);
      guides[side].roll.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(zeroRoll.x,zeroRoll.y,zeroRoll.z));
      if(angles[0]===null) guides[side].roll.visible=false;
      const sectorVisible=guides[side].sector.visible;
      const boundary=guides[side].outward;
      boundary.getObjectByName('full-outward-circle').visible=!sectorVisible ||
        config.limits_deg.z_outward_deg>config.limits_deg.z_from_forward_down_sector_deg;
      const excludedBand=boundary.getObjectByName('outside-sector-overlap');
      if(excludedBand) excludedBand.visible=sectorVisible;
      if(side===(arm==='B'?'B':'A')) measured=angles;
    }
    const pass=measured.map((angle,i)=>angle!==null && angle<=config.limits_deg[ruleKeys[i]]+config.tolerance_deg);
    for(const [i,name] of ruleNames.entries()){
      const span=get('[data-rule="'+i+'"]'), limit=config.limits_deg[ruleKeys[i]];
      span.dataset.failed=String(!pass[i]);
      const reading=measured[i]===null?'无定义':displayAngle(measured[i]);
      span.textContent=name+' '+reading+' / '+displayAngle(limit)+(pass[i]?'':' 超限');
    }
    const accepted=pass.every(Boolean);
    result.textContent=accepted?'姿态通过':'姿态被筛除';result.dataset.failed=String(!accepted);invalidate();
  }
  async function refresh() {
    if(!active || loading) return;
    loading=true;
    try {
      const next=await request('/api/grasp-pose-view');
      if(!config || ruleKeys.some(k=>next.limits_deg[k]!==config.limits_deg[k])){
        for(const id of ['A','B']){
          if(guides[id]) disposeGuides(guides[id]);
          guides[id]=makeGuides(next.arms[id].inward_y,next.limits_deg);
          groups[id].add(...Object.values(guides[id]));
        }
      }
      config=next;
      get('.grasp-heading h2').textContent='抓取/放置姿态限制';
      get('.grasp-heading p').textContent='指端 TCP · 基座坐标系 · 按执行臂检查抓取与放置';
      ruleKeys.forEach((k,i)=>get('[data-limit="'+i+'"]').textContent=displayAngle(config.limits_deg[k]));
      update();
      if(!modelsLoaded) {
        const models=await loadGripperModels(config);
        for(const id of ['A','B']) posed[id].add(models[id]);
        modelsLoaded=true;
      }
      error.hidden=true;invalidate();
    } catch(e) {
      error.textContent='读取夹爪姿态限制失败：'+e.message;error.hidden=false;
    } finally {loading=false;}
  }
  controls.addEventListener('change',invalidate);
  controls.addEventListener('start',()=>{get('[data-camera]').value='free';});
  for(const b of all('[data-arm]')) b.addEventListener('click',()=>{arm=b.dataset.arm;update();});
  selectors.forEach(el=>el.addEventListener('input',update));
  guideInputs.forEach(el=>el.addEventListener('change',update));
  get('[data-camera]').addEventListener('change',e=>setCamera(e.target.value));
  get('[data-preset]').addEventListener('change',e=>{
    const p=presets[e.target.value];selectors.forEach((el,i)=>{el.value=p[i];});update();
  });
  new ResizeObserver(invalidate).observe(plot);
  document.getElementById('planning-dialog').addEventListener('close',refresh);
  window.addEventListener('focus',refresh);
  setCamera('oblique');update();
  return {setActive(visible) {
    if(visible===active) return;
    active=visible;controls.enabled=visible;
    if(visible) {void refresh();invalidate();}
    else if(frame){cancelAnimationFrame(frame);frame=0;}
  }};
}
