import * as THREE from 'three';
import {OBJLoader} from 'three/addons/loaders/OBJLoader.js';

function values(text, defaultVector) {
  return text ? text.trim().split(/\s+/).map(Number) : defaultVector;
}
function origin(element) {
  const offset=element.querySelector(':scope > origin');
  const [x,y,z]=values(offset?.getAttribute('rpy'),[0,0,0]);
  const xyz=values(offset?.getAttribute('xyz'),[0,0,0]);
  return new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(x,y,z,'ZYX')).setPosition(...xyz);
}

// Open gripper joints sit at zero. Compose the authored visual origins starting
// at each mount, then express the result in that arm's calibrated front TCP.
export async function loadGripperModels({urdf_url, arms}) {
  const url=new URL(urdf_url,location.href);
  const response=await fetch(url);
  if(!response.ok) throw new Error('无法读取夹爪 URDF');
  const robot=new DOMParser().parseFromString(await response.text(),'application/xml');
  if(robot.querySelector('parsererror')) throw new Error('夹爪 URDF 解析失败');
  const joints=new Map([...robot.querySelectorAll('robot > joint')].map(j=>[j.querySelector('child').getAttribute('link'),j]));
  const meshes=new Map(),loader=new OBJLoader();
  const shell=new THREE.MeshStandardMaterial({color:0x687582,roughness:.65,metalness:.32,side:THREE.DoubleSide});
  const steel=new THREE.MeshStandardMaterial({color:0xa5b2bc,roughness:.42,metalness:.48,side:THREE.DoubleSide});
  function meshFor(filename) {
    const path=new URL(filename,url).href;
    if(!meshes.has(path)) meshes.set(path,loader.loadAsync(path).then(obj=>{
      obj.traverse(child=>{
        if(!child.isMesh) return;
        const tint=material=>/steel/i.test(material?.name ?? '') ? steel : shell;
        child.material=Array.isArray(child.material) ? child.material.map(tint) : tint(child.material);
      });
      return obj;
    }));
    return meshes.get(path);
  }
  const models={};
  await Promise.all(Object.entries(arms).map(async ([arm,description])=>{
    const side=arm==='A'?'L':'R', offsets=description.front_offset_m;
    const local=new Map([['TCP_Link_'+side,new THREE.Matrix4().makeTranslation(-offsets[0],-offsets[1],-offsets[2])]]);
    function transform(name) {
      if(local.has(name)) return local.get(name);
      const joint=joints.get(name);
      if(!joint) throw new Error('夹爪模型缺少安装关系 '+name);
      const parent=joint.querySelector('parent').getAttribute('link');
      local.set(name,transform(parent).clone().multiply(origin(joint)));
      return local.get(name);
    }
    const gripper=new THREE.Group();
    const visuals=[...robot.querySelectorAll('robot > link')].filter(link=>link.getAttribute('name').startsWith('grip'+side+'_'))
      .flatMap(link=>[...link.querySelectorAll(':scope > visual')].map(visual=>({link,visual})));
    if(!visuals.length) throw new Error('没有找到夹爪外形 '+arm);
    await Promise.all(visuals.map(async ({link,visual})=>{
      const mesh=visual.querySelector('geometry > mesh');
      const model=(await meshFor(mesh.getAttribute('filename'))).clone();
      const scales=values(mesh.getAttribute('scale'),[1,1,1]);
      model.matrixAutoUpdate=false;
      model.matrix.copy(transform(link.getAttribute('name'))).multiply(origin(visual)).scale(new THREE.Vector3(...scales));
      gripper.add(model);
    }));
    models[arm]=gripper;
  }));
  return models;
}
