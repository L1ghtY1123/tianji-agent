import * as THREE from 'three';

const radians = THREE.MathUtils.degToRad;
const degrees = THREE.MathUtils.radToDeg;
const bounded = value => THREE.MathUtils.clamp(value, -1, 1);
const radius = .12;
export const colors = {x: 0xfb7780, z: 0x64c1ff, outward: 0xffb64d};

function approach(pitch, lateral, outwardSign) {
  const p = radians(pitch), a = radians(lateral);
  return new THREE.Vector3(Math.cos(a)*Math.cos(p), outwardSign*Math.sin(a), -Math.cos(a)*Math.sin(p));
}

export function graspBasis(pitch, lateral, roll, inwardY) {
  const z = approach(pitch, lateral, -inwardY);
  const a = radians(lateral), p = radians(pitch);
  // Projection of inward onto the plane normal to Z, continued through the two poles.
  const x = new THREE.Vector3(Math.sin(a)*Math.cos(p), inwardY*Math.cos(a), -Math.sin(a)*Math.sin(p));
  x.applyAxisAngle(z, radians(roll));
  return {x, y: new THREE.Vector3().crossVectors(z, x), z};
}

export function graspAngles({x,y,z}, inwardY) {
  const forward = z.x, down = -z.z;
  const nearest = forward >= 0 && down >= 0 ? Math.hypot(forward, down) : Math.max(forward, down);
  const inwardX = inwardY*x.y, inwardYLocal = inwardY*y.y;
  const roll = Math.hypot(inwardX,inwardYLocal) > 1e-12 ? degrees(Math.atan2(Math.abs(inwardYLocal),inwardX)) : null;
  return [roll, degrees(Math.acos(bounded(nearest))),
    degrees(Math.asin(bounded(-inwardY*z.y)))];
}

function samples(count, f) {
  return Array.from({length: count+1}, (_, i) => f(i/count));
}
function line(points, color, opacity, dashed = false) {
  const options = {color, transparent:true, opacity, depthWrite:false};
  const material = dashed ? new THREE.LineDashedMaterial({...options,dashSize:.006,gapSize:.0035})
    : new THREE.LineBasicMaterial(options);
  const result = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), material);
  if (dashed) result.computeLineDistances();
  return result;
}
function surface(points, indices, color, opacity) {
  const geom = new THREE.BufferGeometry().setFromPoints(points);
  geom.setIndex(indices);
  return new THREE.Mesh(geom, new THREE.MeshBasicMaterial({color,transparent:true,opacity,
    side:THREE.DoubleSide,depthWrite:false}));
}

function sphericalPatch(rows, color, opacity) {
  const columns=rows[0].length, faces=[];
  for(let j=0; j<rows.length-1; j++) {
    for(let i=0; i<columns-1; i++) {
      const k=j*columns+i;
      faces.push(k,k+1,k+columns,k+1,k+columns+1,k+columns);
    }
  }
  return surface(rows.flat(),faces,color,opacity);
}

// Every point represents a direction on a sphere about the fingertip TCP.
export function makeGuides(inwardY, limits) {
  const {abs_roll_about_z_deg:rollLimit, z_from_forward_down_sector_deg:sectorLimit, z_outward_deg:outLimit} = limits;
  const roll = new THREE.Group(), sector = new THREE.Group(), outward = new THREE.Group();
  // The caller orients this fan with the current approach axis and the zero-roll reference.
  const origin = new THREE.Vector3();
  const arc = samples(48, t => {
    const angle = radians((2*t-1)*rollLimit);
    return new THREE.Vector3(radius*Math.cos(angle),radius*Math.sin(angle),0);
  });
  const fan = arc.slice(1).flatMap((_,i)=>[0,i+1,i+2]);
  roll.add(surface([origin,...arc],fan,colors.x,.12));
  roll.add(line([origin,...arc,origin],colors.x,.92),line([origin,arc[24]],colors.x,.55,true));
  const direction = (pitch, lateral) => approach(pitch,lateral,-inwardY).multiplyScalar(radius);
  const at = (t, a) => {
    const extra = degrees(Math.acos(bounded(Math.cos(radians(sectorLimit))/Math.cos(radians(a)))));
    return direction(-extra + (90+2*extra)*t,a);
  };
  const pointRows = samples(20, v => samples(48, u => at(u,sectorLimit*(2*v-1))));
  sector.add(sphericalPatch(pointRows,colors.z,.15));
  for (const row of [0,5,10,15,20]) sector.add(line(pointRows[row],colors.z,row%20===0?.9:.4));
  for (const col of [0,12,24,36,48]) sector.add(line(pointRows.map(row=>row[col]),colors.z,col%48===0?.9:.4));
  sector.add(line(samples(40,u=>direction(90*u,0)),colors.z,.95));
  for (const pitch of [0,90]) sector.add(line([origin,direction(pitch,0)],colors.z,.45,true));
  const perimeter = line(samples(128,u=>direction(360*u,outLimit)),colors.outward,.48,true);
  perimeter.name='full-outward-circle';
  outward.add(perimeter);
  if (outLimit <= sectorLimit) {
    outward.add(line(samples(64,u=>at(u,outLimit)),colors.outward,1,true));
    if (outLimit < sectorLimit) {
      const strip = samples(12, v => samples(48, u => at(u,outLimit+v*(sectorLimit-outLimit))));
      const excess=sphericalPatch(strip,colors.outward,.18);
      excess.name='outside-sector-overlap';outward.add(excess);
    }
  }
  if (outLimit === 90) {
    const point=new THREE.Mesh(new THREE.SphereGeometry(.0025,10,6),new THREE.MeshBasicMaterial({color:colors.outward}));
    point.position.copy(direction(0,90));outward.add(point);
  }
  return {roll,sector,outward};
}

export function disposeGuides(guides) {
  for (const group of Object.values(guides)) {
    group.removeFromParent();
    group.traverse(object=>{object.geometry?.dispose();object.material?.dispose();});
  }
}

export function textSprite(text, color, height=.024) {
  const canvas=document.createElement('canvas');canvas.width=128;canvas.height=64;
  const ctx=canvas.getContext('2d');
  ctx.font='600 44px sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
  ctx.lineWidth=7;ctx.strokeStyle='#101923';ctx.strokeText(text,64,32);
  ctx.fillStyle=color;ctx.fillText(text,64,32);
  const texture=new THREE.CanvasTexture(canvas);texture.colorSpace=THREE.SRGBColorSpace;
  const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,depthTest:false,depthWrite:false}));
  sprite.scale.set(height*2,height,1);sprite.renderOrder=5;return sprite;
}

export function poseArrows() {
  const group=new THREE.Group();
  for (const [axis, vector, color] of [['+X',new THREE.Vector3(1,0,0),colors.x],['+Z',new THREE.Vector3(0,0,1),colors.z]]) {
    const arr=new THREE.ArrowHelper(vector,new THREE.Vector3(),radius,color,.012,.006);
    for(const part of [arr.line,arr.cone]) {part.material.depthTest=false;part.material.depthWrite=false;part.renderOrder=3;}
    const label=textSprite(axis,'#eef4f9');label.position.copy(vector).multiplyScalar(radius+.014);
    group.add(arr,label);
  }
  return group;
}
