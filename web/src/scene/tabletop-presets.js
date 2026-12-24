// Isaac M6 workcell recipes for the manual editor only. Nothing here is task evidence.
const table = {"color_rgba":[0.8,0.8,0.8,1],"fixed":true,"gravity_enabled":false,"id":"table_main","label":"TABLE_MAIN","mass_kg":10,"pose_wxyz":[0.9088443006896891,-0.00588865357439922,0.5404933905319278,0.999931675624046,0,0,-0.011689486031806678],"shape":"box","size_m":[1.2000000476837158,0.800000011920929,0.02500000037252903]};
const palette = {
  red: ['红色', [.92, .12, .08, 1]],
  yellow: ['黄色', [1, .79, .06, 1]],
  green: ['绿色', [.08, .77, .26, 1]],
};

const batch = '把桌面上的三块积木逐个放到蓝色垫子上。'
  + '把第一批中第二块成功放到蓝色垫子上的积木放回它在桌面上的原位。再把刚才归位的那块积木放到蓝色垫子上。';
const redMoves = '先把桌面上的绿色积木放到蓝色垫子上，再把红色积木也放到蓝色垫子上。'
  + '把红色积木移到绿色积木最初在桌面上的原位。';

export const tabletopCases = [
  ['B1', '首批末件归位', batch + '最后把第一批中最后一块成功放到蓝色垫子上的积木放回它在桌面上的原位。'],
  ['B2', '重复搬运的积木归位', batch + '最后把刚刚重新放到蓝色垫子上的那块积木放回它最初在桌面上的原位。'],
  ['L1', '黄块放到红块的初始位置', redMoves + '最后把黄色积木放到红色积木最初在桌面上的原位。'],
  ['L2', '黄块放到红块在垫上的原位', redMoves + '最后把黄色积木放到红色积木上次被抓起前在蓝色垫子上的位置。'],
];

const sites = [[462, -127], [593, -254], [655, -105]];
const size = [.054, .044, .062];
const tableTop = table.pose_wxyz[2] + table.size_m[2] / 2;
const matSize = [.300, .260, .020];

export function tabletopScene(id, layout) {
  const [, title, instruction] = tabletopCases.find(row => row[0] === id);
  const alternate = layout === '02';
  const colors = alternate ? ['yellow', 'green', 'red'] : ['red', 'yellow', 'green'];
  const mat = {id: 'blue_mat', label: '蓝色垫子', shape: 'box', size_m: [...matSize],
    color_rgba: [.045, .23, .85, 1], fixed: true, gravity_enabled: false, mass_kg: .5,
    pose_wxyz: [.535, alternate ? .185 : .105, tableTop + matSize[2] / 2, 1, 0, 0, 0]};
  const objects = [structuredClone(table), mat];
  sites.forEach(([x, y], i) => {
    const color = colors[i];
    const [label, rgba] = palette[color];
    objects.push({id: color + '_block', label: label + '积木', shape: 'box',
      size_m: [...size], color_rgba: [...rgba], fixed: false, gravity_enabled: true, mass_kg: .07,
      pose_wxyz: [x / 1000, y / 1000, tableTop + size[2] / 2 + .002, 1, 0, 0, 0]});
  });
  return {name: '桌面 ' + id + '-' + layout + ' · ' + title, instruction,
    configuration: {schema_version: 1, objects}};
}
