# Marvin_M6_RAG100P_description

URDF export of `tianji_rag100_parallel/Marvin_M6_RAG100P.usda`
(`sim_rehearsal.rag100_usd2urdf/v1`).

```
Marvin_M6_RAG100P.urdf          package:// mesh paths (ROS)
Marvin_M6_RAG100P_relpath.urdf  ./ relative mesh paths (PyBullet, yourdfpy, MuJoCo, ...)
meshes/visual/*.obj + *.mtl     render geometry, per link
meshes/collision/*.stl          collision geometry, per link
```

Tianji Web 使用保留原始 `gripL/R_Base.obj` 的派生文件
`gripL/R_Base_no_cable.obj`：仅移除夹爪基座中独立的外置数据线及其附属小连通块。对应基座碰撞
使用覆盖本体的保守 box，不再把该数据线包进碰撞凸包；其余关节、惯量和原始 mesh 不变。

38 links, 37 joints, **16 actuated** (7 per arm + 1 finger joint per gripper),
10 further gripper joints driven by `<mimic>`. Total mass 103.633 kg.

## Verified

* Forward kinematics matches the USD to **0.0027 mm / 0.0007 deg** across all 38 links
  at the zero pose (independent parser: `yourdfpy`).
* Every revolute axis matches the USD joint axis to **0.021 deg** (float32 round-off).
* Joint limits, `effort` and `velocity` are the original values preserved in the USD as
  `urdf:limit:*`; `<dynamics damping>` comes from the PhysX angular drive.
* All 32 convex-hull collision meshes verified convex after export.

## Things to know

* **Closed loops.** The RAG100 is a parallel linkage. URDF is tree-only, so the loops are
  represented exactly the way the USD already does it: a spanning tree plus `<mimic>`
  couplings, with `gripL/R_Joint2_*` pinned fixed. Fingertips are therefore not held
  perfectly parallel by kinematics alone - same as the source asset.
* **One inferred value.** `gripL_Joint3_R` and `gripR_Joint3_R` carry a mimic relationship
  in the USD but no coefficient. Exported as `multiplier="1"`, determined by sweeping the
  stroke: +1 reproduces the left finger's motion exactly (45.83 deg tip drift, identical to
  the left chain), -1 diverges to 137 deg. Change it here if your hardware disagrees.
* **Collision = convex hulls.** These are what PhysX actually simulates
  (`physics:approximation = convexHull`). The four `grip*_Link3_*` bodies are
  `convexDecomposition` in the USD and ship as the full mesh - run your own decomposition
  if your engine needs it.
* **`TCP_Link_L` / `TCP_Link_R`** are massless frames (no `<inertial>`), kept because they
  are the tool centre points the grippers mount to.
* **Root link is `Link_Base`**; the USD `root_joint` (world -> Link_Base fixed) is not
  emitted. Add a `world` link yourself if you need it anchored.
* **Materials are flat colours.** URDF has no PBR, so roughness/metallic/clearcoat and the
  OmniPBR triplanar detail maps are lost. The OBJ/MTL files do keep the per-face material
  split, so the gripper's steel fasteners and pivot pins survive in viewers that read MTL.
* **Cameras are not exported** - URDF has no camera element. `TianjiCamera_1/2/3` and their
  calibration metadata live only in the USD. The camera *mounts* are exported as extra
  `<visual>` geometry on `TCP_Link_*` and `Link_Stand`.

## Reconciled against the real controller config

`CommonConfig/ccs_m6_40.MvKDCfg` (model id 1017) was cross-checked against this export:

* **Kinematics agree.** The config's modified-DH chain (7 joints + a 95 mm flange row) reproduces
  `Base_L -> TCP_Link_L` to **0.004 mm / 0.001 deg** over random joint configurations.
* **Gravity agrees.** The config's per-arm gravity, (0,+9.81,0) left and (0,-9.81,0) right, matches
  world -Z resolved into each arm's base frame exactly.
* **Velocity and effort agree** (180 deg/s; 108 / 66 / 18 N.m).
* **Position limits were WRONG and are now fixed.** Joint1/3/5 on both arms were +/-178.0008 deg
  (inherited from the SolidWorks CAD export) but the real controller allows only **+/-170 deg**.
  Tightened in the USD and re-exported. This is the one place the export deliberately differs from
  the SolidWorks source URDF.
* **Acceleration limits** (450 deg/s^2 on J1-J2, 900 deg/s^2 on J3-J7) have no URDF field and live in
  `config/joint_limits.yaml`.
* **Link masses were deliberately NOT taken from the config.** Its dynamics are DH-lumped and
  experimentally identified (15.00 kg over 7 links) and do not map one-to-one onto the CAD bodies
  (12.44 kg over Base_L..Link7_L). Identified values absorb reflected rotor inertia and friction.
  The CAD values here are verified exact against the SolidWorks URDF; add armature/rotor inertia
  separately if you need dynamics fidelity.
