# choose_arm

Qualify one arm whose position workspace contains both the measured source anchor and the fixed front TCP release point. Add the measured pre-grasp object height along base Z and the configured margin to the measured tabletop or container rim Z. Recheck pose feasibility with the measured grasp orientation and attached geometry during plan_place. No common arm means failure. Pose IK and carried path remain numerical planning requirements. When both arms cover both points, choose A for a midpoint on the Link_Base centerline or its positive Y side, and B for a midpoint on the negative Y side. Lock the chosen arm for this transfer. No Decisions or handover.

参数、前提、效果、绑定和结果以同目录 contract.json 为准。失败或结果未确认即结束本次任务。
