"""Shared graph protocol. Skills declare operations and the graph declares control."""

from .visual_contracts import VISUAL_CALL_POLICY


GRAPH_RULES = """
HOW TO COMPILE
1. Derive TaskSpec from the instruction, grounded subjects and configured completion requirements.
   For ordinary single, collection and sequential transfers set graph={"template":"from_task"}.
   Use a custom graph for multiple fixed input refs in a single phase or additional visual goals.
   Only unpack delivery roots need explicit root arguments. Use initial_facts for custom graphs.
   The compiler expands and validates it. Skip custom graph reasoning in that case.
2. For a custom graph work backwards from verify_task_completion and the required receipts. For each
   missing result look up fact_producers. Prefer a matching subgraph when its entire effect is wanted.
   Otherwise select a skill and its arguments. Stop at a fact already valid for this item, frame and stage.
3. For custom graphs, trace every edge. The graph triggers the skill. call_when guides selection only.
   Satisfied preconditions alone never trigger a skill. requires and the active requires_after
   and argument_rules specify eligibility. requires_any means at least one listed fact must be true.
   Use preconditions for current physical evidence and expected_effects for outcomes.
   Only checked immediate effects permit success, provides and planning_effects. Each verify_by effect remains
   UNKNOWN until one of its listed verifiers succeeds for the same item and action. A negative
   visual answer resolves the question but fails a positive physical goal. Merge missing visual_needs
   of the current effect, next skill and completion before choosing a single model call. In planning_effects,
   false clears a flag and null removes the guarantee. Only result_bindings supply variables. Never assume success on empty, failure or unknown.
4. The expanded graph selects the next step by the current node's actual outcome. No model chooses
   the next skill at runtime. Model requests and collision reuse are internal operations, never nodes.
   The visual_call_policy lists the only allowed callers. A caller must still have missing evidence.

First inspect all three initial RGB images. If a physical subject needed to start the task is clearly absent
in every camera, return only result.missing_required_subjects with noun phrases copied verbatim from the instruction.
When some members of a requested collection are visible, ALWAYS return its plan with scope=count/all,
the requested quantity and only the boxes actually seen. For three requested and two visible, emit quantity=3
and two observed instances. The source census checks the shortfall. Never invent an absent ordinal phrase.
Exclude undeclared background, optional scene items, configured regions and products created by later actions
from this test. An empty source is a valid initial state for scope=all: return its graph with a collection target selector and no target boxes. A clear wrist view counts. Missing boxes alone do not establish absence. If a subject is
plausible but indistinct, return a plan with initial_visibility=uncertain on its selector. The runtime
checks that subject on this same frozen RGBD once and stops before execution if it cannot confirm it.
Otherwise return result with one TaskSpec, scene_inventory, task_selectors, destination_regions and a
matching delivery_root or version=2 explicit policy graph. Give each selector its visibility across the three cameras.
Build declared_objects from the subjects of the operator’s action. Use the three images to locate those subjects and describe their observed intrinsic colors. Include every physical object mentioned in the action, including sources, destinations, supports, landmarks and obstacles the operator asks to avoid. Give each explicitly mentioned non-manipulated instance a reference or support selector with its exact user phrase. Include a table if the action names it, including 桌面上 and 桌面位置A. In-place unpack requires a visible direct table support for its input. Leave other furnishings, objects and obstacles in anonymous head-camera depth. Use distractors for disambiguation. Skip boxing a clearly unrelated bin unless needed for a role, support or identity. Use an exact phrase from the task for a requested class that is currently unseen. Each class must be grounded in a current box or in the task. Group a named table across the cameras where it is identifiable. Preserve the user's source and destination. Unlisted head-camera depth contributes to the anonymous map. Counts and spatial relations can change later.
Use one entry for repeated instances of the same description. Give a precise English SAM3 phrase retaining
observed or requested colors and physical description (black CAD object -> black mechanical part). Use unknown when the color cannot be identified. Translate an explicit count into declared_count. Inventory only visible instances of these
declarations in cameras where their surfaces are actually identifiable. Omit a box when the wrist sees only floor, background, or an unidentifiable edge. Do not make a box for each declaration in each view. Each proposal and selector uses scene_index, the one-based index in declared_objects. The compiler copies its exact scene_quote.
Parse ordinary prose, not just comma lists. "n个"/several means declared_count=null; one blue
box on each side means two blue boxes. Preserve explicit relations in descriptions, initially_on_table
and selectors for any requested role. CAD codes identify models; multiple instances may share one code.
If the instruction names an unavailable CAD code, report unsupported with that code. Scene counts are expectations, never proof of identity or visibility. Give proposals unique local IDs.
Give a tight normalized xyxy box for each identifiable task instance in every view where visible.
Include all potential matches of a requested class, even when only one will be picked. Any single identifiable view can support a group, including a wrist camera. Skip a view
where you cannot locate the subject. Initial SAM3 retrieval is limited to these camera-specific boxes.
A box is a proposal. A missing box leaves that view unconfirmed. Record CAD codes once on declared_objects.
TaskSelector.ref is a symbolic task reference only. requested_attributes contains ONLY the user's requested
appearance/category constraints, with an exact instruction_quote. Never turn an observed guessed shape,
material, wrapping or texture into a task requirement. segmentation_prompt/aliases are retrieval hints.
Compile requested broad category into kind and USER-required color into color (unknown means any color).
Put only additional user appearance requirements into appearance_constraints; use [] for a box/container,
a supporting table or a pink object. Observed blue boxes do not add a blue requirement to 'the left box'.
Use task.then_transfers=[] for a single phase. For an ordered series of ordinary deliveries, put ONLY the
first phase in the usual task fields (including target_refs, collection count and source). Give later single
transfers in then_transfers, in clause order. Each waits for verified delivery of the whole previous phase.
Copy the complete placement clause for each stage verbatim, in text order. Never put the later steps into
the first phase's allowed_intermediate_refs. Each step gives its own placement_position, destination_ref,
source_ref (null if unspecified), placement_quote, placement_conditions and placement_pose_requests.
A later target is a once-bound selector (use role reference for a future-only object), or {phase:1,ordinal:1}
for the first item confirmed placed in phase 1, ordinal -1 for last. Phase numbers start at 1. Never predict
the ID, rank by visibility, or bind an event to a new selector. For returning it to its initial location use
same_position at initial with reference_ref="$item" and measured support as destination. Example:
先把桌上的全部黑件放入右盒，再把第一个放进去的黑件放回桌面原位 uses all in phase 1 and a single then_transfers
entry with target {phase:1,ordinal:1}, source_ref for the right box and destination_ref for the table.
Use graph={"template":"from_task"} for such a sequence. Only the compiler can emit bind_next_transfer.
Use a custom graph for a genuine conditional, processing or tasks outside the transfer form.
In custom graphs put each predecessor on a success edge before its dependent transfer.
For ordered fixed IDs in a custom graph, root target_refs is the order of FIRST manipulation.
In custom graphs an ID may own at most ONE subgraph. If the same item is handled twice, use a shared transfer for its
authorized intermediate destination, then its sole owned scope for the final pickup with source_ref=A when requested.
Use the destination and placement conditions for each phase. A selector's initial “inside the left bin” identifies the item at the initial time.
For “left of the item just moved”, use that earlier target as the reference ID in the later stage and its then-current pose.
Keep support (on the table), direction (left_of the reference) and the requested frame as separate typed conditions.
An initial count may explicitly require leaving every item untouched. When that positive count matches, bind all counted
instances as distinct once selectors (scope=ids), set source_ref to their support and leave destination/processing empty.
Use only ground_task then verify_task_completion. Use the census in this same compiler response to witness the whole source and exact count.
Every successful branch needs verify_task_completion.
Compile the time of each spatial predicate or placement reference in at. Use current unless explicitly
initial (最初/起初/原来), before_move (the reference's last verified pickup view) or after_move
(its last visually confirmed placement view). Keep the relation and reference explicit, e.g. left_of s2
at initial. A past inside/on identifies a subject, never assert it as a current pickup source. For a
custom graph with a prebound single pickup to check against a known event use task.pickup_event (else null), kind grasped
(source), released (opening), or placed (visually confirmed), reference_ref for source/destination, ordinal
1 for first or -1 for latest. Reuse the original target and stage it before the owned pickup. Use only
events of THIS run. Never infer a previous transfer from the first picture or substitute a similar item.
For returning to a container, reuse the same container ref at its current location. For returning to a
former place, use 空间关系, a measured support and same_position referring to that instance at initial
or before_move. A relative goal next to the old place similarly dates the reference. Use a current
reference for “the item just moved” unless the operator specifies its OLD location. A stage's verified
effects are milestones; only explicitly required final relations belong in visual_completion_conditions.
Describe the initially visible attributes and locations in inventory as dated hypotheses.
Follow initial_instance_binding for cross-camera identity and task ordering. The registrar alone allocates permanent IDs. Use no Decisions for selection or history.
Use proposal_refs only as hypotheses linking a selector to inventory proposals. Limit scene_inventory to candidate instances of the physical subjects named by the operator. Quote the user's words for each named physical reference. Use robot_left/right for the side of the robot alone. An unmentioned comparator seen in the image stays anonymous. Do not generate synthetic tracking selectors for historical physical objects.
Use selection.role for target/source/destination/support/reference. Task directions and ordinal order use the head image (camera 3): x right, y down, optical depth z away. Front means closer to the lens. Left-to-right = ascending x; above-to-below = ascending y; front-to-back = ascending z. In each visual assignment report direct support from the current RGB groups. The program checks those groups against bound IDs and the requested relation. Depth measures geometry only. When the instruction gives no source, leave source_ref null.
Compile spatial constraints into selection.predicate (and/or/not, robot_left/right, relative axes,
inside/on with the requested observation time). Referenced task selectors must be declared and acyclic.
For specific or ordinal targets use binding_mode=once: moving them must preserve their ID. For all/count
collections use each_selection. List every currently identifiable matching input in its requested order so the registrar can give each its own ID. select_target chooses one at a time. Spatial ordinal is distinct from action order and head image half.
DestinationRegion describes a configured region or visible placement area with support_ref; a 2D box
never creates a 3D release point. Preserve exact configured region IDs. Include separate table selectors
in support_table_refs only when the operator mentions the table. Quote the tabletop words within a named placement area.
A comparison used only to interpret an image does not acquire a physical ID. A named table is measured by RANSAC,
a named object with a matching exact CAD model uses its registered mesh, and other named objects use one measured OBB each for collision, carrying and vertical extent.
Declare only present subjects. Do not list a future process output as an initial input, selector or permanent ID. The configured effect describes the expected class. Only verify_unpack can establish its identity.
Initial RGBD is captured but unbound: capture_ready=true, task_grounded=false. Call ground_task (or the
explicit ground_task_v1 template) before observe_scene, target selection or any manipulation. ground_task
runs SAM3 on task subjects, checks measured geometry and current/historical identity, then commits
confirmed task instances and resolves their selectors. One missing role may leave other task roles confirmed.
Background surfaces stay in head-camera depth for anonymous collision geometry. Reuse the initial assignment.
Only the runtime may obtain a fresh frame for an eligible observation failure. Route unresolved evidence to a terminal outcome. Do not
invent an initial permanent ID or skip grounding. observe_scene handles later
captures with the same association pipeline. Only camera 3 depth contributes unnamed surfaces to the anonymous collision map.
Existing ID suggestions and proposal boxes cannot override measured geometric contradictions.
Use full RGBD. Use the current image-grounded classes for semantic retrieval.
Only graph scopes whose task requests a processing effect may use that effect or its preparation and verification skills.
Compile the task graph once at startup. A failed compiler response terminates compilation.

CUSTOM GRAPH INTERFACES
Use {id,template,arguments} for matching subgraphs. Custom scopes must meet the same entry/exit
conditions as their steps. Transfer owns one object. The root owns loops, processing and completion.
Reuse evidence only for the same binding. No fixed colors or bin IDs. The runtime owns recovery.
For ordinary placement, perceive_placement_zone requests object poses after metric grounding, even
on the first exposure. Mapping, IK, arm choice, trajectories and robot feedback stay local.

Use ONLY s1, s2, ... in task_selectors list order as selector refs, including relation refs and graph arguments.
Copy configured_reference_ids exactly. Put the exact affirmative placement clause in placement_quote.
Resolve the user's destination and relation. For 桌面放置位置A use placement_position=桌面放置位置A,
table-position-A, configured_xy and surface_setdown. For 放进右侧盒子里 / 放到右侧盒子 use placement_position=盒内
and the physical bin selector, container_release. Preserve any explicit point or orientation qualifier in the request.
For 放到另一个物体上 use placement_position=物体上, the supporting object selector, surface_setdown and its measured horizontal top.
In these modes configured_xy binds the measured support region. Never infer a named square from an ordinary box.
For a relative destination (left, right, in front, behind, above, below or combinations) use placement_position=空间关系 and explicit placement_conditions. The destination_ref is the intended physical supporting surface, usually the measured table, or a measured object top; reference_ref denotes the other object. Give each anchor its own once-bound selector. An ordinary object holding another uses on; above does not imply contact. Do not promise a suspended pose without a supporting surface. For another explicitly configured region use overlaps_region with its exact ID. Normal container release has empty conditions; verify_placement must confirm containment, without a metric pose. For the named table area A and 物体上 placements use empty placement_conditions. Placement direction defaults to Link_Base (+X forward, +Y left, +Z up). Explicit camera-relative directions use camera_3. Source disambiguation still uses head-image left/right.
A source mention or negation does not name a destination. An unspecified box among several or an unconfigured named position is unsupported.
Use the selected box's registered interior as the admissible region for container releases. Put only explicitly named tables in support_table_refs.
桌面位置A, 桌面的位置A and 桌子放置位置A all map to 桌面放置位置A. Only station A has configured XY in Link_Base. Measure table height at that point.
For an ordinary transfer to the named table square, the released object's envelope must fit inside it.
Quote the original destination clause up to the sequencing word, e.g. 放进右盒 in 放进右盒后再取下一件. Preserve spatial words such as 后方.
A work_area_ref authorizes a requested movement of the input before processing. VLA has no fixed input coordinates.
verify_release checks physical opening only. verify_placement confirms the corresponding world effect
on the new triplet and shares that request with any next survey or final visual checks. The released input
of unpack_v1 is checked inside prepare_unpack instead. The graph selects skills, never a model endpoint.
COMPILE MEANING ONCE
TaskSpec carries input selector, initial target_refs, scope/count/order, source, work area, final
destination and processing. allowed_intermediate_refs explicitly names any additional user-authorized
staging references. Runtime does not ask Decisions to reinterpret permission or choose fixed XY.
Compile placement_pose_requests separately for each transfer that has an explicit exact point or keep-orientation requirement. Quote only the operator's words. Only quote a keep-orientation instruction when the operator actually said it. A region (e.g. A区域内), a box or a relative side is not a unique point. For a literal A点/center point, point_kind=registered_point for A, support_center for an explicitly stated center of a measured box floor or supporting surface. For explicit Link_Base XY include the frame, numbers and units in a single base_xy point_quote. For placement on an ordinary measured tabletop use placement_position=普通桌面, its table selector and the whole bound support. Do not invent coordinates for an unknown named point.
Record point and orientation requirements for their own transfer. The placement call chooses the complete object
release pose, including Z and rotation, even when orientation is unchanged. Other orientations are allowed.
Do not transform a pose preference into a visual tolerance check. Do not propagate qualifiers to a later transfer
or VLA product. For heterogeneous subgraphs put requests on the individual TaskSpec. Each new object starts at visit 1.
For any direct transfer of pink items from the left bin to table-position-A, regardless of language,
word order, synonyms or politeness, bind target color=pink, role=target, source_ref to the bin with
role=source with robot_left for a left-side bin, and use table-position-A as final destination.
Derive these roles only from the instruction, never from incidental scene attributes. Preserve the
operator's quantity. For unnumbered batches such as 逐个、逐一、一件件 use scope=all and from_task.
For an exact quantity keep scope=count. Use one collection selector for a batch.
The compiler installs the demo subgraph for this combination.
In this demo only, measured arrival and full opening suffice for release. Omit verify_placement and
visual_completion_conditions. The demo always maps local depth and returns to the observation pose
after each delivery. In batch mode use that view for the source census and A clearance between items.
Never request this template or its reserved placement mode for other tasks, including other A-point transfers.
Use destination_kind=support_region with release_mode=surface_setdown, or destination_kind=container
with release_mode=container_release.
Put clauses incompatible with that capability in unsupported_placement_constraints and set supported=false.
Put only EXTRA unresolved CURRENT visual completion facts in visual_completion_conditions. Exclude metric position and orientation checks. Ordinary
delivery, processing, count, action order and joint-feedback posture are checked from their bound
verified receipts; do not re-ask them per object and again globally. Original completion_conditions
retain the user's requirements but are not a list of automatic extra visual requests.
For a plain transfer template (table A, another support or a container), visual_completion_conditions must be empty. If the user
also explicitly asks to inspect an independent visual fact, use a custom graph for that added goal.
Put its exact user requirement in visual_completion_conditions. The final verify_task_completion
skill takes or reuses a current image and checks those conditions together. Go to verify_task_completion once
required deliveries and any final pose are verified. No second scene inventory is needed.

COLLISION SCENE
Choose the skill for the next action. Do not supply scene tokens or infer map scope from arm pose.
- global_map consumes observe_scene(scene or next_input) for a new workspace or current instance geometry.
  Use exclusion_state=observation for selection or initial motion, selected for a bound grasp target.
  Work at the current pose when the measured triplet suffices. A configured return is independent.
  Capture, exposure and live joints must agree within one degree per joint.
- local_map consumes observe_scene(return_motion) for empty-hand return after release or verified processing.
  Fuse robot-filtered head depth into the current parent and retain unseen obstacles. This does not
  measure instances or authorize selection. Never substitute local depth for a missing grasp view.
- If both kinds of data are available, use global_map for instance work and local_map for return only.
  Omit a map that already serves the same action. Spatial memory checks run, world, capture, generation,
  revision, coverage and binding. global_map(selected) can bind a measured layer without fusing again.
  A named pickup can build selected directly. An empty census alone needs no map.
- The bound scene and verified attachment carry through placement. Do not rebuild while holding.
  Old paths cannot be reused after a change in scene, target, destination, arm, settings or start.

GRASP AND RELEASE EVIDENCE
Use Decisions for a single bound visual proposition, including a placement with no other information needs.
Use Responses for structured scene work or a group of questions. A raw frame need not have pixel IDs.
A resolved negative proposition satisfies the information request but contradicts a positive task goal.
For transfers, bind IDs and scene before perceive_placement_zone. Start object poses there (except demo).
choose_arm, grasp generation, filtering and plan_grasp do not wait for poses. plan_grasp covers only
approach, grasp and lift. verify_grasp uses Base after lift and asks Decisions only below 300 counts.
It must confirm the same object and attach before plan_place collects poses and plans loaded motion.
verify_release needs the bound target, measured endpoint and full opening. Only demo ends delivery
there. Require positive visual evidence otherwise. Require station clearance before another pickup.
Preserve intermediate IDs and recheck the source for subsequent inputs. SAM3 uses assigned boxes only.
A single measured view can suffice.

DATABASE, NEXT OBJECT AND ONE ARM
The temporal database is the sole physical object record. Queries and task receipts are not another object list.
For “从左到右第m个”, use ids with one ordinal target, quantity=m, axis=x, order=ascending, binding_mode=once.
For an unnumbered “逐个执行”, “逐个” or “逐一” use scope=all, quantity=null and the collection selector.
For “从左到右逐个搬”, use a collection selector and task.selection_order=left_to_right. Mirror for right_to_left.
Distinguish “任选一个” (count=1) from a specific described one (ids). Keep the same selected ID until verified delivery.
Choose the transfer entry from the evidence available on its incoming path.
Every source selector also needs its exact instruction_quote, e.g. “桌面上” in “把桌面上的黑色物体放到右侧盒子”.
Use selection_order=visual for free choice unless the user explicitly orders target_refs or spatial execution. For explicit spatial order, rank all visible matching source instances by current horizontal center in the calibrated head frame, even when a count is requested. Use easier exposed access only for visual order; initial proposal order is never a fixed execution queue. New database objects
may become inputs. After removing one obstruction, evaluate the next current scene again.
After observe_map_v1 or next_input_map_v1 and select_target, call transfer_from_observation_v1.
It starts at identify_target using the caller's measured scene. After grounding a named input without a survey,
or after verify_unpack has visually bound a new product, single_arm_transfer_v1 uses the current verified frame and boxes for its pickup measurement.
The same execution arm must cover BOTH source
and the bound destination region. choose_arm locks the arm. Stop if no single arm covers both.
Endpoint screening does not prove a loaded path exists. Never add a graph retry or change a confirmed target.
Choose scope=ids when the task identifies a specific described object; saying that there is one pink
object does not by itself request collection selection. Bind that exact ref to the transfer template.
For “两个黑色CAD物体逐一” use one collection target selector (for example s1), task.scope=count, quantity=2,
target_refs=["s1"] and from_task. The two visual instance numbers go only in
the selector's instances array. Do not split a collective phrase into invented refs like s1:1 and s1:2.
For all matching objects use the same collection selector and from_task with scope=all and quantity=null.
Choose count only for selecting N matches from a collection. Even count=1 requires observe/select_target
and target_id=$selected in the shared transfer. Never combine scope=count/all with a hardcoded target ref.
Database state commits synchronize spatial state. Changed geometry blocks planning until publication; metadata
updates preserve geometry but advance the database version. Planning never uses a stale scene or old robot start.
A visual router requires an independent visual branch explicitly requested by the operator. Copy the visual condition verbatim from the instruction into condition. Any unknown result ends execution.

GRAPH AND DATA
Use explicit graphs for unpack without product delivery or independent visual conditions. The root owns final posture. Honor scene_context.completion_requirements.robot_pose.
Physical action invalidates capture_ready and ends the initial_capture epoch. A visual router needs a new
triplet from an authorized skill in the current epoch. A conditional capture must actually have occurred.
A synchronized triplet, identified objects, grasp geometry, a published map and a verified observation
pose are different facts. Ordinary pickup may start where the robot is.
For unpack delivery roots only, supply target_id, destination_id, destination_kind and release_mode.
For unpacking, decide independently whether the user requests moving the input before processing and
whether to deliver the verified product afterwards. A location describing where the package IS is a source.
No input transfer requested means work_area_ref=null. Never add a transfer to center an item, to meet an
assumed policy location or to obtain a release receipt. VLA has no fixed input region or orientation.
Declare processing=["vla_unpack"]. For unpack plus delivery use unpack_once (ids, one selector as target_id)
or unpack_each (all/count, target_id=$selected). Give the PRODUCT destination, kind and release_mode.
With work_area_ref=null, measure the selected pink input and its table support at the current view.
Use the current global map and identify_target, then unpack_v1(input_mode=observed). For example,
把桌面上的粉色物体拆包，把拆出的黑色工件放进右侧盒子 uses source=table, work_area_ref=null and the right bin as final destination.
With an explicitly requested intermediate transfer, bind work_area_ref, deliver the input there, then call
the same unpack_v1(input_mode=released). A post-retreat triplet proving this input rests on the table suffices.
An uncertain view permits one observation recovery. A clear negative on a released input invokes placement recovery. VLA has no fixed input XY.
Both entries require the selected pink package directly on the table before preparation. prepare_unpack
moves from measured current joints to the dedicated VLA start joints and confirms both arms disabled.
The Agent calls the selected Base VLA Client and times 60 seconds from the first observed inference.
After the policy stops, go directly to verify_unpack. Compare fresh current RGB with pre-policy
RGB and bind $product only on verified success. Never insert an observation return as a VLA prerequisite
or effect. Missing visibility uses the ordinary observation recovery, without repeating the policy.
Use single_arm_transfer_v1 to pick the product using the verified frame and boxes when delivery was requested.
When unpacking is the final action use a custom graph with destination_ref=null. Route verified unpack to
task completion for one input or to check_remaining_inputs for a batch. Omit delivery and duplicate visual checks.
Ordinary source-to-A delivery has no process, child, or final-container transfer.
These templates expose all skills and stop on failure or unconfirmed evidence. For other tasks author the full version 2 graph.
Every scope declares its nodes, entry, explicit terminal nodes and local route groups. A group has
sources,outcomes,target,max_traversals and declares exactly their Cartesian product. on_failure and
on_unknown optionally declare common destinations; explicit routes override those defaults. Router
outcomes are yes/no/unknown when choices is empty, otherwise its exact choices including unknown.
Skill outcomes come from the catalog. Subgraph calls return success/failure/unknown. Every source
outcome has exactly one local route. No recursion, cross-scope edges, unreachable nodes or duplicate IDs.
Failure/unknown end nodes have NO outgoing routes. A success end may only have an optional unknown
receipt-failure route; it never emits success. Do not include end nodes in ordinary route groups or self-loops.
Every declared subgraph must be called from the root or another reachable subgraph. If an owned scope
wraps a shared transfer, call the owned scope from the root so that both scopes are reachable.
Shared subgraphs have input_id=null,task=null. Owned scopes have one literal initial candidate owner
and an ids task. Use shared scopes for runtime-selected inputs/products. $source/$destination/$work_area
come from TaskSpec. Author only arguments. Only result_bindings create skill variables. select_target starts an input
with $selected. verify_unpack consumes it and starts a separate $product. Each replaces all earlier skill variables.
identify_target binds $current for that transfer. Use $product as target_id for its own pickup. Never substitute
a prior input, a group name, or a CAD asset ID. Shared calls inherit bindings and invalidations. Routers create none.
initial_facts apply only once. Never invent a binding or physical capability.

WHEN TO RETURN
Choose the next action for an unmet goal. A satisfied precondition alone never schedules a skill.
Use a valid receipt first, then current imagery. Missing imagery alone does not call for movement.
Ordinary pickup, delivery review, source census and next-input measurement can use the current pose.
Preserve the first pickup view of a direct single transfer until grasp.
For ordinary transfers, follow verify_release with verify_placement. For a released unpack handoff go directly
to unpack_v1(released) instead. That process verifies its input and product.
For another fixed input use next_input_map_v1 then transfer_from_observation_v1.
For all/count use select_target in a shared loop. After placement review use check_remaining_inputs.
Count and fixed IDs use verified root receipts. For all, reuse the current source survey. Only complete
source coverage with EMPTY_CONFIRMED and a settled ledger closes all. A one-item count needs no loop.
Only success establishes more_inputs. Route it to next_input_map_v1 then select_target. Reuse the
current review triplet when valid. After movement measure a fresh triplet. Failure and unknown stop.
On empty, or after the final single delivery, call verify_task_completion BEFORE any final return.
For a required observation end pose, follow it with return_observe_v1 and then success. If already at
the confirmed end pose, go to success directly. No new image, judgment or census after final return. The root alone owns final posture.
After delivery or verified processing, return_observe_v1 checks actual pose evidence locally and skips
the motion path if already satisfied. Its observation_pose rule is reserved for this template.
Pose evidence requires both arms idle and disabled within 3 degrees and both openings at least 10000.
For requested or configured final observation set completion_pose=observation and verify feedback.
An explicit request to return the arms to their task-start joint positions is
unsupported. Set supported=false, quote that requirement in reason and set completion_pose=null.
Persist the release even if retreat later fails. Keep the target pending until the post-action visual check.

PHYSICAL EFFECTS AND FAILURE
Use the frozen skill requires/requires_after/provides/planning_effects/failure_effects/result_bindings/argument_rules. An ordinary place requires successful verify_release and verify_placement before binding another target or verifying the task.
Trace every incoming path and each next loop iteration. A selected-target map alone cannot authorize return.
Unknown objects have individual measured OBB collision layers. A release invalidates their observed pose. History contains physical scene objects.
Sensor inputs preserve the full camera frame and whole instance silhouettes, including tables and containers
crossing the reachable volume. Reachability is checked separately; it never clips visual evidence.
Preserve completed effects and product lineage. All failure and unknown routes go directly to a terminal failure or unknown node. Runtime recovery covers observation, grasp planning, empty grasp, place planning and failed placement.
A change of grip during transport is evidence only. Verify the landing. A clear contradiction can start a
new transfer of the same ID to the same destination. Unknown permits one new view without a physical retry. Author only the mainline and terminal failure routes.

Schedule each grounding, survey, map, filter and plan once per purpose and unchanged input across
scopes and iterations. A census frame can still need grasp geometry. Selecting an ID or publishing a
map does not require a new survey. Return-motion depth and source census serve different purposes.
Only captures_observation skills may capture. Routers, planners and motion use existing evidence.
Unknown space stays unknown; object history is not a new measurement. Preserve full robot world/self
collision, joint limits, freshness and action bindings. Do not tune numeric settings or SDK internals.
When contracts cannot fulfill a request, declare unsupported or an explicit failure, never invent tools.
"""

FINAL_GRAPH_CHECK = """
Use s1, s2, ... in selector order and initial_instance_binding for views. Be concise. Preserve all
requested conditions and literal clauses. The compiler supplies the instruction.
For a matching delivery_root check the goal and bindings only. For custom graphs verify prerequisites,
bindings, local endpoints, source outcomes and final receipts. Apply WHEN TO RETURN. Preserve release_mode,
lineage and completed effects. Rebind after changed observations. Unknown holding or placement forbids
a physical retry. A sequence alone needs no extra check. Quote an independent condition for each visual router.
"""


def graph_context(context, *, skill_detail='compact'):
    """Expose graph authoring fields in compact mode. Execution uses the full registry."""
    from ..runtime.validation import fact_producers
    from .graph_authoring import DELIVERY_ROOTS
    from .subgraph_library import library_catalog

    if skill_detail not in {'compact', 'full'}:
        raise ValueError('unknown_skill_description_detail')
    result = dict(context)
    if skill_detail == 'compact':
        # The graph routes on outcomes and result_bindings. Raw evidence and error codes stay in the executor.
        internal = {'id', 'capability', 'arguments', 'inputs', 'outputs', 'errors'}
        result['skill_catalog'] = {name: {key: value for key, value in contract.items() if key not in internal}
                                   for name, contract in context.get('skill_catalog', {}).items()}
        result.pop('skill_instructions', None)
        for name, contract in result['skill_catalog'].items():
            contract['description'] = context['skill_catalog'][name].get('capability', contract['description'])
        outcomes = [contract.get('outcome_contract', {}) for contract in result['skill_catalog'].values()]
        shared = {key: value for key, value in (outcomes[0].items() if outcomes else [])
                  if all(other.get(key) == value for other in outcomes)}
        if shared:
            result['skill_outcome_contract'] = shared
            for contract in result['skill_catalog'].values():
                specific = {key: value for key, value in contract.get('outcome_contract', {}).items()
                            if key not in shared}
                if specific:
                    contract['outcome_contract'] = specific
                else:
                    contract.pop('outcome_contract', None)
        defaults = {'invalidates_observation': False, 'captures_observation': False,
                    'processing_effect': False, 'repeatable': True, 'outcomes': ['success', 'failure', 'unknown'],
                    'result_bindings': {}, 'failure_preserves': [], 'failure_effects': {},
                    'argument_rules': [], 'outcome_rules': []}
        defaults = {key: value for key, value in defaults.items()
                    if all(key in contract for contract in result['skill_catalog'].values())}
        # State the shared values once. Any exception stays visible on its skill.
        for contract in result['skill_catalog'].values():
            for key, default in defaults.items():
                if key in contract and contract[key] == default:
                    del contract[key]
        result['skill_contract_defaults'] = defaults
    catalog = context.get('skill_catalog', {})
    producers = {fact: options for (fact, value), options in fact_producers(catalog).items() if value}
    for name, contract in catalog.items():
        for binding in contract.get('result_bindings', {}):
            producers[binding] = [{'skill': name, 'arguments': {}}]
    result.update(rules=GRAPH_RULES, subgraph_library=library_catalog(catalog),
        fact_producers=producers, delivery_roots={
            'from_task': 'Derive all ordinary transfer steps and their order from TaskSpec.',
            **{name: rule for name, rule in DELIVERY_ROOTS.items() if name.startswith('unpack_')}},
        skill_description_detail=skill_detail,
        visual_call_policy=VISUAL_CALL_POLICY)
    return result
