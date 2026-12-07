"""Shared graph protocol. Skills declare operations and the graph declares control."""

GRAPH_RULES = """
First inspect all three initial RGB images. If a physical subject needed to start the task is clearly absent
in every camera, return only result.missing_required_subjects with the exact missing noun phrases.
Exclude undeclared background, optional scene items, configured regions and products created by later actions
from this test. An empty source is a valid initial state for scope=all: return its graph with a collection target selector and no target boxes. A clear wrist view counts. Missing boxes alone do not establish absence. If a subject is
plausible but indistinct, return a plan with initial_visibility=uncertain on its selector. The runtime
checks that subject on this same frozen RGBD once and stops before execution if it cannot confirm it.
Otherwise return result with one TaskSpec, scene_inventory, task_selectors, destination_regions and a
version=2 explicit policy graph. Give each selector its visibility across the three cameras.
Build declared_objects from the subjects of the operator’s action. Use the three images to locate those subjects and describe their observed intrinsic colors. Include every physical object mentioned in the action, including sources, destinations, supports, landmarks and obstacles the operator asks to avoid. Give each explicitly mentioned non-manipulated instance a reference or support selector with its exact user phrase. Only include a table when the action names it, including 桌面上 and 桌面位置A. Leave other furnishings, objects and obstacles in anonymous head-camera depth. A visible distractor of the same class may help distinguish the requested instance; give only the requested instance its role. Use an exact phrase from the task for a requested class that is currently unseen. Each class must be grounded in a current box or in the task. Ground tables in camera 3. Preserve the user's source and destination. Unlisted head-camera depth contributes to the anonymous map. Counts and spatial relations can change later.
Use one entry for repeated instances of the same description. Give a precise English SAM3 phrase retaining
observed or requested colors and physical description (black CAD object -> black mechanical part). Use unknown when the color cannot be identified. Translate an explicit count into declared_count. Inventory only visible instances of these
declarations in cameras where their surfaces are actually identifiable. Omit a box when the wrist sees only floor, background, or an unidentifiable edge. Do not make a box for each declaration in each view. Each proposal and selector uses scene_index, the one-based index in declared_objects. The compiler copies its exact scene_quote.
Parse ordinary prose, not just comma lists. "n个"/several means declared_count=null; one blue
box on each side means two blue boxes. Preserve explicit relations in descriptions, initially_on_table
and selectors for any requested role. CAD codes identify models; multiple instances may share one code.
If the instruction names an unavailable CAD code, report unsupported with that code. Scene counts are expectations, never proof of identity or visibility. Give proposals unique local IDs.
Give a tight normalized xyxy box for every identifiable instance of a declared class in each camera
where that instance is visible, including all separately visible instances of the same class. For every
kind=table declaration only camera 3 (head) may have inventory boxes. Omit all table/tabletop proposals
from wrist cameras 1 and 2, even if clearly visible. Items on a table and bins may use every camera. Skip a view
where you cannot locate the subject. Initial SAM3 retrieval is limited to these camera-specific boxes.
A box is a proposal. A missing box leaves that view unconfirmed. Record CAD codes once on declared_objects.
TaskSelector.ref is a symbolic task reference only. requested_attributes contains ONLY the user's requested
appearance/category constraints, with an exact instruction_quote. Never turn an observed guessed shape,
material, wrapping or texture into a task requirement. segmentation_prompt/aliases are retrieval hints.
Compile requested broad category into kind and USER-required color into color (unknown means any color).
Put only additional user appearance requirements into appearance_constraints; use [] for a box/container,
a supporting table or a pink object. Observed blue boxes do not add a blue requirement to 'the left box'.
Compile action time explicitly. Put each requested predecessor on a success edge before its dependent transfer.
For ordered fixed IDs, root target_refs is the order of FIRST manipulation; reuse the original selector on every later manipulation.
An ID may own at most ONE subgraph. If the same item is handled twice, use a shared transfer for its
authorized intermediate destination, then its sole owned scope for the final pickup with source_ref=A when requested.
Use the destination and placement conditions for each phase. A selector's initial “inside the left bin” identifies the item at the initial time.
For “left of the item just moved”, use that earlier target as the reference ID in the later stage and its then-current pose.
Keep support (on the table), direction (left_of the reference) and the requested frame as separate typed conditions.
An initial count may explicitly require leaving every item untouched. When that positive count matches, bind all counted
instances as distinct once selectors (scope=ids), set source_ref to their support and leave destination/processing empty.
Use only ground_task then verify_task_completion. Its independent initial census must witness the whole source and exact count.
Every successful branch needs verify_task_completion.
Use current relative predicates for present positions. For an explicitly historical relation use op=history
and preserve the user's time and named reference in its value. History takes only its value; do not nest
left_of under history. Combine it with a present condition using and. Use initial measurements for the original layout.
Describe the initially visible attributes and locations in inventory as dated hypotheses.
Follow initial_instance_binding for cross-camera identity and task ordering. The registrar alone allocates permanent IDs. Use no Decisions for selection or history.
Use proposal_refs only as hypotheses linking a selector to inventory proposals. Limit scene_inventory to candidate instances of the physical subjects named by the operator. Quote the user's words for each named physical reference. Use robot_left/right for the side of the robot alone. An unmentioned comparator seen in the image stays anonymous. Do not generate synthetic tracking selectors for historical physical objects.
Use selection.role for target/source/destination/support/reference. Task directions and ordinal order use the head image (camera 3): x right, y down, optical depth z away. Front means closer to the lens. Left-to-right = ascending x; above-to-below = ascending y; front-to-back = ascending z. The program verifies requested on/inside relations on current registered geometry. When the instruction gives no source, leave source_ref null.
Compile spatial constraints into selection.predicate (and/or/not, robot_left/right, relative axes,
inside/on, explicitly requested dated history). Referenced task selectors must be declared and acyclic.
For specific or ordinal targets use binding_mode=once: moving them must preserve their ID. For all/count
collections use each_selection. List every currently identifiable matching input in its requested order so the registrar can give each its own ID. select_target chooses one at a time. Spatial ordinal is distinct from action order and head image half.
DestinationRegion describes a configured region or visible placement area with support_ref; a 2D box
never creates a 3D release point. Preserve exact configured region IDs. Include separate table selectors
in support_table_refs only when the operator mentions the table. Quote the tabletop words within a named placement area.
A comparison used only to interpret an image does not acquire a physical ID. A named table is measured by RANSAC,
a named object with a matching exact CAD model uses its registered mesh, and other named objects use measured OBBs.
Only propose physical objects expected now. Future processed products are registered by verify_unpack.
Initial RGBD is captured but unbound: capture_ready=true, task_grounded=false. Call ground_task (or the
explicit ground_task_v1 template) before observe_scene, target selection or any manipulation. ground_task
runs SAM3 on task subjects, checks measured geometry and current/historical identity, then commits
confirmed task instances and resolves their selectors. One missing role may leave other task roles confirmed.
Background surfaces stay in head-camera depth for anonymous collision geometry. It never
captures or moves. End unknown if the initial exposure cannot establish the required binding. Do not
invent an initial permanent ID or skip grounding. observe_scene handles later
captures with the same association pipeline. Only camera 3 depth contributes unnamed surfaces to the anonymous collision map.
Existing ID suggestions and proposal boxes cannot override measured geometric contradictions.
Use full RGBD. Use the current image-grounded classes for semantic retrieval.
Only graph scopes whose task requests a processing effect may use that effect or its preparation and verification skills.
Compile the task graph once at startup. A failed compiler response terminates compilation.

PLAN INTERFACES FIRST
Reuse subgraph_library when its inputs and exits fit. Declare {id,template,arguments} instead of
regenerating the reviewed body. Templates expand into visible ordinary nodes and bounded edges before
full validation. Custom shared subgraphs remain available for new tasks. Transfer handles one object;
batch loops, processing and final completion belong in the task graph. No fixed colors or box IDs.
Use ONLY s1, s2, ... in task_selectors list order as selector refs, including relation refs and graph arguments.
Copy configured_reference_ids exactly. Put the exact affirmative placement clause in placement_quote.
Resolve the user's destination and relation. For 桌面放置位置A use placement_position=桌面放置位置A,
table-position-A, configured_xy and surface_setdown. For 放进右侧盒子里 / 放到右侧盒子 use placement_position=盒内
and the physical bin selector, container_release. Require only containment anywhere inside that box.
For 放到另一个物体上 use placement_position=物体上, the supporting object selector, surface_setdown and its measured horizontal top.
In these two modes configured_xy uses the measured support centre. Never infer a named square from an ordinary box.
For a relative destination (left, right, in front, behind, above, below or combinations) use placement_position=空间关系 and explicit placement_conditions. The destination_ref is the intended physical supporting surface, usually the measured table, or a measured object top; reference_ref denotes the other object. Give each anchor its own once-bound selector. An ordinary object holding another uses on; above does not imply contact. Do not promise a suspended pose without a supporting surface. For another explicitly configured region use overlaps_region with its exact ID. Normal container release has empty conditions; visually verifying where an item lands inside a box is unnecessary. For the named table area A and 物体上 placements use empty placement_conditions. Placement direction defaults to Link_Base (+X forward, +Y left, +Z up). Explicit camera-relative directions use camera_3. Source disambiguation still uses head-image left/right.
A source mention or negation does not name a destination. An unspecified box among several or an unconfigured named position is unsupported.
Use the selected box's registered inner floor centre for all container releases. Put only explicitly named tables in support_table_refs.
桌面位置A, 桌面的位置A and 桌子放置位置A all map to 桌面放置位置A. Table XY is fixed in Link_Base.
The named square is on the table. A target touching or straddling the table square's edge qualifies. Preserve the original placement_quote.
The VLA work_area_ref is independent of final delivery. For 盒内, record delivery on measured full opening at the bound box release pose. Verify retreat and its gripper feedback independently. The landing pose remains unmeasured even if all cameras are occluded.
For 物体上 and 桌面放置位置A require a fresh identified RGBD landing measurement.
COMPILE MEANING ONCE
TaskSpec carries input selector, initial target_refs, scope/count/order, source, work area, final
destination and processing. allowed_intermediate_refs explicitly names any additional user-authorized
staging references. Runtime does not ask Decisions to reinterpret permission or choose fixed XY.
Use the operator-configured XY for the front fingertip TCP and the orientation bound to its release mode.
Release TCP Z equals the measured tabletop or container rim Z plus the measured pre-grasp object height along base Z plus the configured margin (default 20 mm).
The bound object and gripper geometry are checked for collisions at that point and along the path.
Use destination_kind=support_region with release_mode=surface_setdown, or destination_kind=container
with release_mode=container_release. Gentle placement on a container floor is unsupported.
Put clauses incompatible with that capability in unsupported_placement_constraints and set supported=false.
Put only EXTRA unresolved CURRENT visual completion facts in visual_completion_conditions. Ordinary
delivery, processing, count, action order and joint-feedback posture are checked from their bound
verified receipts; do not re-ask them per object and again globally. Original completion_conditions
retain the user's requirements but are not a list of automatic extra visual requests.
For a plain container transfer template, visual_completion_conditions must be empty. If the user
also explicitly asks to inspect an independent visual fact, use a custom graph for that added goal.
Put its exact user requirement in visual_completion_conditions. The final verify_task_completion
skill takes or reuses a current image and checks those conditions together. Go directly from
the verified return to verify_task_completion; a second scene inventory is unnecessary.

COLLISION SCENE
On both hardware and simulation, the initial global map uses the measured joints of both arms at capture.
Check the joints at all three exposures and at publication against that capture. For a subsequent input, build
a new global map on the fresh triplet at the configured dual-arm observation pose. Before that return,
patch changed collision layers locally from the release triplet. Keep the same motion prerequisites.

GRASP AND RELEASE EVIDENCE
In ordinary transfers, Decisions is used only for the closed-gripper wrist check below.
The grasp approach follows the tool Z axis. Lift follows world +Z.
Place starts vertically above the release pose, descends along world Z and retracts along world +Z.
After close-and-lift, verify_grasp reads the executing gripper's Base counts. Above 10000 means empty.
From 300 through 10000 inclusive means held. Below 300, ask Decisions once on that arm's current wrist image.
Only a confirmed grasp inherits the ID bound to the action.
Surface setdown preserves the measured grasp rotation at release. For every container, the task settings bind
the TCP +Z pitch from Link_Base +X toward -Z (0 to 90 degrees, default 45). TCP +X points along Link_Base -Y for arm A and +Y for arm B.
Record a conflicting explicit orientation in unsupported_placement_constraints.
verify_release verifies opening from fresh Base counts for this action and arm. The task ledger separately
accepts a container delivery from a measured full opening at the bound container TCP and retires that item.
For all other destinations, verify_placement is an independent skill after release. It observes the identified original target,
checks all compiled relations and only then settles the item. For a marked area, the post-release
Responses grouping call reports overlap for that same identified group and an observing camera.
Depth independently measures support and directions. Never infer landing from a successful release.
At initialization compile the graph once on the synchronized triplet. Follow initial_instance_binding to supply boxes and roles. After startup the graph is fixed. Later calls measure only the facts requested at its existing nodes.
SAM3 segments inside those boxes. Only independently measured views contribute points. A valid singleton is enough.
On an all-input batch check_remaining_inputs obtains a new frame after return. Its source coverage and ranking are reused by observe_scene.
Only complete source coverage with EMPTY_CONFIRMED closes an unbounded batch. For ids/count, check the ledger.
A return-motion map can use the release exposure or retained map. Only a post-lift count below 300 requires the executing wrist for grasp acceptance.

DATABASE, NEXT OBJECT AND ONE ARM
The temporal database is the sole physical object record. Queries and task receipts are not another object list.
For “从左到右第m个”, use ids with one ordinal target, quantity=m, axis=x, order=ascending, binding_mode=once.
For “从左到右逐个搬”, use a collection selector and task.selection_order=left_to_right. Mirror for right_to_left.
Distinguish “任选一个” (count=1) from a specific described one (ids). Keep the same selected ID until verified delivery.
For routine transfers bind single_arm_transfer_v1.
Every source selector also needs its exact instruction_quote, e.g. “桌面上” in “把桌面上的黑色物体放到右侧盒子”.
Use selection_order=visual for free choice unless the user explicitly orders target_refs or spatial execution. select_target uses the current Responses ranking for easier exposed access; initial proposal order is never a fixed execution queue. New database objects
may become inputs. After removing one obstruction, evaluate the next current scene again.
Prefer single_arm_transfer_v1 for one object and one destination. Its entry explicitly runs observe_scene
with reuse_current, establishing observed and grasp_view_ready before identify_target. It can be called
from the empty-hand bootstrap state. A separate initial observe/map call is needed only when another
preceding skill needs those facts, such as select_target for a collection task. The same execution arm must cover BOTH source
and fixed release TCP XYZ. choose_arm qualifies and locks it; no common arm means stop, with no handover.
Plan and execute the grasp once. A failed or uncertain skill terminates the task.
Choose scope=ids when the task identifies a specific described object; saying that there is one pink
object does not by itself request collection selection. Bind that exact ref to the transfer template.
Choose count only for selecting N matches from a collection. Even count=1 requires observe/select_target
and target_id=$selected in the shared transfer. Never combine scope=count/all with a hardcoded target ref.
Database state commits synchronize spatial state. Changed geometry blocks planning until publication; metadata
updates preserve geometry but advance the database version. Planning never uses a stale scene or old robot start.
A visual router requires an independent visual branch explicitly requested by the operator. Copy the visual condition verbatim from the instruction into condition. Any unknown result ends execution.

GRAPH AND DATA
For an ordinary pick-and-place returning to observation, select a compact root in the graph field.
transfer_once (scope ids, exactly one named input): ground_task -> single_arm_transfer_v1 -> return_observe_v1 -> verify_task_completion.
transfer_each (scope all/count): ground_task -> observe_map_v1 -> select_target -> single_arm_transfer_v1 -> return_observe_v1 ->
check_remaining_inputs -> next_input_map_v1 -> select_target, with empty leading to verify_task_completion.
Set target_id to its selector ref for once, or $selected for each. Supply destination_id, destination_kind and release_mode.
Both templates expose all skills and stop on failure or unconfirmed evidence. For other tasks author the full version 2 graph.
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
come from TaskSpec. select_target binds $selected; identify_target binds $current; verify_unpack produces
$product. Routers create no facts. Calls inherit current facts and bindings, including invalidations.
initial_facts apply only once. Never invent a binding or physical capability.

TASK CYCLE
For all/count, select current inputs in a shared loop, never one scope per initially seen object.
After each delivered object call return_observe_v1. Use its release-frame local map and collision-checked dual-arm return.
For FIXED ordered IDs with another transfer ahead, route return_observe_v1 success to next_input_map_v1, then to the next transfer.
That fresh triplet and global collision map are required before identify_target; the release-frame map cannot authorize a new selection.
For a single or known final input go directly from return to verify_task_completion. For a collection loop, call
check_remaining_inputs immediately after the return. Route empty directly to verify_task_completion, unknown to unknown.
Route success to next_input_map_v1 and select_target. It reuses the current post-return survey and publishes a global map.
A returned EMPTY_CONFIRMED source and a fully settled ledger complete an all-input task. HAS_MATCH without a usable group and NOT_COVERED end the task with their respective localization or coverage failure.
For a requested or configured final observation posture use completion_pose=observation and verify it with
verify_task_completion. An explicit request to return the arms to their task-start joint positions is
unsupported. Set supported=false, quote that requirement in reason and set completion_pose=null.
A bound container delivery is complete once the measured TCP reaches its release pose and the gripper opens.
Persist the release even if retreat later fails. Verify all non-container placements visually by recovering the same ID
and measuring support or occupancy of the specified region.

PHYSICAL EFFECTS AND FAILURE
Use the frozen skill requires/provides/planning_effects/failure_effects/result_bindings/argument_rules.
Trace every incoming path and each next loop iteration. Before observation-return motion publish an
observation-motion map; selected-target scene_ready alone is insufficient. Every build_scene uses current RGBD. The program determines the mapping scope.
Build global maps for the initial survey and each verified next-input survey. Use the release image for the local return map.
Unknown objects use one measured OBB in collision memory. A release invalidates their observed pose. History contains physical scene objects.
Sensor inputs preserve the full camera frame and whole instance silhouettes, including tables and containers
crossing the reachable volume. Reachability is checked separately; it never clips visual evidence.
Preserve completed effects and product lineage. All failure and unknown routes go directly to a terminal failure or unknown node. A failed task dispatches no further skills. Do not create failure-recovery subgraphs, retries, or failure-triggered return motions. The normal return-observe follows a completed delivery.
Reuse the post-release capture for the local return-motion map. Verify named goals using current identity and geometry.

Only skills with captures_observation may capture. Planning, movement and routers use existing evidence.
Unknown space stays unknown; object history is not a new measurement. Preserve full robot world/self
collision, joint limits, freshness and action bindings. Do not tune numeric settings or SDK internals.
When contracts cannot fulfill a request, declare unsupported or an explicit failure, never invent tools.
"""

FINAL_GRAPH_CHECK = """
Selectors are s1, s2, etc., in list order. Follow initial_instance_binding for per-camera inventory references. Use brief visual descriptions and end reasons. Use short
literal clauses for completion facts and constraints. Include all requested conditions. The root instruction is supplied by the compiler.
For an absent required initial subject return the short missing-subject result immediately. For a plan, check declared inputs, local endpoints and exact source outcomes. Expand reviewed templates and route
groups, then trace each normal path through its prerequisites and result bindings.
Preserve completed effects, product lineage and transfer release_mode. Do not re-grasp after unknown
holding or re-place after unknown placement. Rebind the selected ID and any requested source relation after a new observation. If no source was specified the lift still checks current clearance.
Batch iterations return/observe/select using current evidence. Final success requires the matching
verified delivery/processing receipts, source closure when all, and actual requested final robot pose.
Ordinary delivery followed by another action uses the delivery success edge. For example, after the black item enters the bin, start the pink transfer from the verified release outcome. A temporal connective does not request an additional inspection inside the bin. Reserve visual routers for an independently requested condition quoted from the task.
No runtime language interpretation, crop/projection pipeline or extra model approval of known results.
"""


def graph_context(context, *, skill_detail='compact'):
    """Ablate supplementary prose only; all executable contract fields remain present."""
    from .subgraph_library import library_catalog

    if skill_detail not in {'compact', 'full'}:
        raise ValueError('unknown_skill_description_detail')
    result = dict(context)
    if skill_detail == 'compact':
        result['skill_catalog'] = {name: {key: value for key, value in contract.items()
            if key not in {'id', 'capability'}} for name, contract in context.get('skill_catalog', {}).items()}
        result.pop('skill_instructions', None)
        # The strict response schema already supplies each skill's complete typed arguments.
        for name, contract in result['skill_catalog'].items():
            contract.pop('arguments', None)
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
    result.update(rules=GRAPH_RULES, subgraph_library=library_catalog(context.get('skill_catalog', {})),
        skill_description_detail=skill_detail,
        responses_call_policy='Exactly one initial Responses call. Validation failure terminates compilation.')
    return result
