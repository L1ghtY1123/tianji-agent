"""Shared graph protocol. Skills declare operations and the graph declares control."""

GRAPH_RULES = """
First inspect all three initial RGB images. If a physical subject needed to start the task is clearly absent
in every camera, return only result.missing_required_subjects with the exact missing noun phrases.
Exclude undeclared background, optional scene items, configured regions and products created by later actions
from this test. A clear wrist view counts. Missing boxes alone do not establish absence. If a subject is
plausible but indistinct, return a plan with initial_visibility=uncertain on its selector. The runtime
checks that subject on this same frozen RGBD once and stops before execution if it cannot confirm it.
Otherwise return result with one TaskSpec, scene_inventory, task_selectors, destination_regions and a
version=2 explicit policy graph. Give each selector its visibility across the three cameras.
The scene paragraph describes the initial time only. Only named subjects can be registered throughout the task. Unlisted surfaces in head camera 3 depth enter the anonymous collision map. Its counts, positions and support relations may change after capture; use fresh RGBD and action receipts for later facts. Only declared_scene_text authorizes initial visual subjects. Extract every declared class into declared_objects,
including temporarily unseen classes. Copy its distinguishing noun phrase including qualifiers as scene_quote.
Use one entry for repeated instances of the same description. Give a precise English SAM3 phrase retaining
only explicitly stated colors and physical description (black CAD object -> black mechanical part). For a table with no stated color use table, color=unknown, color_quote=null. Translate an explicit count into declared_count. Inventory only visible instances of these
declarations in cameras where their surfaces are actually identifiable. Omit a box when the wrist sees only floor, background, or an unidentifiable edge. Do not make a box for each declaration in each view. Each proposal and selector uses scene_index, the one-based index in declared_objects. The compiler copies its exact scene_quote.
Skip undeclared objects even if salient, reachable or present in old memory. When the task requires an
undeclared physical subject or supporting table, report unsupported and request a corrected declaration.
Parse ordinary prose, not just comma lists. "n个"/several means declared_count=null; one blue
box on each side means two blue boxes. Preserve explicit relations in descriptions, initially_on_table
and selectors for any requested role. CAD codes identify models; multiple instances may share one code.
If the scene names an unavailable CAD code, report unsupported with that code. Scene counts are expectations, never proof of identity or visibility. Give proposals unique local IDs.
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
For sequential instructions preserve each earlier reference and its original phrase, even after its own transfer.
Use current relative predicates for present positions. For an explicitly historical relation use op=history
and preserve the user's time and named reference in its value. History takes only its value; do not nest
left_of under history. Combine it with a present condition using and. Use initial measurements for the original layout.
Describe the initially visible attributes and locations in inventory as dated hypotheses.
The registrar provides confirmed IDs; current measured contradictions narrow the choices. Decisions selects each task
role from those IDs using the user's full phrase, measured appearance, relations and comparison set.
Do not duplicate kind/color in appearance_constraints.
Use proposal_refs only as hypotheses linking a selector to inventory proposals. Only declared subjects belong in scene_inventory. Do not generate synthetic tracking selectors for historical physical objects.
Use selection.role for target/source/destination/support/reference. Task directions and ordinal order use the head image (camera 3): x right, y down, optical depth z away. Front means closer to the lens. Left-to-right = ascending x; above-to-below = ascending y; front-to-back = ascending z. The program verifies requested on/inside relations on current registered geometry. When the instruction gives no source, leave source_ref null.
Compile spatial constraints into selection.predicate (and/or/not, robot_left/right, relative axes,
inside/on, explicitly requested dated history). Referenced task selectors must be declared and acyclic.
For specific or ordinal targets use binding_mode=once: moving them must preserve their ID. For all/count
collections use each_selection. Spatial ordinal is distinct from action order and head image half.
DestinationRegion describes a configured region or visible placement area with support_ref; a 2D box
never creates a 3D release point. Preserve exact configured region IDs. Include separate table selectors
in support_table_refs when needed to measure a support. Empty instruction_quote is allowed only for
implicit support/reference selectors. Unknown_obb requires an explicit matching user quotation.
Only propose physical objects expected now. Future processed products are registered by verify_unpack.
Initial RGBD is captured but unbound: capture_ready=true, task_grounded=false. Call ground_task (or the
explicit ground_task_v1 template) before observe_scene, target selection or any manipulation. ground_task
runs declared-object SAM3, calibrated geometry and current/historical identity association, independently
commits confirmed scene facts, then resolves task selectors. Unknown task selection does not discard
independent scene facts. Unconfirmed physical candidates keep anonymous depth for collision geometry. It never
captures or moves. End unknown if the initial exposure cannot establish the required binding. Do not
invent an initial permanent ID, skip grounding, or ask Responses again. observe_scene handles later
captures with the same association pipeline. Only camera 3 depth contributes unnamed surfaces to the anonymous collision map.
Existing ID suggestions and proposal boxes cannot override measured geometric contradictions.
Use full RGBD. Limit semantic retrieval to the declared scene.
Responses runs at
exactly one initial compilation. A failed response terminates compilation.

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
A source mention or negation does not name a destination. An unspecified box among several or an unconfigured named position is unsupported.
Use the selected box's registered inner floor centre for all container releases. Keep the measured table in support_table_refs.
桌面位置A, 桌面的位置A and 桌子放置位置A all map to 桌面放置位置A. Table XY is fixed in Link_Base.
Only the table has a named square. Legacy box A wording maps to 盒内 for the selected box. A target touching or straddling its edge qualifies. Preserve the original placement_quote.
The VLA work_area_ref is independent of final delivery. For 盒内, verify_place confirms delivery from the bound release,
completed retreat and fresh empty-gripper feedback. The landing pose remains unmeasured even if all cameras are occluded.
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
retain the user's requirements but are not a list of automatic extra Decisions requests.

COLLISION SCENE
The initial global map checks both arms at capture, all three exposures and publication against measured
task-start joints on hardware or configured observation joints in simulation. For a subsequent input, build
a new global map on the fresh triplet at the configured dual-arm observation pose. Before that return,
patch changed collision layers locally from the release triplet. Keep the same motion prerequisites.

DECISIONS IS FOR VISION
Visual questions use scoped RGB and optional depth. Labelled boxes from SAM3 or dated instance masks
locate the queried subjects. Identity compares real appearance and physical history across views.
The grasp approach follows the tool Z axis. Lift follows world +Z.
Place starts vertically above the release pose, descends along world Z and retracts along world +Z.
After Lift, verify_grasp checks actual gripper feedback. An open hand is empty, intermediate travel means holding.
Only a fully closed gripper uses Decisions on the current finger-contact RGB to judge object_held.
On confirmed holding, use the target ID bound to the completed grasp and attach its geometry.
A confirmed empty grasp ends the task. Missing feedback ends it as unconfirmed.
Surface setdown preserves the measured grasp rotation at release. For every container, the task settings bind
the TCP +Z pitch from Link_Base +X toward -Z (0 to 90 degrees, default 45). TCP +X points along Link_Base -Y for arm A and +Y for arm B.
Record a conflicting explicit orientation in unsupported_placement_constraints.
verify_place binds the completed release and retreat with empty-gripper feedback to the target and destination IDs.
For object top or table A, follow the release receipt with observe_scene to confirm measured support. Table A also requires visual patch overlap. A container receipt completes delivery without post-release target detection.
For a direct single-object transfer the only camera acquisitions are the initial synchronized triplet, one triplet
if the post-lift gripper is fully closed, and one post-open/retreat triplet. Every observe_scene in this task uses
reuse_current. Use the release triplet for empty-hand verification, landing and any local map. If unusable, end
unknown.
For multi-input or processing tasks a subsequent physical operation can require a new observation.
Inventory boxes are local hints for the frozen first frame. Use the exact user phrase for each visual role.
SAM3 uses the head camera exclusively for tabletop masks, on every capture. For other declared subjects,
same-exposure depth projection compares only head and wrist views, in reverse if needed. A single visible
view remains usable. Keep identity on a verified stationary re-observation when current mask and depth agree.
For every cross-time association, request Responses boxes for its active subjects on this exact triplet before
SAM3. Only masks from the supplied boxes enter head/wrist grouping and subsequent temporal identity comparison.
An empty box list gives no candidate in that camera. Reuse boxes for the same frame and subject. For a release into
any container, record the bound open-at-pose receipt and exclude that delivered ID from all subsequent association.
The pre-return local map reuses the release image and only matches other changed obstacles. The completed object's
visibility has no bearing on the receipt. A fully closed grasp asks only the holding question on its execution wrist.
Use Decisions for identity after movement, including previously dated instances. An empty initial registry assigns new IDs.
Decisions selects each task role from current registered IDs even for one candidate. Batch select_target
asks Decisions for each execution choice, including an explicit order or a sole eligible ID.
Binary answers use probability argmax; choices use the largest offered probability. Confidence never
gates acceptance. Ties/refusals/explicit unknown remain unknown. No additional confidence router.
Initial task membership is compiled. A genuinely new object whose membership is unknown may receive
one visual membership question and retain that answer in the task ledger.

DATABASE, NEXT OBJECT AND ONE ARM
The temporal database is the sole physical object record. Queries and task receipts are not another object list.
For “从左到右第m个”, use ids with one ordinal target, quantity=m, axis=x, order=ascending, binding_mode=once.
For “从左到右逐个搬”, use a collection selector and task.selection_order=left_to_right. Mirror for right_to_left.
Distinguish “任选一个” (count=1) from a specific described one (ids). Keep the same selected ID until verified delivery.
For routine transfers bind single_arm_transfer_v1.
Every source selector also needs its exact instruction_quote, e.g. “桌面上” in “把桌面上的黑色物体放到右侧盒子”.
Use selection_order=visual for free choice unless the user explicitly orders target_refs or spatial execution. select_target asks one current-image
choice for easier exposed access; initial proposal order is never a fixed execution queue. New database objects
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
A visual router judges one current image fact. Any unknown result ends execution.

GRAPH AND DATA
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
For a single or known final input go directly from return to verify_task_completion. For a collection loop, call
check_remaining_inputs immediately after the return. Route empty directly to verify_task_completion, unknown to unknown.
Route success to next_input_map_v1, then select_target (or the next explicit target scope). This template acquires
one synchronized triplet at the configured pose, requests current Responses boxes, groups head/wrist masks, associates
permanent IDs with Decisions and builds the global collision map. Reuse it for the next input. Never acquire a fresh
frame in a final branch. For all with no known matching input remaining, check_remaining_inputs uses the release image
to confirm source absence. Inadequate evidence returns unknown. For completion_pose=initial, follow observe_map_v1
with return_to_initial_pose and verify_task_completion. A return ends at the measured pose. Any subsequent
scene analysis is an explicit root choice.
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
Preserve completed effects and product lineage. All failure and unknown routes go directly to a terminal failure or unknown node. A failed task dispatches no further skills.
Reuse the post-release capture for the local return-motion map. Verify named goals using current identity and geometry.

Only skills with captures_observation may capture. Planning, movement and routers use existing evidence.
Unknown space stays unknown; object history is not a new measurement. Preserve full robot world/self
collision, joint limits, freshness and action bindings. Do not tune numeric settings or SDK internals.
When contracts cannot fulfill a request, declare unsupported or an explicit failure, never invent tools.
"""

FINAL_GRAPH_CHECK = """
Refer to inventory rows as p1, p2, etc., and selectors as s1, s2, etc., in list order. The compiler assigns those labels. Use 2–5 words for proposal descriptions and brief end reasons. Use short
literal clauses for completion facts and constraints. Include all requested conditions. The root instruction is supplied by the compiler.
For an absent required initial subject return the short missing-subject result immediately. For a plan, check declared inputs, local endpoints and exact source outcomes. Expand reviewed templates and route
groups, then trace each normal path through its prerequisites and result bindings.
Preserve completed effects, product lineage and transfer release_mode. Do not re-grasp after unknown
holding or re-place after unknown placement. Rebind the selected ID and any requested source relation after a new observation. If no source was specified the lift still checks current clearance.
Batch iterations return/observe/select using current evidence. Final success requires the matching
verified delivery/processing receipts, source closure when all, and actual requested final robot pose.
Use visual routers only for current image facts.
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
    result.update(rules=GRAPH_RULES, subgraph_library=library_catalog(context.get('skill_catalog', {})),
        skill_description_detail=skill_detail,
        responses_call_policy='Exactly one initial Responses call. Validation failure terminates compilation.')
    return result
