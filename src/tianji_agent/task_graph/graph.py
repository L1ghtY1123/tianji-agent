"""Immutable task requirements and executable graph types; no model or robot calls."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

SKILL_ENTITY_FIELDS = ('target_id', 'destination_id', 'entity_ids')
TASK_REFERENCE_FIELDS = ('target_refs', 'source_ref', 'destination_ref', 'work_area_ref', 'allowed_intermediate_refs')


def direct_single_transfer(task):
    """An individual pick and place, without a processing or intermediate placement step."""
    if (not task or task.get('processing') or task.get('work_area_ref') or task.get('allowed_intermediate_refs')
            or task.get('visual_completion_conditions') or task.get('then_transfers')):
        return False
    return (task.get('scope') == 'ids' and len(task.get('target_refs', ())) == 1
            or task.get('scope') == 'count' and task.get('quantity') == 1)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


ObservationTime = Literal['current', 'initial', 'before_move', 'after_move']


class PickupEvent(StrictModel):
    kind: Literal['grasped', 'released', 'placed']
    ordinal: int = Field(ge=-1, description='1 = first matching event, 2 = second, -1 = latest. Never zero.')
    reference_ref: str | None = Field(description='Source of a grasp or destination of a release or confirmed placement. Null for any.')

    @model_validator(mode='after')
    def valid_ordinal(self):
        if not self.ordinal or self.reference_ref == '':
            raise ValueError('invalid_pickup_event')
        return self


class PlacementCondition(StrictModel):
    relation: Literal['on', 'overlaps_region', 'left_of', 'right_of', 'in_front_of', 'behind', 'above', 'below', 'same_position']
    at: ObservationTime = Field(default='current', description='Time of the reference geometry. same_position uses a measured historical position.')
    reference_ref: str = Field(min_length=1, description='Unique task selector ref or configured marked region ID.')
    frame: Literal['base', 'camera_3', 'object'] = Field(default='base', description='Base +X forward, +Y left, +Z up. Use an explicit alternative only when requested.')


class PlacementPoseRequest(StrictModel):
    destination_ref: str = Field(min_length=1, description='Destination selector of this placement or its exact configured ID.')
    visit: int = Field(ge=1, description='Ordinal visit to this destination for the same input item and its product lineage. Usually 1. Parallel items each start at 1.')
    placement_quote: str = Field(min_length=1, description='Exact operator placement action including its physical destination, without subsequent actions.')
    point_kind: Literal['registered_point', 'support_center', 'base_xy'] | None
    point_quote: str | None = Field(description='Exact words naming a unique registered point, explicit center of the bound support, or Link_Base XY with units. Null for an area or an unspecified point.')
    keep_orientation_quote: str | None = Field(description='Exact affirmative operator words requiring the object to keep its original/grasp orientation on this transfer. Null when unspecified.')


class PlacedItem(StrictModel):
    """One verified placement in a specific earlier phase of this run."""
    model_config = ConfigDict(frozen=True)
    phase: int = Field(ge=1, strict=True)
    ordinal: int = Field(strict=True, description='1 for first, N for Nth or -1 for last confirmed placement.')

    @model_validator(mode='after')
    def valid_rank(self):
        if self.ordinal == 0 or self.ordinal < -1:
            raise ValueError('invalid_event_ordinal')
        return self


class NextTransfer(StrictModel):
    model_config = ConfigDict(frozen=True)
    target: str | PlacedItem = Field(description='A once-bound selector or a placement event from a finished phase.')
    source_ref: str | None
    destination_ref: str = Field(min_length=1)
    placement_position: Literal['桌面放置位置A', '盒内', '物体上', '空间关系', '普通桌面']
    placement_quote: str = Field(min_length=1)
    placement_conditions: tuple[PlacementCondition, ...]
    placement_pose_requests: tuple[PlacementPoseRequest, ...]


class TaskSpec(StrictModel):
    """Freeze the user's interpreted goal for this execution."""
    model_config = ConfigDict(extra='forbid', frozen=True)
    instruction: str = Field(min_length=1)
    supported: bool
    reason: str
    scope: Literal['all', 'count', 'ids'] = Field(description=(
        'all selects every matching observed candidate; count selects quantity candidates; '
        'ids selects exactly target_refs. A specific described object, even when described as one object, '
        'uses ids when that identity is the requested target. count means selecting N matching objects '
        'from a collection, not merely stating that one known object exists. '
        'For ids, quantity may be null or the exact number of refs. '
        'Every all/count graph, including count=1, requires select_target and a runtime target binding.'))
    target_selector: str = Field(min_length=1, description=(
        'Complete input-membership criterion including requested appearance, role, current state and source '
        'constraints. Later processing and delivery outcomes belong to completion_conditions.'))
    target_refs: tuple[str, ...] = Field(description=(
        'Currently observed candidate refs for all/count, updated through sensing without freezing '
        'task membership. For ids, the exact requested instance refs, which must be nonempty.'))
    quantity: int | None = Field(ge=1, le=1024, description=(
        'Required for count, null for all. For ids, null or exactly len(target_refs); '
        'a consistent explicit count does not change the selected IDs.'))
    source_ref: str | None = Field(description=(
        'The original supporting surface, containing receptacle or configured source region of the '
        'selected INPUT objects. This is not the input object or its processing lineage. '
        'For an object taken from a box, reference the box; for an object taken from a table, '
        'reference the table. Never use a target itself as its own source. Null when the task '
        'does not specify or imply a shared source. Motion planning still checks lift clearance.'))
    destination_ref: str | None = Field(description=(
        'Destination of phase one for a sequence, otherwise the final destination. Use the configured region ref when it is '
        'the requested final placement area; its supporting table remains a separate entity. '
        'In an object-owned subgraph this is the FINAL destination of that input and its processing '
        'lineage, including the confirmed output product. It is not the first drop-off point. '
        'A requested intermediate transfer belongs in work_area_ref; destination_ref must agree with the '
        'required final product delivery in completion_conditions.'))
    pickup_event: PickupEvent | None = Field(default=None, description=(
        'Only for a pickup identified by a previous physical action in this run. '
        'Use the owned task for the later pickup. Do not attach it to the initial transfer.'))
    placement_conditions: tuple[PlacementCondition, ...] = Field(default=(), description=
        'For 空间关系, conjunction evaluated on the same released item in the current observation. '
        'Use on only for requested contact/support; above and below are distinct from contact.')
    placement_position: Literal['桌面放置位置A', '盒内', '物体上', '空间关系', '普通桌面'] | None = Field(default=None,
        description='Placement requirement of this phase, including named square, containment 盒内, or physical support 物体上. Null when no placement applies.')
    placement_quote: str = Field(default='', description='Exact affirmative placement clause of this phase, including the placement verb and destination. Empty if no placement.')
    placement_pose_requests: tuple[PlacementPoseRequest, ...] = Field(default=(), description=(
        'Per-transfer explicit placement point and/or unchanged object orientation, cited from this instruction. '
        'Do not invent a keep-orientation request. Leave empty for ordinary box or region placement.'))
    work_area_ref: str | None = Field(default=None, description=(
        'Destination of a user-requested transfer BEFORE processing. Null for unpacking the input '
        'where it is observed, including on a table. VLA itself has no input station.'))
    allowed_intermediate_refs: tuple[str, ...] = Field(default=(), description=(
        'Additional staging references explicitly authorized by the user and compiled now. '
        'Do not invent permission at runtime. Final destination and work_area are already authorized.'))
    unsupported_placement_constraints: tuple[str, ...] = Field(default=(), description=(
        'Exact unsupported placement constraints. Object orientation at release can be chosen or preserved. '
        'Nonempty requires supported=false. The placement skill requests object-frame poses after measurement.'))
    visual_completion_conditions: tuple[str, ...] = Field(default=(), description=(
        'Copy verbatim only EXTRA visual conditions explicitly requested by the operator. '
        'Exclude pose errors, orientation and ordinary delivery, processing, count, ordering or robot posture. Empty for ordinary transfer/unpack tasks.'))
    then_transfers: tuple[NextTransfer, ...] = Field(default=(), description=(
        'Chronological single-item transfers after ALL deliveries of the first phase. '
        'Each requires confirmation of its predecessor. Use $item for the picked object in a dated position.'))
    selection_order: Literal['visual', 'explicit', 'left_to_right', 'right_to_left'] = Field(description=(
        'Use left_to_right or right_to_left for requested spatial execution order across multiple objects. '
        'A single m-th object instead uses an ordinal selector and scope ids. Use explicit for ordered refs. Otherwise use visual: '
        'Initial grounding ranks current matches. A later source survey ranks the newly observed candidates. '
        'An initial proposal order is not an execution queue.'))
    processing: tuple[str, ...] = Field(description=(
        'Required object transformations only, declared processing_effect=true in the skill catalog. '
        'Ordinary observation, mapping, grasp, movement and placement are graph nodes, not processing requirements. '
        'Use an empty array for direct grasp-place without processing.'))
    completion_conditions: tuple[str, ...] = Field(description=(
        'Atomic task outcome requirements, one independently verifiable condition per item. '
        'Separate processing, final delivery and ordering; do not mix a historical milestone with '
        'current source emptiness. For all scope, verify_task_completion independently checks '
        'source_has_remaining_input, so do not repeat source closure in these conditions. '
        'Apply processing/delivery milestones to the selected inputs and their product lineages. '
        'Final robot posture is specified separately by completion_pose.'))
    completion_pose: Literal['observation'] | None = Field(default=None, description=(
        'Required observation pose at completion of every supported root task. '
        'Use null only for an object subgraph or unsupported task. Verify actual joint feedback.'))
    constraints: tuple[str, ...]

    @model_validator(mode='before')
    @classmethod
    def read_archived_orientation_option(cls, data):
        # Older stored task specs carry a retired discretionary yaw option.
        if isinstance(data, dict) and 'allow_release_yaw_adjustment' in data:
            return {k: v for k, v in data.items() if k != 'allow_release_yaw_adjustment'}
        return data

    @model_validator(mode='after')
    def consistent_selection(self):
        if self.then_transfers:
            if (not self.supported or not self.destination_ref or self.processing or self.work_area_ref
                    or self.allowed_intermediate_refs or self.visual_completion_conditions or self.pickup_event
                    or self.scope == 'ids' and len(self.target_refs) != 1):
                raise ValueError('sequence_requires_plain_first_delivery')
            for phase, step in enumerate(self.then_transfers, 2):
                if isinstance(step.target, PlacedItem) and step.target.phase >= phase:
                    raise ValueError('placement_event_requires_prior_phase')
        if self.supported and bool(self.placement_conditions) != (self.placement_position == '空间关系'):
            raise ValueError('relative_placement_requires_explicit_conditions')
        if self.pickup_event and (self.scope != 'ids' or len(self.target_refs) != 1):
            raise ValueError('pickup_event_requires_single_identity')
        if self.supported and self.placement_conditions:
            opposite = {'left_of': 'right_of', 'in_front_of': 'behind', 'above': 'below'}
            conditions = {(c.reference_ref, c.frame, c.at, c.relation) for c in self.placement_conditions}
            for reference, frame, at, relation in conditions:
                if relation == 'same_position' and at == 'current':
                    raise ValueError('original_position_requires_dated_reference')
                if at != 'current' and (relation in {'on', 'overlaps_region'} or frame == 'object'):
                    raise ValueError('placement_requires_current_support_or_axes')
                if at == 'current' and self.scope == 'ids' and self.target_refs == (reference,):
                    raise ValueError('placement_reference_is_target')
                if (reference, frame, at, opposite.get(relation)) in conditions:
                    raise ValueError('contradictory_placement_conditions')
        if self.supported and self.unsupported_placement_constraints:
            raise ValueError('unsupported_fixed_placement_requirement')
        if self.scope == 'count' and self.quantity is None:
            raise ValueError('task_count_scope_conflict: scope=count requires a positive quantity')
        if self.scope == 'all' and self.quantity is not None:
            raise ValueError('task_count_scope_conflict: scope=all requires quantity=null')
        if self.scope == 'ids' and self.quantity is not None and self.quantity != len(self.target_refs):
            raise ValueError('task_count_scope_conflict: scope=ids quantity must equal len(target_refs) or be null')
        if len(set(self.target_refs)) != len(self.target_refs):
            raise ValueError('duplicate_target_reference')
        if self.supported and not self.completion_conditions:
            raise ValueError('task_completion_required')
        if self.supported and self.scope == 'ids' and not self.target_refs:
            raise ValueError('ids_task_requires_target_refs')
        return self

    def transfer_task(self, step: NextTransfer, target: str):
        """Materialize one goal. This does not select an object or assert a physical result."""
        fields = step.model_dump(exclude={'target'})
        for condition in fields['placement_conditions']:
            if condition['reference_ref'] == '$item':
                condition['reference_ref'] = target
        return TaskSpec.model_validate({**self.model_dump(), **fields, 'scope': 'ids', 'quantity': 1,
            'target_selector': target, 'target_refs': [target], 'selection_order': 'explicit',
            'then_transfers': (), 'completion_conditions': [step.placement_quote]})


class SkillCall(StrictModel):
    type: Literal['skill']
    id: str = Field(pattern=r'^[A-Za-z][A-Za-z0-9_-]{0,63}$')
    skill: str = Field(min_length=1)
    arguments: dict[str, JsonValue]


Identifier = Annotated[str, Field(pattern=r'^[A-Za-z][A-Za-z0-9_-]{0,95}$')]


class SubgraphNode(StrictModel):
    type: Literal['subgraph']
    id: Identifier
    subgraph_id: Identifier


class RouterNode(StrictModel):
    type: Literal['router']
    id: Identifier
    rule: Literal['visual', 'observation_pose', 'unpack_approach'] = 'visual'
    condition: str = Field(min_length=1, description='Quoted visual condition or a local feedback predicate. unpack_approach is internal to unpack_v1.')
    choices: tuple[str, ...] = Field(default=(), max_length=64, description=(
        'For branch selection, list the exact outgoing edge.on values, including unknown. '
        'Use meaningful alternatives for the quoted condition. Responses selects one on the current observation. '
        'An empty array uses the factual yes/no/unknown predicate interface.'))

    @model_validator(mode='after')
    def declared_choices(self):
        if self.rule == 'observation_pose' and (self.condition != 'observation_pose_ready' or self.choices):
            raise ValueError('invalid_observation_pose_predicate')
        if self.rule == 'unpack_approach' and (self.condition != 'unpack_approach'
                or self.choices != ('prepare', 'survey', 'map', 'unknown')):
            raise ValueError('invalid_unpack_approach_router')
        if self.rule == 'visual' and len(set(self.choices) - {'unknown'}) > 3:
            raise ValueError('visual_router_requires_at_most_three_concrete_branches')
        if self.choices and (len(self.choices) < 2 or len(set(self.choices)) != len(self.choices)
                             or 'unknown' not in self.choices or any(not choice.strip() for choice in self.choices)):
            raise ValueError('router_choices_require_distinct_values_and_unknown')
        return self


class EndNode(StrictModel):
    type: Literal['end']
    id: Identifier
    status: Literal['success', 'failure', 'unknown'] = Field(description=(
        'Explicit return from this scope. Every subgraph requires an end reached by its final edge; '
        'the last skill never implicitly returns. Parent subgraph-call edges match this status. '
        'An owned subgraph success checks its verified delivery receipts; missing evidence '
        'ends the run with an unknown result.'))
    reason: str


Node = Annotated[SkillCall | SubgraphNode | RouterNode | EndNode,
                 Field(discriminator='type')]


class Edge(StrictModel):
    id: Identifier = Field(description=(
        'Unique label for this edge within its scope. This field names the edge, not its source node. '
        'Derive it from the exact source node ID and outcome, e.g. observe_input__success. '
        'Do not abbreviate different source IDs into the same edge-ID prefix.'))
    source: Identifier = Field(description='Exact ID of the node whose outcome triggers this edge, in this scope.nodes array.')
    target: Identifier = Field(description='Exact ID of the next node in this same scope.nodes array.')
    on: str = Field(min_length=1, description=(
        'Outcome of the SOURCE node, never the target. Skill and subgraph sources use success/failure/unknown; '
        'a skill declaring empty also emits empty when its current selection has no result. '
        'Predicate routers use yes/no/unknown. Choice routers use the exact values in their choices array. '
        'A success end may have only an unknown receipt-failure edge. '
        'Failure and unknown ends return immediately and have no outgoing edges, including self-loops.'))
    max_traversals: int = Field(default=1, ge=1, strict=True, description=(
        'Finite traversal budget for this edge within one scope invocation. '
        'Set the traversal bound explicitly on every edge participating in a loop. '
        'Exhaustion returns failure from this scope and the parent follows its declared failure edge.'))


class Subgraph(StrictModel):
    id: Identifier
    template_id: Identifier | None = None  # Compiler provenance, excluded from the authoring schema.
    input_id: str | None = Field(description='Permanent objects ID owning this subgraph, null for shared work.')
    task: TaskSpec | None
    entry: Identifier
    nodes: list[Node] = Field(min_length=1, max_length=512)
    edges: list[Edge] = Field(max_length=1536)

    @model_validator(mode='after')
    def owner_matches_task(self):
        if (self.input_id is None) != (self.task is None):
            raise ValueError('subgraph_task_owner_required')
        if self.task is not None and (self.task.scope != 'ids' or self.task.target_refs != (self.input_id,)
                                     or self.task.completion_pose is not None):
            raise ValueError('subgraph_task_owner_mismatch')
        return self


# Non-actuating calls eligible for input reconstruction. Order comes from the actual graph.
PICKUP_PREPARATION = frozenset({
    'identify_target', 'identify_destination', 'perceive_placement_zone', 'choose_arm',
    'generate_grasps', 'filter_grasp_poses', 'update_scene', 'plan_grasp',
})


# Each entry lists the skills that may originate this fault. The caller must
# also cover failures in the fixed recovery's own preparation steps.
RECOVERY_TRIGGERS = {
    'observation': {
        *PICKUP_PREPARATION, 'observe_scene', 'ground_task', 'select_target', 'check_remaining_inputs',
        'verify_task_completion', 'verify_placement', 'verify_unpack',
    },
    'planning': {'filter_grasp_poses', 'plan_grasp'},
    'empty_grasp': {'verify_grasp'},
    'place_planning': {'plan_place'},
    'placement': {'verify_placement'},
}


def required_recoveries(skill, arguments, *, task1, motion_survey_update):
    if motion_survey_update or (skill == 'observe_scene' and arguments.get('analysis_scope') == 'return_motion'):
        return set()
    kinds = {kind for kind, skills in RECOVERY_TRIGGERS.items() if skill in skills}
    if task1:
        kinds -= {'place_planning', 'placement'}
    if kinds & {'empty_grasp', 'placement'}:
        kinds.update(('observation', 'planning'))
    if 'placement' in kinds:
        kinds.add('place_planning')
    return kinds


class RecoveryRoute(StrictModel):
    """Authorize a fixed, bounded recovery at named root calls, including their callees."""
    kind: Literal['observation', 'planning', 'empty_grasp', 'place_planning', 'placement']
    sources: tuple[Identifier, ...] = Field(min_length=1, max_length=512, description=(
        'Root skill or subgraph CALL node IDs. Applies within this call only, including nested '
        'subgraph and recovery calls. A declaration grants no permission to bypass skill checks.'))


class Graph(StrictModel):
    """Executable task policy. Only edges determine control order."""
    version: Literal[2]
    id: Identifier
    entry: Identifier
    nodes: list[Node] = Field(min_length=1, max_length=512, description=(
        'Only nodes owned by the ROOT scope. This is NOT a global node index. '
        'Never copy subgraphs[i].nodes here. Include a subgraph CALL node with subgraph_id instead.'))
    edges: list[Edge] = Field(max_length=1536, description=(
        'Only edges between ROOT nodes. Subgraph body edges belong exclusively in that subgraph.edges; '
        'do not repeat them here or connect a root edge to a subgraph body node.'))
    subgraphs: list[Subgraph] = Field(max_length=1024, description=(
        'Separately owned scopes, each containing its own body nodes and edges exactly once. '
        'Node IDs are globally unique across all scopes, but node arrays are scope-local.'))

    recovery_routes: tuple[RecoveryRoute, ...] = Field(default_factory=tuple, max_length=5, description=(
        'Declare every applicable fixed recovery at each ROOT call including its nested steps. '
        'Group all source IDs once per kind. Ordinary transfer: observation, planning, empty_grasp, '
        'place_planning. task1 transfer: observation, planning, empty_grasp. Ordinary verify_placement: '
        'observation, placement, planning, place_planning. task1 review and verify_unpack: observation. '
        'Include grounding, surveys, selection, instance scene updates and task verification in observation.'))

    @model_validator(mode='after')
    def coherent_topology(self):
        from .topology import validate_topology
        validate_topology(self.model_dump())
        callers = {n.id for n in self.nodes if n.type in {'skill', 'subgraph'}}
        kinds = set()
        for route in self.recovery_routes:
            if route.kind in kinds or len(set(route.sources)) != len(route.sources):
                raise ValueError('duplicate_recovery_route:' + route.kind)
            kinds.add(route.kind)
            invalid = set(route.sources) - callers
            if invalid:
                raise ValueError('invalid_recovery_call_site:' + ','.join(sorted(invalid)))
        return self
