"""Executable requirements live in contracts; instructions come from SKILL.md."""
from ..paths import PROJECT_ROOT
import json
import re
from pathlib import Path
from typing import Literal

from jsonschema import Draft202012Validator
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

ROOT = PROJECT_ROOT


def replaced_bindings(outputs, names):
    """A new input or a verified product starts a distinct physical identity."""
    return names if '$selected' in outputs or '$product' in outputs else set(outputs)


def validate_result_bindings(value):
    protected = {'$target', '$source', '$destination', '$work_area'}
    if (not isinstance(value, dict) or any(
            not isinstance(name, str) or not re.fullmatch(r'\$[A-Za-z][A-Za-z0-9_]{0,63}', name)
            or name in protected or not isinstance(field, str) or not field.strip()
            for name, field in value.items())):
        raise ValueError('invalid_skill_result_bindings')
    return value


class OutcomeRule(BaseModel):
    """Possible returned outcomes under facts known before a skill invocation."""
    model_config = ConfigDict(extra='forbid')
    when: dict[str, StrictBool] = Field(min_length=1)
    statuses: list[Literal['success', 'failure', 'unknown', 'empty']] = Field(min_length=1)


class ArgumentRule(BaseModel):
    """Literal argument conditions add requirements and successful fact effects."""
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    when_arguments: dict[str, StrictStr | StrictBool | StrictInt | StrictFloat] = Field(min_length=1)
    requires: dict[str, StrictBool]
    requires_any: list[str] = Field(default_factory=list)
    effects: dict[str, StrictBool | None]

    @model_validator(mode='after')
    def changes_contract(self):
        if not self.requires and not self.requires_any and not self.effects:
            raise ValueError('argument_rule_requires_a_requirement_or_effect')
        return self


def _same_argument(left, right):
    return (isinstance(left, bool) == isinstance(right, bool)) and left == right


def validate_argument_rules(contract):
    """Reject undeclared conditions and overlapping contradictory rules."""
    schema = contract.get('arguments', contract.get('argument_schema', {}))
    properties = schema.get('properties', {})
    rules = [ArgumentRule.model_validate(value).model_dump() for value in contract.get('argument_rules', [])]
    for index, rule in enumerate(rules):
        if rule['requires_any'] and contract.get('requires_any'):
            raise ValueError('overlapping_alternative_requirements')
        for key, value in rule['when_arguments'].items():
            if key not in properties or not Draft202012Validator(
                    {'$defs': schema.get('$defs', {}), **properties[key]}).is_valid(value):
                raise ValueError('invalid_argument_rule:' + key)
        if any(key in contract.get('requires', {}) and contract['requires'][key] != value
               for key, value in rule['requires'].items()):
            raise ValueError('conflicting_argument_rule_requirement')
        for previous in rules[:index]:
            overlap = all(key not in previous['when_arguments'] or _same_argument(value, previous['when_arguments'][key])
                          for key, value in rule['when_arguments'].items())
            if overlap and rule['requires_any'] and previous['requires_any']:
                raise ValueError('overlapping_alternative_requirements')
            if overlap and any(key in previous[field] and previous[field][key] != value
                               for field in ('requires', 'effects') for key, value in rule[field].items()):
                raise ValueError('conflicting_argument_rules')
    return rules


def required_facts(contract, facts):
    """Apply prerequisites that become relevant after an earlier skill completes."""
    required = dict(contract.get('requires', {}))
    for condition, additional in contract.get('requires_after', {}).items():
        if facts.get(condition) is True:
            required.update(additional)
    return required


def missing_alternatives(contract, facts):
    alternatives = contract.get('requires_any', ())
    return [] if any(facts.get(key) is True for key in alternatives) else alternatives


def argument_contract(contract, arguments):
    """Resolve defaults without rewriting the supplied graph or its arguments."""
    schema = contract.get('arguments', contract.get('argument_schema', {}))
    values = {key: value['default'] for key, value in schema.get('properties', {}).items() if 'default' in value}
    values.update(arguments)
    requires, effects = dict(contract.get('requires', {})), dict(contract.get('planning_effects', {}))
    for rule in validate_argument_rules(contract):
        if all(key in values and _same_argument(values[key], value) for key, value in rule['when_arguments'].items()):
            if rule['requires_any']:
                contract = {**contract, 'requires_any': rule['requires_any']}
            requires.update(rule['requires'])
            effects.update(rule['effects'])
    return {**contract, 'requires': requires, 'planning_effects': effects}


SkillFact = Literal[
    'arm_bound', 'collision_scene', 'compiled_task', 'current_measurement', 'destination_bound', 'demo_delivery_recorded',
    'filtered_pool', 'goal_confirmed', 'grasp_path', 'grasp_pool', 'gripper_open', 'holding_target',
    'lift_completed', 'instance_measurement', 'collision_parent', 'return_depth',
    'global_map_published', 'local_map_published', 'no_held_target', 'no_pending_release', 'observation_pose', 'opening_bound',
    'pink_on_table', 'place_path', 'process_stopped', 'release_region', 'placement_candidates', 'remaining_known', 'retreat_completed', 'return_map',
    'rgb_triplet', 'roles_bound', 'scene_observed', 'selection_known', 'source_matched',
    'target_at_destination', 'target_measured', 'unpack_input_bound', 'unpack_ready', 'unpacked_product'
]
VisualNeed = Literal[
    'boxes', 'delivery_identity', 'graph', 'identity', 'next_target', 'object_held', 'placement', 'object_poses', 'roles', 'source_census',
    'support', 'unpack_input', 'unpack_result', 'visual_conditions'
]


# The dedicated A demo promises a measured release, never a visual world fact.
# Apply the same overrides to the compiler's catalog and to this execution only.
DEMO_CONTRACTS = {
    'execute_place': {'expected_effects': ['gripper_open', 'retreat_completed'], 'verify_by': {}},
    'verify_release': {'expected_effects': ['opening_bound', 'demo_delivery_recorded'],
                       'provides': ['release_verified', 'place_verification_completed']},
}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    call_when: str = Field(min_length=1, pattern=r"\S")
    preconditions: list[SkillFact] = Field(min_length=1)
    expected_effects: list[SkillFact] = Field(min_length=1)
    verify_by: dict[SkillFact, list[str]] = Field(default_factory=dict)
    visual_needs: list[VisualNeed] = Field(default_factory=list)
    description: str
    capability: str = ''
    invalidates_observation: bool = True
    captures_observation: bool = False
    repeatable: bool = False
    processing_effect: bool = False
    processing_for: str | None = None
    inputs: list[str] = Field(default_factory=list)
    requires: dict[str, bool]
    requires_any: list[str] = Field(default_factory=list)
    requires_after: dict[str, dict[str, StrictBool]] = Field(default_factory=dict)
    provides: list[str]
    outputs: list[str] = Field(min_length=1, description='Required top-level fields of a successful skill result.')
    outcomes: list[Literal['success', 'failure', 'unknown', 'empty']] = Field(
        default_factory=lambda: ['success', 'failure', 'unknown'], min_length=1)
    result_bindings: dict[str, str] = Field(default_factory=dict)
    planning_effects: dict[str, StrictBool | None] = Field(default_factory=dict)
    failure_preserves: list[str] = Field(default_factory=list, description=(
        'Planning-effect facts whose previous values survive a non-success result.'))
    failure_effects: dict[str, StrictBool | None] = Field(default_factory=dict, description=(
        'Facts established or invalidated by failure/unknown, applied after failure_preserves. '
        'These are execution facts, not a claim about object identity or location.'))
    argument_rules: list[ArgumentRule] = Field(default_factory=list)
    outcome_rules: list[OutcomeRule] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)

    @field_validator('result_bindings')
    @classmethod
    def valid_result_bindings(cls, value):
        return validate_result_bindings(value)

    @model_validator(mode='after')
    def valid_outputs(self):
        fields = set(self.outputs)
        if (len(fields) != len(self.outputs) or any(not key.isidentifier() for key in fields)
                or fields.intersection(self.provides) or fields.intersection({'success', 'status'})):
            raise ValueError(f'invalid_skill_outputs:{self.id}')
        if missing := set(self.result_bindings.values()) - fields:
            raise ValueError(f'undeclared_skill_result_binding:{self.id}:{sorted(missing)}')
        return self


class NoArguments(BaseModel):
    """Explicit schema for a skill whose inputs come from the bound context."""
    model_config = ConfigDict(extra='forbid', strict=True)


class SkillSelectionError(ValueError):
    def __init__(self, code, skill, unmet_requirements=None):
        super().__init__(code + ":" + skill)
        self.code = code
        self.details = {"selected_skill": skill, "unmet_requirements": unmet_requirements or {}}


class Registry:
    def __init__(self, root=ROOT / "skills"):
        self.contracts = {}
        self.documents = {}
        self.argument_models = {}
        self.handlers = {}
        for path in sorted(Path(root).glob("*/contract.json")):
            contract = Contract.model_validate(json.loads(path.read_text(encoding="utf-8")))
            if contract.id in self.contracts or path.parent.name != contract.id:
                raise ValueError("invalid_skill_identity")
            self.contracts[contract.id] = contract
            self.documents[contract.id] = (path.parent / "SKILL.md").read_text(encoding="utf-8")
        if not self.contracts:
            raise ValueError("no_skill_contracts")
        for contract in self.contracts.values():
            for fact, verifiers in contract.verify_by.items():
                if (fact not in contract.expected_effects or not verifiers or any(
                        name not in self.contracts or fact not in self.contracts[name].expected_effects
                        or fact in self.contracts[name].verify_by for name in verifiers)):
                    raise ValueError(f'invalid_effect_verifier:{contract.id}:{fact}')

    def describe(self):
        """The model gets original contracts, without computed eligibility hints."""
        result = {}
        for name, contract in self.contracts.items():
            if self.handlers and name not in self.handlers:
                continue
            description = contract.model_dump()
            for field in ('verify_by', 'visual_needs'):
                if not description[field]:
                    description.pop(field)
            if not contract.requires_any:
                description.pop('requires_any')
            for rule in description['argument_rules']:
                if not rule['requires_any']:
                    rule.pop('requires_any')
            if not contract.requires_after:
                description.pop('requires_after')
            if contract.processing_for is None:
                description.pop('processing_for')
            description['capability'] = contract.capability or contract.description
            description['arguments'] = self.argument_models.get(name, NoArguments).model_json_schema()
            description['outcome_contract'] = {
                'success': 'Immediate effects established. Effects listed in verify_by remain unknown until the named verifier confirms them.',
                'failure': 'A negative fact, invalid precondition or failed numerical/execution check.',
                'unknown': 'Required evidence is missing, ambiguous or declined.',
                'failure_fields': ['status', 'success', 'skill', 'error_code', 'failure_source', 'arguments',
                                   'target_id', 'destination_id', 'arm', 'details'],
                'routing': 'Only the runtime may handle eligible failures. Remaining failure or unknown stops execution. Other outcomes follow declared edges.'}
            if 'empty' in contract.outcomes:
                description['outcome_contract']['empty'] = (
                    'The current selection has no eligible result. Task completion requires its own evidence.')
            result[name] = description
        return result

    def register(self, name, argument_model, handler):
        """Bind declared implementations at the composition root; never import by name."""
        if name not in self.contracts:
            raise SkillSelectionError('unknown_skill', name)
        if name in self.handlers:
            raise ValueError('duplicate_skill_handler:' + name)
        if not isinstance(argument_model, type) or not issubclass(argument_model, BaseModel):
            raise TypeError('skill_arguments_require_pydantic_model')
        if not callable(handler):
            raise TypeError('skill_handler_must_be_callable')
        validate_argument_rules(self.contracts[name].model_dump() | {'arguments': argument_model.model_json_schema()})
        self.argument_models[name] = argument_model
        self.handlers[name] = handler

    def validate_arguments(self, name, arguments):
        if name not in self.contracts:
            raise SkillSelectionError('unknown_skill', name)
        if name not in self.argument_models:
            raise SkillSelectionError('skill_handler_not_registered', name)
        try:
            return self.argument_models[name].model_validate(arguments, strict=True)
        except ValidationError as error:
            failure = SkillSelectionError('invalid_skill_arguments', name)
            failure.details['validation_errors'] = error.errors(include_url=False)
            raise failure from error

    async def execute(self, name, facts, context, arguments):
        """Execute exactly one selected skill; no fallback, retries or next-step policy."""
        self.validate_selection(name, facts)
        validated = self.validate_arguments(name, arguments)
        self.validate_selection(name, facts, validated.model_dump())
        return await self.handlers[name](context, validated)

    def validate_selection(self, skill, facts, arguments=None):
        """Validate the next program skill without selecting a replacement."""
        if skill not in self.contracts:
            raise SkillSelectionError("unknown_skill", skill)
        unmet = {}
        contract = self.contracts[skill].model_dump()
        if arguments is not None:
            contract = argument_contract(contract | {
                'arguments': self.argument_models.get(skill, NoArguments).model_json_schema()}, arguments)
        for fact, expected in required_facts(contract, facts).items():
            actual = bool(facts.get(fact, False))
            if actual != expected:
                unmet[fact] = {"expected": expected, "actual": actual}
        if missing := missing_alternatives(contract, facts):
            unmet['requires_any'] = missing
        if unmet:
            raise SkillSelectionError("skill_contract_not_satisfied", skill, unmet)
