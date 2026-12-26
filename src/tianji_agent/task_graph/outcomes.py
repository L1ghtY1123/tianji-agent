"""Graph-facing skill results contain control outputs and concise evidence."""
from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class GraphSkillResult(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, allow_inf_nan=False)
    status: Literal['success', 'failure', 'unknown', 'empty']
    outputs: dict[str, JsonValue] = Field(default_factory=dict)
    evidence: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode='after')
    def separate_control_fields(self):
        if {'status', 'success'} & self.outputs.keys():
            raise ValueError('skill_output_overwrites_control_status')
        return self

    def confirmed_for(self, contract):
        proof = self.evidence.get('completion') or {}
        effects = proof.get('effects') or {}
        return (self.status in {'success', 'empty'} and proof.get('skill') == contract.id
                and bool(proof.get('invocation_id'))
                and effects.keys() == set(contract.expected_effects).difference(contract.verify_by)
                and all(value is True for value in effects.values())
                and proof.get('verify_by') == contract.verify_by)

    def payload(self):
        return {**deepcopy(self.evidence), **deepcopy(self.outputs),
                'status': self.status, 'success': self.status == 'success'}
