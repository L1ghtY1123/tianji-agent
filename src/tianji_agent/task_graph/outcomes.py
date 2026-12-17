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

    def confirmed_for(self, skill):
        proof = self.evidence.get('completion') or {}
        effects = proof.get('effects') or {}
        return (self.status in {'success', 'empty'} and proof.get('skill') == skill
                and bool(effects) and all(value is True for value in effects.values()))

    def payload(self):
        return {**deepcopy(self.evidence), **deepcopy(self.outputs),
                'status': self.status, 'success': self.status == 'success'}
