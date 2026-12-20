"""Read and check the plain instruction in a saved task."""

import json

import yaml


def policy_instruction(evaluation):
    inputs = evaluation.get("policy_inputs", {})
    instruction = evaluation.get("instruction")
    if instruction is not None and (not isinstance(instruction, str) or not instruction.strip()):
        raise ValueError("Saved policy instruction must contain text")
    if inputs.get("instruction", instruction) != instruction:
        raise ValueError("Saved policy instruction fields differ")
    return instruction


def check_runtime_instruction(source):
    data = yaml.safe_load((source / "task.yml").read_text())
    instruction = policy_instruction(data.get("evaluation", {}))
    rules = source / "rules.json"
    if instruction is not None and rules.is_file() and json.loads(rules.read_text()).get("instruction") != instruction:
        raise ValueError("Saved policy instruction and rules.json differ")
    return instruction
