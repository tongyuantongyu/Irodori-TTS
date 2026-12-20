"""Versioned GPU profiles shared by online tuning and offline distribution."""

import json
import os
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

import torch

SCHEMA = 1
FIELDS = {
    "fp16": "m n k",
    "duration_readout": "rows d",
    "duration_modulation": "n",
    "attention": "batch time length heads encoder packed",
    "upsample": "batch time c stride wide",
    "conv": "batch time c dilation pointwise wide",
    "cublaslt": "m n k version",
    "mxfp8": "m n k",
    "w4a8": "m n k",
    "w4a16": "m n k",
    "swiglu": "rows",
    "mx_swiglu": "rows",
    "qk": "rows",
    "mod_norm": "rows",
    "int8_attention": "batch time length packed",
    "mx_attention": "batch time length packed",
    "snake": "rows c biased",
    "mx_center": "batch time c",
    "mx_pointwise": "batch time c",
    "mx_decoder": "batch time c dilation taps",
    "w4a8_decoder": "batch time c taps dilation restore",
}


@dataclass(frozen=True)
class Device:
    name: str
    sm: tuple[int, int]
    multiprocessors: int


@cache
def identify(device):
    p = torch.cuda.get_device_properties(device)
    return Device(p.name.removeprefix("NVIDIA "), (p.major, p.minor), p.multi_processor_count)


def dimensions(signature):
    op, *shape = signature
    return dict(zip(FIELDS[op].split(), shape, strict=True))


def _matches(value, condition):
    if isinstance(condition, list):
        lo, hi = condition
        return type(value) is int and (lo is None or value >= lo) and (hi is None or value <= hi)
    return type(value) is type(condition) and value == condition


def _validate(op, rule):
    fields = FIELDS[op].split()
    when, choice = rule["when"], rule["use"]
    if set(rule) != {"when", "use"} or not isinstance(when, dict) or when.keys() - set(fields):
        raise ValueError(f"Invalid match fields for {op}")
    for test in when.values():
        if isinstance(test, list):
            lo, hi = test
            if any(v is not None and type(v) is not int for v in test):
                raise ValueError("Expected integer range bounds")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("Reversed range")
        elif type(test) not in (int, bool):
            raise ValueError("Expected an integer, boolean or range")
    if isinstance(choice, list):
        if not choice or any(type(v) is not int for v in choice):
            raise ValueError("Expected an integer tuple")
    elif type(choice) not in (int, str):
        raise ValueError("Invalid kernel choice")
    if op == "cublaslt" and (
        type(when.get("version")) is not int
        or not isinstance(choice, list)
        or len(choice) != 4
        or any(not 0 <= v < 2**31 for v in choice)
    ):
        raise ValueError("cuBLASLt requires a library version, algorithm, tile, custom and stages")


def read_profile(path):
    try:
        doc = json.loads(path.read_text(encoding="utf8"))
        if doc["schema"] != SCHEMA:
            raise ValueError("Unknown schema version")
        gpu = doc["device"]
        device = Device(gpu["name"], tuple(gpu["sm"]), gpu["multiprocessors"])
        if (
            not isinstance(device.name, str)
            or not device.name
            or len(device.sm) != 2
            or any(type(v) is not int or v < 0 for v in device.sm)
            or type(device.multiprocessors) is not int
            or device.multiprocessors < 1
        ):
            raise ValueError("Invalid device")
        rules = doc["rules"]
        if not isinstance(rules, dict) or not rules:
            raise ValueError("Missing rules")
        for op, rows in rules.items():
            if op not in FIELDS or not isinstance(rows, list) or not rows:
                raise ValueError(f"Invalid operation {op}")
            for row in rows:
                _validate(op, row)
        return device, rules
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid profile {path}: {exc}") from exc


def registry(directory):
    if not directory.is_dir():
        raise ValueError(f"Missing tuning profile directory {directory}")
    result = {}
    for path in sorted(directory.glob("*.json")):
        device, rules = read_profile(path)
        if device in result:
            raise ValueError(f"Duplicate profile for {device} in {directory}")
        result[device] = rules
    return result


@cache
def _profiles():
    bundled = registry(Path(__file__).with_name("profiles"))
    directory = os.getenv("IRODORI_TUNING_DIR")
    custom = registry(Path(directory)) if directory else {}
    return custom, bundled


@cache
def lookup(device, signature, options=None):
    gpu = identify(device)
    values = dimensions(signature)
    op = signature[0]
    for profiles in _profiles():
        for rule in profiles.get(gpu, {}).get(op, ()):
            if all(_matches(values[k], v) for k, v in rule["when"].items()):
                choice = rule["use"]
                if isinstance(choice, list):
                    choice = tuple(choice)
                if options is None or choice in options:
                    return choice
    return None


def document(gpu, environment, entries):
    rules = {}
    for signature, choice in entries:
        rules.setdefault(signature[0], []).append({"when": dimensions(signature), "use": choice})
    if not rules:
        raise ValueError("No measured configurations for this device and software stack")
    return {"schema": SCHEMA, "device": asdict(gpu), "environment": environment, "rules": rules}
