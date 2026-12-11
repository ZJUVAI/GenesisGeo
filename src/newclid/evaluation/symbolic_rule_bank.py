"""Compile a frozen symbolic rule package in the evaluation forkserver."""

import hashlib
import os
from pathlib import Path

RULE_BANK = None
RULE_NAMES = frozenset()
COMPILE_PID = None
AUX_RULES = []
AUX_TOP_K = int(os.environ.get("NEWCLID_TIER2_AUX_TOP_K", "8"))
AUX_BRANCH_SECONDS = float(os.environ.get("NEWCLID_TIER2_AUX_BRANCH_SECONDS", "1.5"))

if filename := os.environ.get("NEWCLID_SYMBOLIC_RULE_BANK"):
    from newclid.api import DDAR

    payload = Path(filename).read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != os.environ["NEWCLID_SYMBOLIC_RULE_BANK_SHA256"]
    ):
        raise ValueError("Frozen symbolic rule bank changed")
    lines = [line.strip() for line in payload.decode().splitlines() if line.strip()]
    RULE_BANK = DDAR.compile_custom_theorems(lines)
    RULE_NAMES = frozenset(line.split("|", 1)[0] for line in lines)
    COMPILE_PID = os.getpid()

if aux_filename := os.environ.get("NEWCLID_TIER2_AUX_RULES"):
    from newclid.discovery_experimental.aux_rules import load_aux_rules

    AUX_RULES = load_aux_rules(Path(aux_filename))
