"""F5 violation injection: seeded edits (swap, remove, insert) of a planogram at a 10-20% rate,
with ground-truth answers, plus the A5 scorer.

Convention: the ORIGINAL planogram describes the shelf as photographed. Editing the planogram
therefore creates known non-compliance:
  swap(a,b)  -> both edited slots should be reported 'misplaced'
  insert(X)  -> the inserted slot should be reported 'missing' (X is not on the shelf)
  remove(k)  -> the shelf has a product the planogram no longer lists -> reported as an 'extra'
"""
from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import dataclass, field

from .data import Planogram


@dataclass
class Injection:
    planogram: Planogram
    violated_slots: list[tuple[int, int, str]] = field(default_factory=list)  # (row, slot, expected_status)
    removed: list[tuple[int, str]] = field(default_factory=list)              # (row, label) -> expect extra
    unchanged_slots: list[tuple[int, int]] = field(default_factory=list)


def inject(plano: Planogram, rate: float, seed: int, catalogue: list[str],
           ops=("swap", "remove", "insert")) -> Injection:
    rng = random.Random(seed)
    # each row: list of [label, tag]; tag in {orig, swap, insert}
    rows = [[[lab, "orig"] for lab in r] for r in deepcopy(plano.rows)]
    removed: list[tuple[int, str]] = []
    n_target = max(1, round(rate * plano.n_slots))
    done, tries = 0, 0
    while done < n_target and tries < 50 * n_target:
        tries += 1
        op = rng.choice(list(ops))
        r = rng.randrange(len(rows))
        row = rows[r]
        orig = [k for k, (_, t) in enumerate(row) if t == "orig"]
        if op == "swap":
            pairs = [(a, b) for a in orig for b in orig if a < b and row[a][0] != row[b][0]]
            if not pairs:
                continue
            a, b = rng.choice(pairs)
            row[a][0], row[b][0] = row[b][0], row[a][0]
            row[a][1] = row[b][1] = "swap"
            done += 2
        elif op == "remove":
            if len(orig) < 2:
                continue
            k = rng.choice(orig)
            # only remove when neighbours differ, otherwise the gap is ambiguous (identical facing)
            left = row[k - 1][0] if k > 0 else None
            right = row[k + 1][0] if k + 1 < len(row) else None
            if row[k][0] in (left, right):
                continue
            removed.append((r, row.pop(k)[0]))
            done += 1
        elif op == "insert":
            k = rng.randrange(len(row) + 1)
            present = {lab for rr in rows for lab, _ in rr}
            cands = [c for c in catalogue if c not in present]
            if not cands:
                continue
            row.insert(k, [rng.choice(cands), "insert"])
            done += 1
    out = Injection(Planogram(plano.name + f"_inj{seed}", [[lab for lab, _ in r] for r in rows]))
    out.removed = removed
    for r, row in enumerate(rows):
        for s, (_, tag) in enumerate(row):
            if tag == "swap":
                out.violated_slots.append((r, s, "misplaced"))
            elif tag == "insert":
                out.violated_slots.append((r, s, "missing"))
            else:
                out.unchanged_slots.append((r, s))
    return out


def score_injection(inj: Injection, report) -> dict:
    """A5: share of injected violations detected, false-alarm rate on unchanged slots."""
    status = {(s.row, s.slot): s.status for s in report.slots}
    hit = sum(status.get((r, s)) not in (None, "correct") for r, s, _ in inj.violated_slots)
    extras = {}
    for e in report.extras:
        extras.setdefault(e["row"], []).append(e["observed"])
    # a removed product is flagged if it shows up as an extra, or is observed in a flagged slot
    # (remove next to insert collapses to one substitution in the alignment)
    flagged_obs = {}
    for s in report.slots:
        if s.status != "correct" and s.observed:
            flagged_obs.setdefault(s.row, []).append(s.observed)
    for r, lab in inj.removed:
        for pool in (extras, flagged_obs):
            if lab in pool.get(r, []):
                pool[r].remove(lab)
                hit += 1
                break
    total = len(inj.violated_slots) + len(inj.removed)
    fa = sum(status.get((r, s)) not in (None, "correct") for r, s in inj.unchanged_slots)
    return {"violations": total, "detected": hit, "unchanged": len(inj.unchanged_slots), "false_alarms": fa,
            "detection_rate": hit / total if total else 1.0,
            "false_alarm_rate": fa / len(inj.unchanged_slots) if inj.unchanged_slots else 0.0}
