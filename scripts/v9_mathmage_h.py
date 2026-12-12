"""MathMage-H: MathMage-D plus priced deep re-solves ("think harder") in its revision-phase menu (pure computation).

A deep re-solve asks the team's strongest member to solve the problem again, alone, at a higher reasoning effort, with
its stage-0 prompt. Its answer is an independent response of a new author whose ability theta_deep (per team and
effort), abstention rate and identity in the response model (its own, or its low-effort member's, which couples it to
that member's earlier answers through the frozen same-author correlation and collision terms) are fitted on the
fourth wave by scripts/v9_fit.py; everything else is MathMage-D's frozen artifact (program_v8/mathmage_d_artifact.json).

Policy: MathMage-16 runs unchanged to the price mu (MathMage-H's mu_H, chosen on the fourth wave by the knee rule as
mu_D was); then, while some option remains, the controller buys the option with the highest value of computation per
estimated dollar among MathMage-D's revisions (one member, or a round of the members not yet revised) and one deep
re-solve per effort level, if value >= epsilon and value per dollar >= mu; the answer is the posterior mode over
everything observed. With no deep option and mu = mu_D the policy is MathMage-D exactly (checked by scripts/v9_fit.py
on every development unit). Because a deep call's prompt holds only the problem (and the frozen
strategy cards), the call MathMage-H would buy is the recorded effort-control call of the same unit, charged at its
recorded cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Optional

from mathmage.analysis.frontier import stop_index
from mathmage.team.posterior import AgentProfile, Obs, PosteriorParams

import v8_mathmage_d as MD


@dataclass
class DeepParams(PosteriorParams):
    """The frozen posterior parameters plus deep-call authors: key -> {theta, a, abstain, identity}."""
    deep: dict = field(default_factory=dict)

    def identity(self, key: str) -> str:
        if key in self.deep:
            return self.deep[key]["identity"]
        return super().identity(key)

    def agent(self, key: str) -> AgentProfile:
        if key in self.deep:
            d = self.deep[key]
            return AgentProfile(theta=float(d["theta"]), a=float(d.get("a", 1.0)), abstain=float(d["abstain"]))
        return super().agent(key)


def with_deep(params: PosteriorParams, deep: dict) -> DeepParams:
    values = {f.name: getattr(params, f.name) for f in fields(PosteriorParams)}
    return DeepParams(**values, deep={k: dict(v) for k, v in deep.items()})


def state_h(record, params, k, fmt, order, revisions, deeps):
    """Posterior state after MathMage-16's first k actions and the purchases ``order`` = [("rev", i) | ("deep", e)]."""
    extra = [(revisions[x][0], revisions[x][1]) if kind == "rev" else (deeps[x][0], deeps[x][1]) for kind, x in order]
    s = MD.state_at(record, params, k, fmt, extra)
    obs = list(s["obs"])
    for (kind, _), (agent, _), lab in zip(order, extra, s["rev_labels"]):
        obs.append(MD.RevObs(agent, lab, s["shown"]) if kind == "rev" else Obs(agent, lab, 0.0))
    return s, obs


def mathmage_h(record, params: DeepParams, rev: MD.RevisionParams, mu: float, fmt: str, revisions: dict, deeps: dict,
               cost_estimate: dict, epsilon: float = 0.002, max_revisions: int = 3, mode: str = "both",
               efforts: Optional[tuple] = None):
    """Replay MathMage-H on one recorded unit.

    revisions: {member: (model_key, answer or None, cost_usd, correct)} (recorded debate + program first round);
    deeps: {effort: (deep_key, answer or None, cost_usd, correct)} (recorded effort-control calls);
    cost_estimate: {model_key or deep_key: frozen planning cost of one call}. efforts restricts the deep menu.
    Returns dict(correct, cost, k, bought=[("rev", i) | ("deep", effort)], confidence)."""
    deeps = {e: v for e, v in deeps.items() if efforts is None or e in efforts}
    steps = record.get("_graded_anytime") or record["meta"]["anytime"]
    k = stop_index([{**s, "chosen": s.get("chosen")} for s in steps], mu)
    cost = float(steps[k]["cost_usd"])
    post = MD.EchoPosterior(params, rev)
    order: list[tuple] = []
    while True:
        s, obs = state_h(record, params, k, fmt, order, revisions, deeps)
        res = post.compute(obs, s["evidence"], s["C"], selectable=s["selectable"])
        bought_rev = [x for kind, x in order if kind == "rev"]
        bought_deep = {x for kind, x in order if kind == "deep"}
        options = []
        if len(bought_rev) < max_revisions:
            left = [i for i in sorted(revisions) if i not in bought_rev]
            if mode in ("single", "both"):
                for i in left:
                    agent = revisions[i][0]
                    options.append(([("rev", i)], post.voc_revise(obs, s["evidence"], s["C"], agent, s["shown"], res),
                                    cost_estimate[agent]))
            if mode in ("round", "both") and len(left) > 1:
                agents = [revisions[i][0] for i in left]
                options.append(([("rev", i) for i in left],
                                post.voc_round(obs, s["evidence"], s["C"], agents, s["shown"], res),
                                sum(cost_estimate[a] for a in agents)))
            if mode == "round" and len(left) == 1:
                agent = revisions[left[0]][0]
                options.append(([("rev", left[0])], post.voc_revise(obs, s["evidence"], s["C"], agent, s["shown"], res),
                                cost_estimate[agent]))
        for effort in sorted(deeps):
            if effort in bought_deep:
                continue
            agent = deeps[effort][0]
            options.append(([("deep", effort)], post.voc_sample(obs, s["evidence"], s["C"], agent, 0.0, res),
                            cost_estimate[agent]))
        best, best_ratio, best_voc = None, -1.0, 0.0
        for chosen, voc, est in options:              # highest value per dollar; ties go to the earlier option
            ratio = voc / max(est, 1e-9)
            if ratio > best_ratio + 1e-12:
                best, best_ratio, best_voc = chosen, ratio, voc
        if best is None or best_voc < epsilon or best_ratio < mu:
            break
        for kind, x in best:
            order.append((kind, x))
            cost += float(revisions[x][2] if kind == "rev" else deeps[x][2])
    s, obs = state_h(record, params, k, fmt, order, revisions, deeps)
    res = post.compute(obs, s["evidence"], s["C"], selectable=s["selectable"])
    right = set()
    grades = record.get("_grades") or {}
    for c, lab in zip(s["pool"], s["labels"]):
        if grades.get(c["id"], {}).get("correct"):
            right.add(lab)
    for (kind, x), lab in zip(order, s["rev_labels"]):
        if lab >= 0 and (revisions[x][3] if kind == "rev" else deeps[x][3]):
            right.add(lab)
    return {"correct": float(res.best in right), "cost": cost, "k": k, "bought": order,
            "confidence": res.confidence, "base_correct": bool(steps[k]["correct"])}


def deep_terms(record, params, fmt, deep_agent, deep_answer, deep_correct):
    """(stage-0 state with the deep answer clustered in, the deep answer's label, the truth label) for fitting."""
    s = MD.state_at(record, params, 0, fmt, [(deep_agent, deep_answer)])
    grades = record.get("_grades") or {}
    truth = None
    for c, lab in zip(s["pool"], s["labels"]):
        if grades.get(c["id"], {}).get("correct"):
            truth = lab
    lab = s["rev_labels"][0]
    if truth is None and lab >= 0 and deep_correct:
        truth = lab
    return s, lab, truth
