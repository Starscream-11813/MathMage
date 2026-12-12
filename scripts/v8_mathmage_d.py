"""MathMage-D: MathMage-16 plus priced peer revision, weighed with an echo-aware likelihood (driver-side; no package edits).

A peer revision shows member i its teammates' stage-0 solutions and the coder's program (the debate + program round-2
prompt of scripts/v7_parity.py) and asks it to revise once.  The revised answer is NOT independent of what it was
shown, so the frozen sequential-cluster posterior (mathmage/team/posterior.py, model v3) is extended by one response
type, RevObs, with three parameters per team:

    under truth hypothesis h, with S the answer clusters shown to the reviser,
      P(correct)          = sigma(a (theta_i + d_plus  - b))   if h is a shown cluster
                          = sigma(a (theta_i + d_minus - b))   otherwise (the truth was not shown)
      if wrong: joins each shown wrong cluster with odds k_echo / (1 - k_echo), any other existing wrong cluster with
      the frozen kappa / kappa_same odds, or names a new wrong answer with odds 1;
      no same-author beta-Bernoulli reinforcement (the echo term carries the dependence on the reviser's own answer).

With no RevObs the posterior reduces exactly to the frozen model, so MathMage-16's decisions are unchanged.  The
predictive used for the value of computation of a revision uses exactly the same transitions as the update, so the
one-step VOC stays coherent within the model (Proposition 3 of the paper).

Policy (replayable from recorded runs): MathMage-16 runs unchanged to its frozen price mu*; then, while some member has
not revised, the controller buys the revision with the highest VOC per (estimated) dollar if VOC >= epsilon and
VOC / cost >= mu*; the answer is the posterior mode over everything observed.  Every recorded debate + program
round-2 call is an exact realization of a revision, so the policy is replayed on recorded calls at their recorded cost.

This module is pure computation (numpy/scipy + the frozen posterior and grader); it makes no API call.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from mathmage.analysis.frontier import stop_index
from mathmage.grading.equiv import cluster
from mathmage.team.posterior import Evidence, Obs, PosteriorParams, PosteriorResult, TeamPosterior

TOOL_PHASES = {"tool_forward", "verify_forward", "tool_alt"}
ACTION_PHASES = {"sample": {"sample"}, "tool_alt": {"tool_alt"}, "diversify": {"method_diversification"},
                 "coach": {"coached_solve", "open_discussion"}, "review": {"rebuttal_revision"}, "judge": set()}
LIMIT_ERROR = "team call limit reached"


# ============================================================================ revision parameters and observations
@dataclass(frozen=True)
class RevisionParams:
    d_plus: float
    d_minus: float
    k_echo: float

    def to_dict(self):
        return {"d_plus": self.d_plus, "d_minus": self.d_minus, "k_echo": self.k_echo}

    @classmethod
    def from_vector(cls, x):
        return cls(float(x[0]), float(x[1]), float(expit(x[2])))


@dataclass(frozen=True)
class RevObs:
    """A peer-revised answer by ``agent`` (cluster -1 = no usable answer) after seeing clusters ``shown``."""
    agent: str
    cluster: int
    shown: frozenset


class EchoPosterior(TeamPosterior):
    """The frozen posterior plus RevObs; identical to TeamPosterior when no RevObs is present."""

    def __init__(self, params: PosteriorParams, rev: Optional[RevisionParams] = None):
        super().__init__(params)
        self.rev = rev

    # ---- transitions shared by the update and the predictive
    def _rev_correct(self, agent, h, shown, C):
        prof = self.params.agent(agent)
        lift = self.rev.d_plus if (h != C and h in shown) else self.rev.d_minus
        return expit(prof.a * (prof.theta + lift - self.grid) - np.log(self.params.none_weight))

    def _rev_wrong(self, agent, h, members, shown, kappa, kappa_same):
        identity = self.params.identity(agent)
        echo = self.rev.k_echo / (1 - self.rev.k_echo)
        odds = {}
        for c, agents in members.items():
            if c == h:
                continue
            if c in shown:
                odds[c] = echo
            else:
                same = any(self.params.identity(a) == identity for a in agents)
                k = kappa_same if same else kappa
                odds[c] = k / (1 - k)
        z = 1.0 + sum(odds.values())
        return {c: x / z for c, x in odds.items()}, 1.0 / z

    def _sequence(self, obs, C, kappa, kappa_same):
        logjoint = np.full((C + 1, len(self.grid)), -np.inf)
        logjoint[C] = self.log_prior_b
        members: dict[int, list[str]] = {}
        for o in obs:
            abstain = self.params.agent(o.agent).abstain
            if o.cluster == -1:
                logjoint += np.log(max(abstain, 1e-300))
                continue
            new = o.cluster not in members
            rev = isinstance(o, RevObs)
            nxt = np.full_like(logjoint, -np.inf)
            for h in [*members, C]:
                if rev:
                    p = self._rev_correct(o.agent, h, o.shown, C)
                    wrong, fresh = self._rev_wrong(o.agent, h, members, o.shown, kappa, kappa_same)
                else:
                    p = self._correct_prob(o.agent, o.lift_under(h), h, members)
                    wrong, fresh = self._wrong_distribution(o.agent, h, members, kappa, kappa_same)
                p = np.clip(p, 1e-15, 1 - 1e-15)
                old = logjoint[h] + np.log(max(1 - abstain, 1e-300))
                if new:
                    if h == C:
                        nxt[o.cluster] = np.logaddexp(nxt[o.cluster], old + np.log(p))
                    nxt[h] = np.logaddexp(nxt[h], old + np.log1p(-p) + np.log(fresh))
                elif h == o.cluster:
                    nxt[h] = old + np.log(p)
                elif wrong.get(o.cluster, 0) > 0:
                    nxt[h] = old + np.log1p(-p) + np.log(wrong[o.cluster])
            logjoint = nxt
            members.setdefault(o.cluster, []).append(o.agent)
        return logjoint

    def compute(self, observations, evidence=(), n_clusters=None, *, selectable=None):
        obs = list(observations)
        C = n_clusters if n_clusters is not None else max((o.cluster for o in obs), default=-1) + 1
        selectable = frozenset(selectable) if selectable is not None else None
        evidence_loglik = sum((self._evidence_loglik(e, C) for e in evidence), np.zeros(C + 1))
        stacked = np.stack([lw + self._sequence(obs, C, k, ks) + evidence_loglik[:, None]
                            for lw, k, ks in self.components()])
        z = logsumexp(stacked)
        if not np.isfinite(z):
            raise ValueError("observations have zero probability under the response model")
        parts = np.exp(stacked - z)
        joint = parts.sum(axis=0)
        q_h = joint.sum(axis=1)
        return PosteriorResult(q=q_h[:C], q_none=float(q_h[C]), grid=self.grid, joint=joint, log_marginal=float(z),
                               parts=parts, selectable=selectable)

    # ---- predictive and value of computation of one revision
    def revision_outcomes(self, result, agent, shown, C, members):
        """Exact predictive of one revision: [(cluster or C for a new answer or -1 for no answer, probability)]."""
        probs = np.zeros(C + 1)
        for joint, (_, kappa, kappa_same) in zip(result.parts, self.components()):
            for h in range(C + 1):
                p = self._rev_correct(agent, h, shown, C)
                probs[h if h < C else C] += float((joint[h] * p).sum())
                wrong, fresh = self._rev_wrong(agent, h, members, shown, kappa, kappa_same)
                mass = float((joint[h] * (1 - p)).sum())
                for c, prob in wrong.items():
                    probs[c] += mass * prob
                probs[C] += mass * fresh
        a = self.params.agent(agent).abstain
        return [(c, float((1 - a) * x)) for c, x in enumerate(probs)] + [(-1, a)]

    def voc_revise(self, obs, evidence, C, agent, shown, result=None, selectable=None):
        return self.voc_round(obs, evidence, C, [agent], shown, result, selectable, prune=0.0)

    def voc_round(self, obs, evidence, C, agents, shown, result=None, selectable=None, prune=1e-3):
        """Value of computation of revising every agent in ``agents`` (one round, bought as one action).

        Exact joint predictive by sequential enumeration (each revision's predictive conditions on the earlier ones,
        exactly as the sequential update does).  Branches with probability below ``prune`` are scored at the current
        confidence, which can only under-state the value (a Bayesian never expects to lose by observing)."""
        result = result or self.compute(obs, evidence, C, selectable=selectable)

        def expected(obs_now, C_now, res_now, depth):
            if depth == len(agents):
                return res_now.confidence
            members: dict[int, list[str]] = {}
            for o in obs_now:
                if o.cluster >= 0:
                    members.setdefault(o.cluster, []).append(o.agent)
            total, pruned = 0.0, 0.0
            for c, prob in self.revision_outcomes(res_now, agents[depth], shown, C_now, members):
                if prob <= 0:
                    continue
                if prob < prune:
                    pruned += prob
                    continue
                eligible = None if res_now.selectable is None else (res_now.selectable | ({c} if c >= 0 else set()))
                nxt_obs = obs_now + [RevObs(agents[depth], c, shown)]
                nxt_C = C_now + 1 if c == C_now else C_now
                nxt = self.compute(nxt_obs, evidence, nxt_C, selectable=eligible)
                total += prob * expected(nxt_obs, nxt_C, nxt, depth + 1)
            return total + pruned * res_now.confidence

        return max(0.0, expected(list(obs), C, result, 0) - result.confidence)


# ============================================================================ reconstructing a recorded run's state
def _agent_key(c):
    return "tool" if c.get("phase") in TOOL_PHASES else c["model_key"]


def _usable(c):
    return c.get("valid", True) and c.get("answer") is not None


def segment(record):
    """Stage-0 candidates and, per logged policy action, the candidates and evidence it produced.

    Returns (stage0_ids, steps) where steps[i] = {'kind', 'created': [ids], 'evidence': [(kind, target_id, options)],
    'coach_source': {coached_id: tutor_candidate_id}}.  Raises if the trace and the candidate list disagree.
    """
    cands = [c for c in record["candidates"] if c.get("error") != LIMIT_ERROR]
    stage0 = [c["id"] for c in cands if c["id"].startswith("s0-")]
    later = [c for c in cands if not c["id"].startswith("s0-")]
    member_ids = {c["member"]: c for c in cands if c["id"].startswith("s0-") and not c["id"].endswith("tool")}
    order = [c["id"] for c in cands]
    trace = record.get("trace") or []
    steps, pos = [], 0
    actions = [i for i, ev in enumerate(trace) if ev.get("event") == "policy_action"]
    for n, idx in enumerate(actions):
        ev = trace[idx]
        end = actions[n + 1] if n + 1 < len(actions) else len(trace)
        events = trace[idx + 1:end]
        kind = ev["kind"]
        created, evidence, source = [], [], {}
        phases = ACTION_PHASES[kind]
        # A coach action creates a re-solve only if its hint was delivered; a review creates a revision only if the
        # objection allowed one.  The logged events decide, so a later action's candidate is never misattributed.
        expected = None
        if kind == "coach":
            hint = next((e for e in events if e.get("event") == "hint"), None)
            if hint is not None:
                expected = 1 if (hint.get("audit") or {}).get("accepted") else 0
        elif kind == "review":
            review = next((e for e in events if e.get("event") == "review"), None)
            if review is not None:
                expected = 1 if review.get("revision_allowed") else 0
        while pos < len(later) and later[pos].get("phase") in phases and (expected is None or len(created) < expected):
            created.append(later[pos]["id"])
            pos += 1
            if kind in ("sample", "tool_alt", "coach", "review"):
                break               # each of these creates at most one candidate
        for e in events:
            if e.get("event") == "judge" and e.get("valid_choice"):
                opts = list(e["options"])
                choice = (e.get("verdict") or {}).get("choice")
                evidence.append(("judge_pick", opts[int(choice) - 1], tuple(opts)))
            elif e.get("event") == "review":
                evidence.append((e["evidence"], e["candidate_id"], ()))
        if kind == "coach" and created:
            hint = next((e for e in events if e.get("event") == "hint"), None)
            tutor = hint["tutor"] if hint else None
            made = order.index(created[0])
            tutor_cands = [c for c in cands[:made] if c.get("member") == tutor and c.get("phase") not in TOOL_PHASES]
            if tutor_cands:
                source[created[0]] = tutor_cands[-1]["id"]
        steps.append({"kind": kind, "created": created, "evidence": evidence, "coach_source": source})
    if pos != len(later):
        raise ValueError(f"{record.get('item_id')}: {len(later) - pos} candidates not assigned to a logged action")
    return stage0, steps


def state_at(record, params: PosteriorParams, k: int, fmt: str, extra: Iterable[tuple] = ()):
    """The engine's posterior state after the first k logged actions (k = 0: stage 0), plus optional extra revision
    responses ``extra`` = [(agent, answer)] appended at the end (each a RevObs that saw the stage-0 pool).

    Returns dict(obs, evidence, C, labels: {candidate id or 'rev<i>': label}, shown, selectable)."""
    stage0, steps = segment(record)
    by_id = {c["id"]: c for c in record["candidates"]}
    keep = list(stage0)
    evidence_records, coach_source = [], {}
    for s in steps[:k]:
        keep += s["created"]
        evidence_records += s["evidence"]
        coach_source.update(s["coach_source"])
    order = [c["id"] for c in record["candidates"]]
    keep.sort(key=order.index)
    included = [by_id[i] for i in keep]
    pool = [c for c in included if _usable(c)]
    extra = list(extra)
    answers = [c["answer"] for c in pool] + [a for _, a in extra if a is not None]
    labels_all = cluster(answers, fmt) if answers else []
    label_of = {c["id"]: lab for c, lab in zip(pool, labels_all)}
    lift = params.lift
    obs = []
    for c in included:
        lab = label_of.get(c["id"], -1)
        if c.get("phase") in TOOL_PHASES and lab < 0:
            continue
        phase = c.get("phase")
        source, source_lift, value = -1, None, 0.0
        if phase == "coached_solve":
            value = lift["coached_wrong"]
            if c["id"] in coach_source:
                source = label_of.get(coach_source[c["id"]], -1)
                source_lift = lift["coached_right"] if source >= 0 else None
        elif phase == "open_discussion":
            value = lift.get("discussion", 0.0)
        elif phase == "method_diversification":
            value = lift.get("diversify", 0.0)
        elif phase == "rebuttal_revision":
            value = lift.get("revision", 0.0)
        obs.append(Obs(_agent_key(c), lab, value, source, source_lift))
    evidence = []
    for kind, target, options in evidence_records:
        if target not in label_of:
            continue
        if kind == "judge_pick":
            opts = tuple(sorted({label_of[o] for o in options if o in label_of}))
            evidence.append(Evidence(kind, label_of[target], opts))
        else:
            evidence.append(Evidence(kind, label_of[target]))
    for c in pool:
        ev = c.get("evidence") or {}
        if ev.get("source") == "certificate_program":
            if ev.get("status") == "failed":
                evidence.append(Evidence("check_failed", label_of[c["id"]]))
            elif ev.get("status") == "partial":
                evidence.append(Evidence("check_passed", label_of[c["id"]]))
    shown = frozenset(label_of[i] for i in stage0 if i in label_of)
    rest = labels_all[len(pool):]
    rev_labels, j = [], 0
    for agent, answer in extra:
        if answer is None:
            rev_labels.append(-1)
        else:
            rev_labels.append(rest[j])
            j += 1
    C = max(labels_all, default=-1) + 1
    selectable = {label_of[c["id"]] for c in included if c["id"] in label_of} | {l for l in rev_labels if l >= 0}
    return {"obs": obs, "evidence": evidence, "C": C, "label_of": label_of, "shown": shown,
            "rev_labels": rev_labels, "selectable": selectable, "pool": pool, "labels": labels_all}


def check_reconstruction(record, params: PosteriorParams, fmt: str, tol: float = 1e-7):
    """Max |q - logged q| over every logged step (the engine's own posterior)."""
    post = TeamPosterior(params)
    worst = 0.0
    for k, step in enumerate(record["meta"]["anytime"]):
        s = state_at(record, params, k, fmt)
        res = post.compute(s["obs"], s["evidence"], s["C"], selectable=s["selectable"])
        logged = np.asarray(step["q"], dtype=float)
        if len(logged) != len(res.q):
            return float("inf")
        worst = max(worst, float(np.max(np.abs(res.q - logged))) if len(logged) else 0.0,
                    abs(res.q_none - float(step["q_none"])))
    return worst


# ============================================================================ the MathMage-D policy on one unit
def mathmage_d(record, params: PosteriorParams, rev: RevisionParams, mu: float, fmt: str, revisions: dict,
               cost_estimate: dict, epsilon: float = 0.002, max_revisions: int = 3, member_keys: Optional[list] = None,
               mode: str = "both"):
    """Replay MathMage-D on one recorded unit.

    record: MathMage-16 agent record (maximal run) with '_grades' (candidate_grades) and '_graded_anytime' (the graded
    record's anytime list, which carries per-step correctness) attached; revisions: {member index: (model_key, answer
    or None, cost_usd, correct)} from the recorded debate + program round 2; cost_estimate: {model_key: frozen planning
    cost of one revision}.  Returns dict(correct, cost, k, bought=[member indices], confidence).
    """
    steps = record.get("_graded_anytime") or record["meta"]["anytime"]
    k = stop_index([{**s, "chosen": s.get("chosen")} for s in steps], mu)
    base_cost = float(steps[k]["cost_usd"])
    post = EchoPosterior(params, rev)
    bought: list[int] = []
    cost = base_cost
    while len(bought) < max_revisions:
        extra = [(revisions[i][0], revisions[i][1]) for i in bought]
        s = state_at(record, params, k, fmt, extra)
        obs = s["obs"] + [RevObs(a, lab, s["shown"]) for (a, _), lab in zip(extra, s["rev_labels"])]
        res = post.compute(obs, s["evidence"], s["C"], selectable=s["selectable"])
        left = [i for i in sorted(revisions) if i not in bought]
        options = []                                       # (members bought together, voc, estimated cost)
        if mode in ("single", "both"):
            for i in left:
                agent = revisions[i][0]
                options.append(([i], post.voc_revise(obs, s["evidence"], s["C"], agent, s["shown"], res),
                                cost_estimate[agent]))
        if mode in ("round", "both") and len(left) > 1:
            agents = [revisions[i][0] for i in left]
            options.append((left, post.voc_round(obs, s["evidence"], s["C"], agents, s["shown"], res),
                            sum(cost_estimate[a] for a in agents)))
        if mode == "round" and len(left) == 1:
            agent = revisions[left[0]][0]
            options.append((left, post.voc_revise(obs, s["evidence"], s["C"], agent, s["shown"], res),
                            cost_estimate[agent]))
        best, best_ratio, best_voc = None, -1.0, 0.0
        for members, voc, est in options:            # highest value per dollar; ties go to the cheaper action
            ratio = voc / max(est, 1e-9)
            if ratio > best_ratio + 1e-12:
                best, best_ratio, best_voc = members, ratio, voc
        if best is None or best_voc < epsilon or best_ratio < mu:
            break
        for i in best:
            bought.append(i)
            cost += float(revisions[i][2])
    extra = [(revisions[i][0], revisions[i][1]) for i in bought]
    s = state_at(record, params, k, fmt, extra)
    obs = s["obs"] + [RevObs(a, lab, s["shown"]) for (a, _), lab in zip(extra, s["rev_labels"])]
    res = post.compute(obs, s["evidence"], s["C"], selectable=s["selectable"])
    pick = res.best
    right = set()
    grades = record.get("_grades") or {}
    for c, lab in zip(s["pool"], s["labels"]):
        if grades.get(c["id"], {}).get("correct"):
            right.add(lab)
    for i, lab in zip(bought, s["rev_labels"]):
        if lab >= 0 and revisions[i][3]:
            right.add(lab)
    return {"correct": float(pick in right), "cost": cost, "k": k, "bought": bought, "confidence": res.confidence,
            "base_correct": bool(steps[k]["correct"]), "base_cost": base_cost}


# ============================================================================ calibration (supervised, labels known)
def calibration_terms(record, params: PosteriorParams, fmt: str, revisions: dict, correct_answer_labels=None):
    """(stage-0 obs, revision (agent, answer) list, truth label among the joint clusters) for one calibration unit."""
    extra = [(revisions[i][0], revisions[i][1]) for i in sorted(revisions)]
    s = state_at(record, params, 0, fmt, extra)
    grades = record.get("_grades") or {}
    truth = None
    for c, lab in zip(s["pool"], s["labels"]):
        if grades.get(c["id"], {}).get("correct"):
            truth = lab
    for i, lab in zip(sorted(revisions), s["rev_labels"]):
        if lab >= 0 and revisions[i][3]:
            truth = lab if truth is None else truth
    return s, truth


PRIOR_SD = 2.0      # weak N(0, 2^2) priors on d_plus, d_minus and logit(k_echo): centred on "no lift" and k_echo = 1/2


def conditional_nll(x, units, params: PosteriorParams, prior_sd: Optional[float] = PRIOR_SD):
    rev = RevisionParams.from_vector(x)
    post = EchoPosterior(params, rev)
    total = 0.0 if not prior_sd else float(np.sum(np.asarray(x, dtype=float) ** 2)) / (2 * prior_sd ** 2)
    for s, truth, revs in units:
        obs0 = s["obs"]
        C = s["C"]
        robs = [RevObs(a, lab, s["shown"]) for (a, _), lab in zip(revs, s["rev_labels"])]
        C0 = max([o.cluster for o in obs0 if o.cluster >= 0], default=-1) + 1
        full = np.stack([lw + post._sequence(obs0 + robs, C, k, ks) for lw, k, ks in post.components()])
        base = np.stack([lw + post._sequence(obs0, C0, k, ks) for lw, k, ks in post.components()])
        h = C if truth is None else truth
        h0 = h if h < C0 else C0
        total -= logsumexp(full[:, h, :]) - logsumexp(base[:, h0, :])
    return total


def fit_revision(units, params: PosteriorParams, x0=(0.0, 0.0, 0.0), maxiter=300, prior_sd: Optional[float] = PRIOR_SD):
    """MAP fit of (d_plus, d_minus, logit k_echo) by the conditional likelihood of the revisions given the stage-0
    pool and the truth, with weak independent N(0, prior_sd^2) priors (None: maximum likelihood)."""
    x0 = np.asarray(x0, dtype=float)
    simplex = np.vstack([x0] + [x0 + np.eye(3)[j] for j in range(3)])   # unit steps (a zero start would collapse it)
    fit = minimize(conditional_nll, x0=x0, args=(units, params, prior_sd), method="Nelder-Mead",
                   options={"maxiter": maxiter, "xatol": 0.01, "fatol": 0.02, "initial_simplex": simplex})
    return RevisionParams.from_vector(fit.x), float(fit.fun) / max(len(units), 1)
