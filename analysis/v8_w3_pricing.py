"""W3 (review response; no API calls): does the full posterior price scaffolds better than its weighted-vote case?

The fourth wave's non-adaptive VOC sweep (runs/live_20261018/program_v6/<package>/mech) ran, from every recorded
stage-0 state, one fresh attempt per member, an alternative program, a diversified re-solve, the frozen posterior's
best-valued review, its judge and a crossed hint trial, each as a separate branch with its own post-branch state. This
script re-values every state's recorded action menu under three response models that share every other frozen
parameter (evidence and judge likelihoods, scaffold lifts, abstention, hint acceptance, cost estimates and caps):

  FULL  the frozen team posterior (difficulty prior, same-author correlation rho, trap type, kappa_same);
  WV    its weighted-vote special case: rho = 0, no trap type, kappa_same = kappa and a point-mass difficulty, with
        each author's ability set to the logit of its marginal accuracy under the fitted difficulty prior;
  P2    Proposition 2's closed form on WV's abilities: a uniform prior over M answers with wrong votes spread uniformly
        over the other M - 1, M - 1 = (1 - kappa) / kappa (a wrong vote names a given wrong answer at the fitted
        collision odds), log-odds weights log((M - 1) p / (1 - p)), the M - C unseen answers keep the unseen-truth
        mass, and the same evidence likelihoods. Its predictive and its update use the same transitions.

Each model takes its own first purchase exactly as Policy.choose does (highest VOC per estimated dollar, ties to the
cheaper action and then to menu order; caps, the value floor epsilon and the price mu). A purchase is scored only when
the sweep ran that exact scaffold: a fresh attempt (first draw), the alternative program and the diversified re-solve
always; a review only for the reviewer and cluster the sweep ran; the judge with the same options; a hint only when
the trial crossed the same solver and tutor at the deployed first-hint level ("strategic"; any level as a
sensitivity). Realizability depends only on the stage-0 state and the hash-drawn trial design, never on an outcome,
so paired contrasts on the states where both purchases were realized compare like with like. After a purchase each
model answers with its own posterior pick on the recorded post-branch state, graded by the frozen grader. Costs are
the branch's recorded resource costs without the trial-only residual hint audit (the deployed screen is structural).

    python analysis/run_audited.py analysis/v8_w3_pricing.py extract --package lane      # replay + grading (~10 min)
    python analysis/run_audited.py analysis/v8_w3_pricing.py extract --package sat26
    python analysis/v8_w3_pricing.py report                                             # bootstrap, tables (no grading)

extract writes results/tables/v8_w3_pricing_states_<package>.json (one row per state; it must run under the grading
audit's equivalence, analysis/grading_audit.py); report writes results/tables/v8_w3_pricing.{json,md}. Unit = recorded state; the open
roster's all-correct states carry their inverse sampling weight (4), as in S9; intervals are problem-family-clustered
bootstraps with the paper's resampler (analysis/v6_results._cluster_mean, 2,000 draws, seed 0).
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "tables"
PACKAGES = ("lane", "sat26")
TEAM = {"lane": "open-weight team (3 x gpt-oss-120b)", "sat26": "2026 team (GPT-5-mini, Haiku 4.5, DeepSeek-V3)"}
MODELS = ("FULL", "WV", "P2")       # reported in the tables
ALL_MODELS = MODELS + ("WVk",)      # WVk: WV with the trap mixture's marginal collision rate (robustness)
DEPLOYED_FIRST_HINT = "strategic"     # engine._act_coach: HINT_LEVELS[0] for a solver's first hint
DRAWS = 2000
JOINED = "alt joins the stage-0 program's cluster"
TRAP_MARGINAL = "trap-mixture marginal (1 - pi) kappa_same + pi max(kappa_same, kappa_trap)"


def states_path(package):
    return OUT / f"v8_w3_pricing_states_{package}.json"


# ============================================================================= extract (guarded, package copy)
def load_fit(package):
    """scripts/v6_fit.py (and through it the frozen v6 driver) with --package fixed at import, as v6_lifts.py does."""
    argv = sys.argv
    sys.argv = [argv[0], "--package", package]
    try:
        spec = importlib.util.spec_from_file_location("v6_fit", REPO / "scripts" / "v6_fit.py")
        fit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fit)
    finally:
        sys.argv = argv
    return fit


def extract(package, limit=None):
    fit = load_fit(package)
    F6 = fit.F6
    import mathmage.grading.equiv as EQ
    if getattr(EQ.exact_correct, "__name__", "") != "robust_exact_correct":
        raise SystemExit("extract grades fresh-set answers: run it under the grading audit's equivalence, e.g.\n"
                         f"  python analysis/run_audited.py analysis/v8_w3_pricing.py extract --package {package}")
    from scipy.special import expit, logit, logsumexp
    from mathmage.experiments.artifacts import file_digest, read_frozen, read_record
    from mathmage.team.policy import Action, Policy, PolicyConfig
    from mathmage.team.posterior import AgentProfile, Evidence, Obs, PosteriorParams, PosteriorResult, TeamPosterior

    started = time.time()
    plan = F6.load_plan(package)                       # verifies the frozen code, data, artifact and schedule hashes
    frozen = read_frozen(F6.SPECS[package]["artifact"], live=True)
    full = PosteriorParams.from_dict(frozen["posterior_params"])
    policy_settings = F6.frozen_policy(package)
    cfg = PolicyConfig(mu=0.0, epsilon=float(policy_settings["voc_epsilon"]),
                       max_actions=int(policy_settings["max_policy_actions"]),
                       max_item_cost_usd=float(policy_settings["max_item_cost_usd"]))
    max_calls = int(policy_settings["max_calls"])

    def weighted_vote_params(params):
        """rho = 0, no trap type, kappa_same = kappa, point-mass difficulty at each author's marginal accuracy."""
        out = copy.deepcopy(params)
        nodes, weights = np.polynomial.hermite_e.hermegauss(params.grid)
        b, w = params.b_mean + params.b_sd * nodes, weights / weights.sum()
        out.agents = {key: AgentProfile(theta=float(logit(float((w * expit(prof.a * (prof.theta - b))).sum()))),
                                        a=1.0, abstain=prof.abstain) for key, prof in params.agents.items()}
        out.b_mean, out.b_sd = 0.0, 1e-6              # TeamPosterior requires b_sd > 0
        out.same_agent_correlation, out.trap_weight, out.kappa_same = 0.0, 0.0, out.kappa
        return out

    class Prop2Posterior(TeamPosterior):
        """Proposition 2: independent votes, known competences, a uniform prior over M answers, wrong votes uniform
        over the other M - 1. The posterior over the C observed answers and the M - C unseen ones is exact; the
        unseen answers share index C (the 'truth not yet seen' hypothesis). Lifts and evidence enter as in WV."""

        def __init__(self, params, M):
            super().__init__(params)
            self.M = float(M)

        def _pp(self, agent, lift):
            prof = self.params.agent(agent)
            return float(np.clip(expit(prof.a * (prof.theta + lift - self.params.b_mean)), 1e-12, 1 - 1e-12))

        def compute(self, observations, evidence=(), n_clusters=None, *, selectable=None):
            obs = list(observations)
            C = n_clusters if n_clusters is not None else max((o.cluster for o in obs), default=-1) + 1
            if self.M - C <= 0:
                raise ValueError("Proposition 2 needs more possible answers than observed clusters")
            selectable = frozenset(selectable) if selectable is not None else None
            logw = np.zeros(C + 1)
            for o in obs:
                if o.cluster < 0:
                    continue                           # abstention is independent of the truth
                for h in range(C + 1):
                    p = self._pp(o.agent, o.lift_under(h))
                    logw[h] += np.log(p) if h == o.cluster else np.log((1 - p) / (self.M - 1))
            logw[C] += np.log(self.M - C)
            for e in evidence:
                logw = logw + self._evidence_loglik(e, C)
            z = logsumexp(logw)
            q = np.exp(logw - z)
            return PosteriorResult(q=q[:C], q_none=float(q[C]), grid=np.zeros(1), joint=q[:, None],
                                   log_marginal=float(z), parts=None, selectable=selectable)

        def sample_outcomes(self, result, agent, lift, C, clusters_agents, source=-1, source_lift=None):
            modeled = Obs(agent, -1, lift, source, source_lift)
            q = result.joint[:, 0]
            probs = np.zeros(C + 1)
            for h in range(C + 1):
                p = self._pp(agent, modeled.lift_under(h))
                for c in range(C):
                    probs[c] += q[h] * (p if c == h else (1 - p) / (self.M - 1))
                probs[C] += q[h] * ((p + (1 - p) * (self.M - C - 1) / (self.M - 1)) if h == C
                                    else (1 - p) * (self.M - C) / (self.M - 1))
            a = self.params.agent(agent).abstain
            return [(c, float((1 - a) * prob)) for c, prob in enumerate(probs)] + [(-1, a)]

        def success_probability(self, result, agent, lift, clusters_agents, source=-1, source_lift=None):
            modeled = Obs(agent, -1, lift, source, source_lift)
            q = result.joint[:, 0]
            return float(sum(q[h] * self._pp(agent, modeled.lift_under(h)) for h in range(len(q))))

    wv = weighted_vote_params(full)
    M = 1.0 + (1.0 - wv.kappa) / wv.kappa
    # robustness: WV with the trap mixture's marginal collision rate (FULL's ordinary kappa is fitted beside a trap type)
    wvk = copy.deepcopy(wv)
    wvk.kappa = wvk.kappa_same = float((1 - full.trap_weight) * full.kappa + full.trap_weight * full.kappa_trap)
    params = {"FULL": full, "WV": wv, "P2": wv, "WVk": wvk}
    posteriors = {"FULL": TeamPosterior(full), "WV": TeamPosterior(wv), "P2": Prop2Posterior(wv, M),
                  "WVk": TeamPosterior(wvk)}
    policies = {}
    for name in ALL_MODELS:
        policies[name] = Policy(params[name], cfg)
        policies[name].posterior = posteriors[name]    # Policy.score only calls voc_sample / voc_evidence / voc_judge

    memo = {}

    def grade(item_id, answer):
        if not answer:
            return False
        key = (item_id, answer)
        if key not in memo:
            memo[key] = bool(F6.correct_of(item_id)(answer))
        return memo[key]

    def inputs(summary, name):
        obs = fit.lifted(summary["observations"], params[name])
        evidence = [Evidence(e["kind"], e["cluster"], tuple(e["options"])) for e in summary["evidence"]]
        return obs, evidence, summary["n_clusters"], (set(summary["selectable"]) or None)

    def posterior_of(summary, name):
        obs, evidence, C, selectable = inputs(summary, name)
        return obs, evidence, C, posteriors[name].compute(obs, evidence, C, selectable=selectable)

    def representative(summary, cluster, answers):
        """engine._representative: a member's stage-0 answer first, then later member answers, the program last."""
        ranked = sorted(((o["agent"] == "tool", not o["candidate"].startswith("s0-"), i, o["candidate"])
                         for i, o in enumerate(summary["observations"]) if o["cluster"] == cluster))
        return answers.get(ranked[0][3]) if ranked else None

    def decision(summary, name, answers, item_id):
        obs, evidence, C, result = posterior_of(summary, name)
        best = int(result.best) if C else -1
        answer = representative(summary, best, answers) if best >= 0 else None
        return {"cluster": best, "answer": answer, "correct": grade(item_id, answer),
                "confidence": float(result.confidence) if C else 0.0}, (obs, evidence, C, result)

    folder = F6.job_dir(package, "mech")
    plan_id = F6.job_plan_id(plan, package, "mech")
    paths = sorted((folder / "agent").glob("*.json"))
    if limit:
        paths = paths[:limit]
    rows, checks = [], Counter()
    max_voc_error = 0.0
    for n, path in enumerate(paths):
        record = read_record(path, plan_id=plan_id, mode="live")          # seal and content hash checked
        graded = json.loads((folder / "graded" / path.name).read_text(encoding="utf-8"))
        item_id, seed = record["item_id"], int(record["seed"])
        if graded["item_id"] != item_id or int(graded["seed"]) != seed or len(graded["arms"]) != len(record["arms"]):
            raise ValueError(f"graded row does not match {path.name}")
        source = json.loads((F6.recorded_folder(package, record["source"]) / "graded"
                             / F6.V.name_of(item_id, seed, "full")).read_text(encoding="utf-8"))
        step0 = source["anytime"][0]
        spent0, calls0 = float(step0["cost_usd"]), int(step0["calls"])
        members = [m.split("#")[0] for m in record["members"]]
        s0 = record["stage0"]
        answers0 = {c["id"]: c.get("answer") for c in record["stage0_candidates"]}
        cluster0 = {o["candidate"]: o["cluster"] for o in s0["observations"]}

        # ---- the recorded menu, re-valued under each model
        menu = [{"label": a["label"], "kind": a["kind"], "member": a["member"], "tutor": a["tutor"],
                 "cluster": a["cluster"], "options": list(a["options"]), "cost": float(a["cost"]),
                 "affordable": bool(spent0 + float(a["cost"]) <= cfg.max_item_cost_usd and calls0 < max_calls),
                 "voc": {}} for a in record["stage0_actions"]]
        decisions0, states0 = {}, {}
        for name in ALL_MODELS:
            decisions0[name], (obs, evidence, C, result) = decision(s0, name, answers0, item_id)
            states0[name] = (obs, evidence, C, result)
            actions = [Action(a["kind"], a["member"], a["tutor"], a["cluster"], tuple(a["options"]), a["cost"])
                       for a in record["stage0_actions"]]
            P = params[name]
            lift_of_pair = (lambda s, t, P=P: (P.lift["coached_wrong"], cluster0.get(f"s0-{t}", -1),
                                               P.lift["coached_right"]))
            policies[name].score(actions, obs, evidence, C, lambda m: members[m], lift_of_pair, result)
            for entry, action in zip(menu, actions):
                entry["voc"][name] = float(action.voc)
        for entry, logged in zip(menu, record["stage0_actions"]):
            max_voc_error = max(max_voc_error, abs(entry["voc"]["FULL"] - float(logged["voc"])))
        checks["stage0 cluster = logged"] += decisions0["FULL"]["cluster"] == (s0["best_cluster"] if s0["n_clusters"] else -1)
        checks["stage0 answer = logged"] += decisions0["FULL"]["answer"] == s0["best_answer"]
        checks["stage0 correct = graded"] += decisions0["FULL"]["correct"] == bool(graded["stage0_correct"])

        # ---- would each model's own feasibility rule (engine._feasible_actions) have offered the recorded reviews
        # (top three clusters with q >= 0.02 that have a reviewable answer) and judge (top four with q >= 0.05)?
        recorded_reviews = {e["cluster"] for e in menu if e["kind"] == "review"}
        recorded_judge = next((tuple(e["options"]) for e in menu if e["kind"] == "judge"), ())

        def own_rule(result):
            order = [int(c) for c in np.argsort(-result.q) if result.selectable is None or c in result.selectable]
            options = tuple(c for c in order[:4] if result.q[c] >= 0.05)
            return {c for c in order[:3] if result.q[c] >= 0.02}, (options if len(options) >= 2 else ())

        full_top, _ = own_rule(states0["FULL"][3])
        unreviewable = full_top - recorded_reviews        # FULL's rule skipped them: no reviewable answer or reviewer
        own_menu = {}
        for name in ALL_MODELS:
            top, options = own_rule(states0[name][3])
            own_menu[name] = {"reviews": sorted(top - unreviewable), "unknown_reviewability": sorted(top - full_top),
                              "judge": list(options),
                              "same": bool((top - unreviewable) == recorded_reviews and not (top - full_top)
                                           and tuple(options) == recorded_judge)}
        checks["FULL's own feasibility rule = recorded menu"] += own_menu["FULL"]["same"]

        # ---- branches: realized cost, post-branch decision of every model, link to the menu
        arms = []
        for i, (branch, g) in enumerate(zip(record["arms"], graded["arms"])):
            arm = branch["arm"]
            answers = {**answers0, **{c["id"]: c.get("answer") for c in branch["new_candidates"]}}
            post = {}
            for name in ALL_MODELS:
                post[name], _ = decision(branch["post"], name, answers, item_id)
            checks["post cluster = logged"] += post["FULL"]["cluster"] == (branch["post"]["best_cluster"]
                                                                            if branch["post"]["n_clusters"] else -1)
            checks["post answer = logged"] += post["FULL"]["answer"] == branch["post"]["best_answer"]
            checks["post correct = graded"] += post["FULL"]["correct"] == bool(g["post_correct"])
            checks["arms"] += 1
            cost = sum(float(c.get("resource_cost_usd") or 0) for c in branch["calls"]
                       if c.get("phase") != "mech_hint_audit")
            event = next((t for t in branch["trace"] if t.get("event") == "mech_hint"), None)
            if arm["kind"] == "sample" and arm["k"] == 1:
                link = next((j for j, a in enumerate(menu) if a["kind"] == "sample" and a["member"] == arm["member"]), None)
            elif arm["kind"] in ("tool_alt", "diversify"):
                link = next((j for j, a in enumerate(menu) if a["kind"] == arm["kind"]), None)
            elif arm["kind"] == "review":
                link = next((j for j, a in enumerate(menu) if a["kind"] == "review" and a["member"] == arm["member"]
                             and a["cluster"] == arm["cluster"]), None)
            elif arm["kind"] == "judge":
                link = next((j for j, a in enumerate(menu) if a["kind"] == "judge"
                             and a["options"] == list(arm["options"])), None)
            elif arm["kind"] == "hint":
                link = next((j for j, a in enumerate(menu) if a["kind"] == "coach" and a["member"] == arm["solver"]
                             and a["tutor"] == arm["tutor"]), None)
            else:                                       # second draws and placebo re-solves are not menu actions
                link = None
            arms.append({"arm": arm, "menu": link, "cost": cost, "cost_logged": float(branch["resource_cost_usd"]),
                         "delivered": (bool(event["delivered"]) if event else None),
                         "new_answers": [c.get("answer") for c in branch["new_candidates"]],
                         "new_correct": list(g["new_correct"]), "post": post})
        for j, entry in enumerate(menu):
            linked = [i for i, a in enumerate(arms) if a["menu"] == j]
            strict = [i for i in linked if arms[i]["arm"]["kind"] != "hint"
                      or arms[i]["arm"]["level"] == DEPLOYED_FIRST_HINT]
            entry["arm"] = strict[0] if strict else None
            entry["arm_any_level"] = linked[0] if linked else None
            if entry["kind"] == "review" and not linked:
                entry["unrealized"] = "review: the sweep ran a different reviewer or cluster"
            elif entry["kind"] == "coach" and not linked:
                entry["unrealized"] = "coach: the trial did not cross this solver and tutor"
            elif entry["kind"] == "coach" and not strict:
                entry["unrealized"] = "coach: the trial drew another hint level"
            elif not linked:
                entry["unrealized"] = f"{entry['kind']}: no branch"

        # ---- each model's first purchase (Policy.choose: affordable, max ratio, ties to the cheaper, then menu order)
        first = {}
        for name in ALL_MODELS:
            best, key = None, None
            for j, entry in enumerate(menu):
                if not entry["affordable"]:
                    continue
                k = (entry["voc"][name] / max(entry["cost"], 1e-7), -entry["cost"])
                if key is None or k > key:
                    best, key = j, k
            first[name] = best
        chosen = (step0.get("chosen") or {}).get("label")
        buys = first["FULL"] is not None and menu[first["FULL"]]["voc"]["FULL"] >= cfg.epsilon
        checks["first purchase = logged maximal-run step"] += (menu[first["FULL"]]["label"] if buys else None) == chosen

        # ---- the program attempt: abstention and echoes, predicted (stage 0) and realized (alternative-program arm)
        program = None
        alt = next((i for i, a in enumerate(arms) if a["arm"]["kind"] == "tool_alt"), None)
        if alt is not None:
            branch = record["arms"][alt]
            s0_tool = next((c for c in record["stage0_candidates"] if c["id"] == "s0-tool"), None)
            usable = lambda c: bool(c and c.get("valid", True) and not c.get("error") and c.get("answer"))  # noqa: E731
            new = branch["new_candidates"][0] if branch["new_candidates"] else None
            post_cluster = {o["candidate"]: o["cluster"] for o in branch["post"]["observations"]}
            s0_cluster = cluster0.get("s0-tool")
            predicted = {}
            for name in ALL_MODELS:
                obs, evidence, C, result = states0[name]
                clusters = defaultdict(list)
                for o in obs:
                    if o.cluster >= 0:
                        clusters[o.cluster].append(o.agent)
                outcomes = dict(posteriors[name].sample_outcomes(result, "tool", 0.0, C, dict(clusters)))
                abstain = float(params[name].agent("tool").abstain)
                predicted[name] = {"abstain": outcomes.get(-1, 0.0), "new": outcomes.get(C, 0.0),
                                   "echo": (outcomes.get(s0_cluster, 0.0) if s0_cluster is not None else None),
                                   "correct": (1 - abstain) * float(posteriors[name].success_probability(
                                       result, "tool", 0.0, dict(clusters)))}
            gb = graded["arms"][alt]
            s0_raw = s0_tool.get("answer") if s0_tool else None
            new_raw = [c for c in branch["new_candidates"] if c.get("answer")]
            program = {"arm": alt,
                       "s0_usable": usable(s0_tool), "s0_correct": grade(item_id, s0_raw) if usable(s0_tool) else None,
                       "s0_cluster": s0_cluster,
                       "alt_usable": usable(new), "alt_correct": grade(item_id, new.get("answer")) if usable(new) else None,
                       "alt_cluster": post_cluster.get(new["id"]) if new else None,
                       "s0_cluster_after": post_cluster.get("s0-tool"),
                       "alt_has_answer": bool(new_raw),
                       # the echo tally's fields (string equality; graded new_correct)
                       "report_both_answer": bool(s0_raw and new_raw),
                       "report_same": bool(s0_raw and new_raw and new_raw[0]["answer"].strip() == s0_raw.strip()),
                       "report_alt_ok": bool(gb["new_correct"] and gb["new_correct"][0]),
                       "predicted": predicted}

        rows.append({"item_id": item_id, "seed": seed, "family_id": graded["family_id"],
                     "benchmark": graded["benchmark"], "source": record["source"],
                     "weight": int(F6.mech_weight(package, record)), "stage0_cost": spent0, "stage0_calls": calls0,
                     # the audited graded row's stage-0 grades (the agent record keeps the run's; grading audit)
                     "member_correct": list(graded["stage0_member_correct"]), "n_clusters": s0["n_clusters"],
                     "decision0": decisions0, "menu": menu, "arms": arms, "first": first, "own_menu": own_menu,
                     "program": program})
        if (n + 1) % 100 == 0:
            print(f"  {package}: {n + 1}/{len(paths)} states, {time.time() - started:.0f} s", flush=True)

    checks = {k: (v, len(rows) if k.startswith(("stage0", "first", "FULL's own")) else checks["arms"])
              for k, v in checks.items() if k != "arms"}
    out = {"package": package, "n_states": len(rows), "limit": limit,
           "plan_sha256": plan["sha256"], "artifact_sha256": frozen["sha256"],
           "script_sha256": file_digest(Path(__file__)), "extract_source_sha256": extract_source_sha256(),
           "mu_star": float(frozen["mu_star"]), "epsilon": cfg.epsilon,
           "max_item_cost_usd": cfg.max_item_cost_usd, "max_calls": max_calls,
           "M": M, "params": {"FULL": full.to_dict(), "WV": wv.to_dict(), "WVk": wvk.to_dict()},
           "training_abstention": training_abstention(fit, package),
           "checks": {"max |FULL VOC - logged VOC|": max_voc_error, **{k: list(v) for k, v in checks.items()}},
           "states": rows, "seconds": time.time() - started}
    target = states_path(package) if not limit else OUT / f"v8_w3_pricing_states_{package}_limit{limit}.json"
    target.write_text(json.dumps(out, default=float), encoding="utf-8")
    print(json.dumps({"package": package, "states": len(rows), "checks": out["checks"], "M": M,
                      "seconds": round(out["seconds"])}, indent=1, default=float))


def extract_source_sha256():
    """Hash of the extract step's source only, so report-side edits do not orphan the extracted states."""
    import hashlib
    import inspect
    source = "".join(inspect.getsource(f) for f in (load_fit, extract, training_abstention))
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def training_abstention(fit, package):
    """The program's abstentions on the frozen calibration panels (the prior is (k + 0.5) / (n + 10))."""
    try:
        train = fit.training_data(package)
    except Exception as exc:  # noqa: BLE001 - reported, not fatal: the prior itself is in the artifact
        return {"error": repr(exc)}
    n = sum(1 for it in train["items"].values() for r in it.responses if r.agent == "tool")
    k = sum(1 for it in train["items"].values() for r in it.responses if r.agent == "tool" and r.answer is None)
    return {"abstained": k, "responses": n, "prior": (k + 0.5) / (n + 10.0)}


# ============================================================================= report (repository root, no grading)
def load_states():
    return {p: json.loads(states_path(p).read_text(encoding="utf-8")) for p in PACKAGES if states_path(p).exists()}


def ratio(entry, model):
    return entry["voc"][model] / max(entry["cost"], 1e-7)


def first_index(state, model, allowed=None):
    """Policy.choose's pick among affordable (and, if given, allowed) menu entries; None if nothing qualifies."""
    if allowed is None:
        return state["first"][model]
    best, key = None, None
    for j, entry in enumerate(state["menu"]):
        if not entry["affordable"] or not allowed(entry):
            continue
        k = (ratio(entry, model), -entry["cost"])
        if key is None or k > key:
            best, key = j, k
    return best


def outcome(state, model, mu, eps, *, decide=None, allowed=None, lenient=False):
    """(realized, bought, entry, correct after, cost) of a model's first step at price mu.

    ``decide`` names the posterior that answers after the purchase (default: the purchasing model)."""
    decide = decide or model
    j = first_index(state, model, allowed)
    entry = state["menu"][j] if j is not None else None
    if entry is None or entry["voc"][model] < eps or ratio(entry, model) < mu:
        return True, False, entry, bool(state["decision0"][decide]["correct"]), 0.0
    arm = entry["arm_any_level"] if lenient else entry["arm"]
    if arm is None:
        return False, True, entry, None, None
    branch = state["arms"][arm]
    return True, True, entry, bool(branch["post"][decide]["correct"]), float(branch["cost"])


class Boot:
    """Statistics under analysis/v6_results._cluster_mean's resampler: frequency weights as repeated rows, problem
    families resampled with replacement, numpy default_rng(0), 2,000 draws. For a mean it returns exactly
    _cluster_mean's interval (checked in report())."""

    def __init__(self, families, weights, draws=DRAWS, seed=0):
        self.w = np.asarray(weights, int)
        clusters = np.repeat(np.asarray(families), self.w)
        names = sorted(set(clusters))
        index = {c: np.flatnonzero(clusters == c) for c in names}
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([index[names[j]] for j in rng.integers(0, len(names), len(names))])
                      for _ in range(draws)]
        self.n, self.clusters = int(len(clusters)), len(names)

    def __call__(self, stat, *columns):
        cols = [np.repeat(np.asarray(c, float), self.w) for c in columns]
        estimate = float(stat(*cols))
        boot = np.array([stat(*[c[i] for c in cols]) for i in self.draws], float)
        boot = boot[np.isfinite(boot)]
        lo, hi = np.quantile(boot, [.025, .975])
        p = float(min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))))
        return {"estimate": estimate, "low": float(lo), "high": float(hi), "p": p, "n": self.n,
                "clusters": self.clusters}


def mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def spearman(x, y):
    from scipy.stats import rankdata
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def paired_block(states, a, b, mu_a, mu_b, eps, *, allowed=None, lenient=False):
    """Model a vs model b, each at its own price, on the states where both first steps were realized."""
    units = []
    for s in states:
        ra = outcome(s, a, mu_a, eps, allowed=allowed, lenient=lenient)
        rb = outcome(s, b, mu_b, eps, allowed=allowed, lenient=lenient)
        if not (ra[0] and rb[0]):
            continue
        # the purchase effect at a fixed decision rule: both purchases answered by a's posterior, then by b's
        a_by_b = outcome(s, a, mu_a, eps, decide=b, allowed=allowed, lenient=lenient)
        b_by_a = outcome(s, b, mu_b, eps, decide=a, allowed=allowed, lenient=lenient)
        units.append({"family": s["family_id"], "w": s["weight"],
                      "acc0_a": float(s["decision0"][a]["correct"]), "acc0_b": float(s["decision0"][b]["correct"]),
                      "acc_a": float(ra[3]), "acc_b": float(rb[3]), "cost_a": ra[4], "cost_b": rb[4],
                      "est_a": ra[2]["cost"] if ra[1] else 0.0, "est_b": rb[2]["cost"] if rb[1] else 0.0,
                      "buy_a": float(ra[1]), "buy_b": float(rb[1]),
                      "same": float((not ra[1] and not rb[1])
                                    or (ra[1] and rb[1] and ra[2]["label"] == rb[2]["label"])),
                      "acc_b_by_a": float(b_by_a[3]), "acc_a_by_b": float(a_by_b[3])})
    if not units:
        return None
    boot = Boot([u["family"] for u in units], [u["w"] for u in units])
    col = lambda k: [u[k] for u in units]  # noqa: E731
    w = np.asarray(col("w"), float)
    wmean = lambda k: float(np.average(col(k), weights=w))  # noqa: E731
    gain_per_dollar = lambda acc, acc0, cost: (np.mean(acc - acc0) / np.mean(cost)) if np.mean(cost) > 0 else np.nan  # noqa: E731
    out = {"n_states": len(units), "weighted_n": float(w.sum()), "same_first_step": wmean("same")}
    for side, model in (("a", a), ("b", b)):
        out[model] = {"buy_rate": wmean(f"buy_{side}"), "accuracy_stage0": wmean(f"acc0_{side}"),
                      "accuracy_after": wmean(f"acc_{side}"),
                      "gain": wmean(f"acc_{side}") - wmean(f"acc0_{side}"),
                      "cost_usd": wmean(f"cost_{side}"), "estimated_cost_usd": wmean(f"est_{side}"),
                      "gain_per_dollar": boot(gain_per_dollar, col(f"acc_{side}"), col(f"acc0_{side}"),
                                              col(f"cost_{side}"))}
    out["difference"] = {
        "accuracy after (own decisions)": boot(lambda x, y: np.mean(x - y), col("acc_a"), col("acc_b")),
        "accuracy at stage 0 (own decisions)": boot(lambda x, y: np.mean(x - y), col("acc0_a"), col("acc0_b")),
        f"purchase effect ({a} decides)": boot(lambda x, y: np.mean(x - y), col("acc_a"), col("acc_b_by_a")),
        f"purchase effect ({b} decides)": boot(lambda x, y: np.mean(x - y), col("acc_a_by_b"), col("acc_b")),
        # accuracy after = purchase effect (a decides) + decision effect on b's purchase, and symmetrically
        f"decision effect on {b}'s purchase ({a} - {b} reading it)": boot(lambda x, y: np.mean(x - y),
                                                                           col("acc_b_by_a"), col("acc_b")),
        f"decision effect on {a}'s purchase ({a} - {b} reading it)": boot(lambda x, y: np.mean(x - y),
                                                                           col("acc_a"), col("acc_a_by_b")),
        "cost_usd": boot(lambda x, y: np.mean(x - y), col("cost_a"), col("cost_b")),
        "gain per dollar": boot(lambda x, y, z, u, v, t: gain_per_dollar(x, y, z) - gain_per_dollar(u, v, t),
                                col("acc_a"), col("acc0_a"), col("cost_a"), col("acc_b"), col("acc0_b"), col("cost_b"))}
    return out


def disagreements(states, a, b, eps, mu_a=0.0, mu_b=0.0):
    """Where a and b buy different first scaffolds (each at its price, both realized): what each bought and how each
    purchase did when the same posterior (a's, then b's) answers afterwards."""
    groups = defaultdict(lambda: Counter())
    for s in states:
        ra, rb = outcome(s, a, mu_a, eps), outcome(s, b, mu_b, eps)
        if not (ra[0] and rb[0]):
            continue
        la = ra[2]["kind"] if ra[1] else "nothing"
        lb = rb[2]["kind"] if rb[1] else "nothing"
        if not (ra[1] or rb[1]) or (ra[1] and rb[1] and ra[2]["label"] == rb[2]["label"]):
            continue
        g = groups[f"{a} buys {la} / {b} buys {lb}"]
        w = s["weight"]
        g["states"] += 1
        g["weighted"] += w
        g[f"{a}'s purchase, {a} decides"] += w * ra[3]
        g[f"{b}'s purchase, {a} decides"] += w * outcome(s, b, mu_b, eps, decide=a)[3]
        g[f"{a}'s purchase, {b} decides"] += w * outcome(s, a, mu_a, eps, decide=b)[3]
        g[f"{b}'s purchase, {b} decides"] += w * rb[3]
    out = {}
    for key, g in sorted(groups.items(), key=lambda kv: -kv[1]["weighted"]):
        out[key] = {"states": g["states"], "weighted": g["weighted"],
                    **{k: v / g["weighted"] for k, v in g.items() if k not in ("states", "weighted")}}
    return out


def per_model(states, model, mu, eps):
    """One model on the states where its own first step was realized (unpaired; for the record)."""
    rows = [(s, outcome(s, model, mu, eps)) for s in states]
    done = [(s, r) for s, r in rows if r[0]]
    w = np.asarray([s["weight"] for s, _ in done], float)
    acc = np.asarray([r[3] for _, r in done], float)
    acc0 = np.asarray([s["decision0"][model]["correct"] for s, _ in done], float)
    cost = np.asarray([r[4] for _, r in done], float)
    spent = float(np.average(cost, weights=w))
    return {"realized_states": len(done), "unrealized_states": len(rows) - len(done),
            "buy_rate": float(np.average([r[1] for _, r in done], weights=w)),
            "accuracy_stage0": float(np.average(acc0, weights=w)), "accuracy_after": float(np.average(acc, weights=w)),
            "cost_usd": spent,
            "gain_per_dollar": float(np.average(acc - acc0, weights=w) / spent) if spent > 0 else None}


def matched_price(states, model, target_spend, eps):
    """The price at which ``model``'s weighted mean estimated first-step spend (all states) is closest to target."""
    picks = []
    for s in states:
        j = s["first"][model]
        if j is not None and s["menu"][j]["voc"][model] >= eps:
            picks.append((ratio(s["menu"][j], model), s["menu"][j]["cost"] * s["weight"]))
    total = sum(s["weight"] for s in states)
    picks.sort(key=lambda x: -x[0])
    best, spend = (float("inf"), float("inf")), 0.0
    for r, c in picks:
        spend += c
        gap = abs(spend / total - target_spend)
        if gap < best[1]:
            best = (r, gap)
    return best[0]


def spend_at(states, model, mu, eps):
    total = sum(s["weight"] for s in states)
    spend, buys = 0.0, 0.0
    for s in states:
        j = s["first"][model]
        if j is not None and s["menu"][j]["voc"][model] >= eps and ratio(s["menu"][j], model) >= mu:
            spend += s["menu"][j]["cost"] * s["weight"]
            buys += s["weight"]
    return spend / total, buys / total


def ranked_arm(arm):
    """Arms that realize a first-step menu action as deployed (hints only at the deployed level)."""
    return arm["menu"] is not None and (arm["arm"]["kind"] != "hint" or arm["arm"]["level"] == DEPLOYED_FIRST_HINT)


CAL_KINDS = {"sample": lambda x: x["arm"]["kind"] == "sample" and x["arm"].get("k") == 1,
             "tool_alt": lambda x: x["arm"]["kind"] == "tool_alt",
             "diversify": lambda x: x["arm"]["kind"] == "diversify",
             "review": lambda x: x["arm"]["kind"] == "review",
             "judge": lambda x: x["arm"]["kind"] == "judge",
             "coach (right tutor, any level; as S9)": lambda x: x["arm"]["kind"] == "hint" and x["arm"]["arm"] == "right",
             "coach (deployed level, any tutor)": lambda x: (x["arm"]["kind"] == "hint"
                                                             and x["arm"]["level"] == DEPLOYED_FIRST_HINT),
             "every deployed first-step action (pooled)": ranked_arm}


def hint_label_holds(arm, member_correct):
    """analysis/v6_results.hint_arm_valid: a hint arm's right / wrong / harm label must agree with the audited stage-0
    grades (one 2026-team state, where a member's infinite answer had been graded right, loses its right-tutor arms)."""
    if arm["kind"] != "hint":
        return True
    solver, tutor = bool(member_correct[arm["solver"]]), bool(member_correct[arm["tutor"]])
    return {"right": tutor and not solver, "wrong": not tutor and not solver,
            "harm": solver and not tutor}.get(arm.get("arm"), True)


def calibration(states, models):
    """Weighted mean predicted VOC vs realized change in each model's own decision (S9 / voc_factors), per kind."""
    out = {}
    for kind, test in CAL_KINDS.items():
        rows = [(s, a) for s in states for a in s["arms"]
                if a["menu"] is not None and test(a) and hint_label_holds(a["arm"], s["member_correct"])]
        if not rows:
            continue
        boot = Boot([s["family_id"] for s, _ in rows], [s["weight"] for s, _ in rows])
        block = {"n": len(rows)}
        for m in models:
            pred = [s["menu"][a["menu"]]["voc"][m] for s, a in rows]
            real = [float(a["post"][m]["correct"]) - float(s["decision0"][m]["correct"]) for s, a in rows]
            w = [s["weight"] for s, _ in rows]
            block[m] = {"mean_predicted": float(np.average(pred, weights=w)),
                        "mean_realized": boot(lambda x: np.mean(x), real)}
            block[m]["realized_over_predicted"] = (block[m]["mean_realized"]["estimate"] / block[m]["mean_predicted"]
                                                   if block[m]["mean_predicted"] > 0 else None)
        out[kind] = block
    return out


def ranking(states, a, b):
    """Does predicted VOC order realized change? Pooled Spearman over (state, arm) units, and within-state
    concordance over pairs of arms of one state whose realized outcomes differ (ties in VOC count one half)."""
    units = [(s, x) for s in states for x in s["arms"] if ranked_arm(x)]
    fam = [s["family_id"] for s, _ in units]
    w = [s["weight"] for s, _ in units]
    boot = Boot(fam, w)
    cols = {}
    for m in (a, b):
        cols[m] = ([s["menu"][x["menu"]]["voc"][m] for s, x in units],
                   [float(x["post"][m]["correct"]) - float(s["decision0"][m]["correct"]) for s, x in units])
    out = {"units": len(units), "pooled_spearman": {}}
    for m in (a, b):
        out["pooled_spearman"][m] = boot(spearman, *cols[m])
    out["pooled_spearman"][f"{a} - {b}"] = boot(lambda p, r, q, t: spearman(p, r) - spearman(q, t),
                                                *cols[a], *cols[b])
    per_state = []
    for s in states:
        arms = [x for x in s["arms"] if ranked_arm(x)]
        row = {"family": s["family_id"], "w": s["weight"]}
        for m in (a, b):
            conc = pairs = 0.0
            for i in range(len(arms)):
                for j in range(i + 1, len(arms)):
                    ri, rj = (float(arms[k]["post"][m]["correct"]) for k in (i, j))
                    if ri == rj:
                        continue
                    pi, pj = (s["menu"][arms[k]["menu"]]["voc"][m] for k in (i, j))
                    pairs += 1
                    conc += 0.5 if abs(pi - pj) < 1e-12 else float((pi > pj) == (ri > rj))
            row[f"c_{m}"], row[f"p_{m}"] = conc, pairs
        per_state.append(row)
    sboot = Boot([r["family"] for r in per_state], [r["w"] for r in per_state])
    col = lambda k: [r[k] for r in per_state]  # noqa: E731
    cindex = lambda c, p: c.sum() / p.sum() if p.sum() > 0 else np.nan  # noqa: E731
    out["within_state_concordance"] = {
        m: {**sboot(cindex, col(f"c_{m}"), col(f"p_{m}")), "pairs": float(np.dot(col(f"p_{m}"), col("w")))}
        for m in (a, b)}
    out["within_state_concordance"][f"{a} - {b}"] = sboot(lambda c, p, d, q: cindex(c, p) - cindex(d, q),
                                                          col(f"c_{a}"), col(f"p_{a}"), col(f"c_{b}"), col(f"p_{b}"))
    return out


def program_diagnosis(data, states):
    """Why the program attempt is over-valued: abstention and program-program echoes, predicted vs realized."""
    rows = [s for s in states if s["program"] is not None]
    w = np.asarray([s["weight"] for s in rows], float)
    P = data["params"]["FULL"]
    progs = [s["program"] for s in rows]
    out = {"tool_alt_arms": len(rows),
           "abstention": {"prior (frozen artifact)": P["agents"]["tool"]["abstain"],
                          "training panels": data.get("training_abstention"),
                          "alt program answers (report tally: any answer, unweighted)":
                              mean([float(p["alt_has_answer"]) for p in progs]),
                          "alt program usable answer, unweighted": mean([float(p["alt_usable"]) for p in progs]),
                          "alt program usable answer, weighted": float(np.average([p["alt_usable"] for p in progs],
                                                                                  weights=w)),
                          "stage-0 program usable answer, weighted": float(np.average([p["s0_usable"] for p in progs],
                                                                                      weights=w))},
           "kappa": P["kappa"], "kappa_same": P["kappa_same"], "trap_weight": P["trap_weight"],
           "kappa_trap": P["kappa_trap"]}
    both = [p for p in progs if p["report_both_answer"]]
    wrong = [p for p in both if not p["report_alt_ok"]]
    right = [p for p in both if p["report_alt_ok"]]
    out["echo (report tally: string-equal answers, both answered)"] = {
        "alt wrong": len(wrong), "alt wrong and equal to stage-0 program": sum(p["report_same"] for p in wrong),
        "rate": (sum(p["report_same"] for p in wrong) / len(wrong)) if wrong else None,
        "alt right": len(right), "alt right and equal": sum(p["report_same"] for p in right)}
    ww = [p for p in progs if p["alt_usable"] and p["s0_usable"] and p["alt_correct"] is False
          and p["s0_correct"] is False]
    out["echo (equivalence clusters, both programs wrong)"] = {
        "pairs": len(ww), JOINED: sum(p["alt_cluster"] == p["s0_cluster_after"] for p in ww),
        "rate": (sum(p["alt_cluster"] == p["s0_cluster_after"] for p in ww) / len(ww)) if ww else None,
        "model collision rate for a same-author wrong answer: kappa_same": P["kappa_same"],
        TRAP_MARGINAL: (1 - P["trap_weight"]) * P["kappa_same"] + P["trap_weight"] * max(P["kappa_same"],
                                                                                         P["kappa_trap"])}
    # predictive check of the alternative program's response, per model (weighted means over states)
    pred = {}
    has_s0 = [i for i, p in enumerate(progs) if p["s0_cluster"] is not None]
    realized = {"abstain": [float(not p["alt_usable"]) for p in progs],
                "correct": [float(bool(p["alt_correct"])) for p in progs],
                "new": [float(p["alt_usable"] and p["alt_cluster"] is not None and p["alt_cluster"] >= s["n_clusters"])
                        for p, s in zip(progs, rows)],
                "echo": [float(progs[i]["alt_usable"] and progs[i]["alt_cluster"] == progs[i]["s0_cluster"])
                         for i in has_s0]}
    for m in ALL_MODELS:
        pred[m] = {"abstain": float(np.average([p["predicted"][m]["abstain"] for p in progs], weights=w)),
                   "correct": float(np.average([p["predicted"][m]["correct"] for p in progs], weights=w)),
                   "new": float(np.average([p["predicted"][m]["new"] for p in progs], weights=w)),
                   "echo": float(np.average([progs[i]["predicted"][m]["echo"] for i in has_s0],
                                            weights=w[has_s0])) if has_s0 else None}
    pred["realized"] = {k: float(np.average(v, weights=(w[has_s0] if k == "echo" else w))) if len(v) else None
                        for k, v in realized.items()}
    pred["n (echo: states where the stage-0 program answered)"] = len(has_s0)
    out["predictive check of the program attempt"] = pred
    return out


def first_step_counts(data, states, eps, mu_star):
    out = {}
    W = sum(s["weight"] for s in states)
    for m in ALL_MODELS:
        kinds, buys0, buys_star, unreal, unreal_star = Counter(), 0, 0, Counter(), Counter()
        kinds_w = Counter()
        for s in states:
            j = s["first"][m]
            if j is None or s["menu"][j]["voc"][m] < eps:
                continue
            entry = s["menu"][j]
            kinds[entry["kind"]] += 1
            kinds_w[entry["kind"]] += s["weight"]
            buys0 += s["weight"]
            if entry["arm"] is None:
                unreal[entry.get("unrealized", entry["kind"])] += 1
            if ratio(entry, m) >= mu_star:
                buys_star += s["weight"]
                if entry["arm"] is None:
                    unreal_star[entry.get("unrealized", entry["kind"])] += 1
        out[m] = {"first step kinds (states)": dict(kinds),
                  "first step kinds (weighted share)": {k: v / W for k, v in kinds_w.items()},
                  "program first (states)": kinds.get("tool_alt", 0),
                  "program first (weighted share)": kinds_w.get("tool_alt", 0) / W,
                  "buys at mu=0 (weighted share)": buys0 / W, "buys at mu* (weighted share)": buys_star / W,
                  "unrealized first steps at mu=0": dict(unreal), "unrealized at mu*": dict(unreal_star)}
    def bought(s, m):
        j = s["first"][m]
        return j if j is not None and s["menu"][j]["voc"][m] >= eps else None

    for b in ("WV", "P2", "WVk"):
        # same first step at mu = 0: both buy the same scaffold, or neither buys (every VOC below the floor)
        out[f"same first step FULL & {b}"] = sum(bought(s, "FULL") == bought(s, b) for s in states)
    out["states"] = len(states)
    return out


def analyze(data):
    states, eps, mu = data["states"], data["epsilon"], data["mu_star"]
    out = {"team": TEAM[data["package"]], "states": len(states), "weighted_states": sum(s["weight"] for s in states),
           "mu_star": mu, "epsilon": eps, "M (Prop. 2)": data["M"], "checks": data["checks"],
           "wv_abilities": {k: v["theta"] for k, v in data["params"]["WV"]["agents"].items()},
           "full_abilities": {k: v["theta"] for k, v in data["params"]["FULL"]["agents"].items()}}
    out["first_steps"] = first_step_counts(data, states, eps, mu)
    spend_full, buy_full = spend_at(states, "FULL", mu, eps)
    out["paired"] = {}
    for b in ("WV", "P2"):
        mu_b = matched_price(states, b, spend_full, eps)
        spend_b, buy_b = spend_at(states, b, mu_b, eps)
        out["paired"][f"FULL vs {b}"] = {
            "mu=0 (each model's first purchase)": paired_block(states, "FULL", b, 0.0, 0.0, eps),
            "mu=0, hints at any level": paired_block(states, "FULL", b, 0.0, 0.0, eps, lenient=True),
            "both at the frozen mu*": paired_block(states, "FULL", b, mu, mu, eps),
            "matched spend": {"mu_FULL": mu, f"mu_{b}": mu_b,
                              "estimated spend per state (FULL, other)": [spend_full, spend_b],
                              "buy rate (FULL, other)": [buy_full, buy_b],
                              "block": paired_block(states, "FULL", b, mu, mu_b, eps)},
            "realized arms only, mu=0": paired_block(states, "FULL", b, 0.0, 0.0, eps,
                                                     allowed=lambda e: e["arm"] is not None),
            "realized arms only, mu*": paired_block(states, "FULL", b, mu, mu, eps,
                                                    allowed=lambda e: e["arm"] is not None),
            # the recorded menu is FULL's; keep the states where b's own feasibility rule would offer the same one
            "mu=0, states where the recorded menu is also the other model's own":
                paired_block([s for s in states if s["own_menu"][b]["same"]], "FULL", b, 0.0, 0.0, eps),
            "own menu states": sum(s["own_menu"][b]["same"] for s in states),
            "disagreements at mu=0 (accuracy after, by who bought and who decides)": disagreements(states, "FULL",
                                                                                                    b, eps),
            "disagreements at mu* (accuracy after, by who bought and who decides)": disagreements(states, "FULL", b,
                                                                                                   eps, mu, mu)}
    out["paired"]["FULL vs WVk (robustness: marginal collision rate)"] = {
        "kappa": data["params"]["WVk"]["kappa"],
        "mu=0 (each model's first purchase)": paired_block(states, "FULL", "WVk", 0.0, 0.0, eps),
        "both at the frozen mu*": paired_block(states, "FULL", "WVk", mu, mu, eps)}
    out["per_model"] = {m: {"mu=0": per_model(states, m, 0.0, eps), "mu*": per_model(states, m, mu, eps)}
                        for m in ALL_MODELS}
    out["calibration"] = calibration(states, MODELS)
    out["ranking"] = {f"FULL vs {b}": ranking(states, "FULL", b) for b in ("WV", "P2")}
    out["program"] = program_diagnosis(data, states)
    return out


def fmt(c, scale=100.0, digits=1):
    if not c:
        return "n/a"
    return (f"{c['estimate'] * scale:+.{digits}f} [{c['low'] * scale:+.{digits}f}, {c['high'] * scale:+.{digits}f}]"
            f" (p = {c['p']:.3f})")


def markdown(results):
    lines = ["# W3: does the full posterior price scaffolds better than its weighted-vote special case?", "",
             "Fourth-wave non-adaptive VOC sweep, re-valued offline (no API calls). FULL = frozen posterior; "
             "WV = weighted-vote special case (rho = 0, no trap type, kappa_same = kappa, fixed difficulty with "
             "marginal accuracies); P2 = Proposition 2's closed-form log-odds vote (M - 1 = (1 - kappa)/kappa). "
             "Each model buys its own first scaffold (max VOC per estimated dollar); only scaffolds the sweep "
             "realized are scored; each model answers with its own posterior after the purchase. Accuracy in "
             "points, costs in $ per 1,000 problems; intervals are 95% problem-family-clustered bootstraps "
             "(2,000 draws; open-roster all-correct states weighted 4).", ""]
    for pkg, r in results.items():
        if pkg.startswith("_"):
            continue
        fs = r["first_steps"]
        lines += [f"## {r['team']} ({r['states']} states, weighted {r['weighted_states']}; mu* = {r['mu_star']:.1f})",
                  "", "| | FULL | WV | P2 |", "|---|---|---|---|"]
        lines.append("| first purchase = program (states) | " + " | ".join(
            f"{fs[m]['program first (states)']} ({100 * fs[m]['program first (weighted share)']:.0f}%)" for m in MODELS) + " |")
        lines.append("| first purchase kinds | " + " | ".join(
            ", ".join(f"{k} {v}" for k, v in sorted(fs[m]["first step kinds (states)"].items(), key=lambda x: -x[1]))
            for m in MODELS) + " |")
        lines.append("| unrealized first purchases (mu=0) | " + " | ".join(
            str(sum(fs[m]["unrealized first steps at mu=0"].values())) for m in MODELS) + " |")
        lines.append("| buys at mu* (weighted share) | " + " | ".join(
            f"{100 * fs[m]['buys at mu* (weighted share)']:.1f}%" for m in MODELS) + " |")
        lines.append(f"| same first purchase as FULL | - | {fs['same first step FULL & WV']} | "
                     f"{fs['same first step FULL & P2']} |")
        lines.append("")
        for b in ("WV", "P2"):
            block = r["paired"][f"FULL vs {b}"]
            lines += [f"### FULL vs {b}", "",
                      "| comparison | n states | FULL acc. after | " + b + " acc. after | FULL - " + b +
                      " (own decisions) | purchase effect, FULL decides | purchase effect, " + b + " decides | "
                      "cost FULL / " + b + " ($/1k) |",
                      "|---|---|---|---|---|---|---|---|"]
            matched = block["matched spend"]
            for name, blk in (("mu=0 (both realized)", block["mu=0 (each model's first purchase)"]),
                              ("mu=0, hints any level", block["mu=0, hints at any level"]),
                              (f"mu=0, own-menu states ({block['own menu states']})",
                               block["mu=0, states where the recorded menu is also the other model's own"]),
                              ("frozen mu* (both)", block["both at the frozen mu*"]),
                              (f"matched spend (mu_{b} = {matched[f'mu_{b}']:.1f}; buys "
                               f"{100 * matched['buy rate (FULL, other)'][0]:.0f}% / "
                               f"{100 * matched['buy rate (FULL, other)'][1]:.0f}%)", matched["block"]),
                              ("realized arms only, mu=0", block["realized arms only, mu=0"]),
                              ("realized arms only, mu*", block["realized arms only, mu*"])):
                if not blk:
                    continue
                d = blk["difference"]
                lines.append(f"| {name} | {blk['n_states']} | {100 * blk['FULL']['accuracy_after']:.1f} | "
                             f"{100 * blk[b]['accuracy_after']:.1f} | {fmt(d['accuracy after (own decisions)'])} | "
                             f"{fmt(d['purchase effect (FULL decides)'])} | {fmt(d[f'purchase effect ({b} decides)'])} | "
                             f"{1000 * blk['FULL']['cost_usd']:.2f} / {1000 * blk[b]['cost_usd']:.2f} |")
            main = block["mu=0 (each model's first purchase)"]
            if main:
                gpd = lambda c: c["estimate"] * 100 / 1000  # noqa: E731  (points per $ per 1k problems)
                d = main["difference"]
                reading = d[f"decision effect on {b}'s purchase (FULL - {b} reading it)"]
                lines += ["", f"At mu=0: stage-0 accuracy FULL {100 * main['FULL']['accuracy_stage0']:.1f} vs "
                          f"{b} {100 * main[b]['accuracy_stage0']:.1f} (difference "
                          f"{fmt(d['accuracy at stage 0 (own decisions)'])}); reading {b}'s purchase, FULL - {b} "
                          f"{fmt(reading)}; "
                          f"buy rates {100 * main['FULL']['buy_rate']:.0f}% / {100 * main[b]['buy_rate']:.0f}%; "
                          f"gain per $1 per 1k problems FULL {gpd(main['FULL']['gain_per_dollar']):.2f} vs {b} "
                          f"{gpd(main[b]['gain_per_dollar']):.2f} points (difference "
                          f"{fmt(d['gain per dollar'], 0.1, 2)}); same first purchase on "
                          f"{100 * main['same_first_step']:.0f}% of the paired states.", ""]
            cells = ("FULL's purchase, FULL decides", f"{b}'s purchase, FULL decides",
                     f"FULL's purchase, {b} decides", f"{b}'s purchase, {b} decides")
            header = False
            for price in ("mu=0", "mu*"):
                dis = block[f"disagreements at {price} (accuracy after, by who bought and who decides)"]
                if not dis:
                    continue
                if not header:
                    lines += [f"Where FULL and {b} buy different scaffolds (both realized; accuracy after, %):", "",
                              f"| price | purchases | states (weighted) | FULL's, FULL decides | {b}'s, FULL decides | "
                              f"FULL's, {b} decides | {b}'s, {b} decides |", "|---|---|---|---|---|---|---|"]
                    header = True
                for key, g in dis.items():
                    lines.append(f"| {price} | {key} | {g['states']} ({g['weighted']}) | "
                                 + " | ".join(f"{100 * g[c]:.1f}" for c in cells) + " |")
            if header:
                lines.append("")
        rob = r["paired"]["FULL vs WVk (robustness: marginal collision rate)"]
        for name, blk in (("mu=0", rob["mu=0 (each model's first purchase)"]), ("mu*", rob["both at the frozen mu*"])):
            if blk:
                lines.append(f"- Robustness, WV with the marginal collision rate kappa = {rob['kappa']:.3f}, {name}: "
                             f"FULL - WVk {fmt(blk['difference']['accuracy after (own decisions)'])} "
                             f"({blk['n_states']} states).")
        lines.append("")
        lines += ["### Calibration: weighted mean predicted VOC vs realized change (points)", "",
                  "| action | n | FULL pred | FULL realized | WV pred | WV realized | P2 pred | P2 realized |",
                  "|---|---|---|---|---|---|---|---|"]
        for kind, blk in r["calibration"].items():
            cells = []
            for m in MODELS:
                c = blk[m]
                cells += [f"{100 * c['mean_predicted']:.2f}",
                          f"{100 * c['mean_realized']['estimate']:.2f} [{100 * c['mean_realized']['low']:.2f}, "
                          f"{100 * c['mean_realized']['high']:.2f}]"]
            lines.append(f"| {kind} | {blk['n']} | " + " | ".join(cells) + " |")
        lines += ["", "### Ranking: does predicted VOC order realized change?", ""]
        for key, blk in r["ranking"].items():
            b = key.split(" vs ")[1]
            ps, wc = blk["pooled_spearman"], blk["within_state_concordance"]
            lines.append(f"- {key}: pooled Spearman FULL {ps['FULL']['estimate']:.3f} [{ps['FULL']['low']:.3f}, "
                         f"{ps['FULL']['high']:.3f}] vs {b} {ps[b]['estimate']:.3f} [{ps[b]['low']:.3f}, "
                         f"{ps[b]['high']:.3f}], difference {fmt(ps[f'FULL - {b}'], 1.0, 3)}; within-state "
                         f"concordance FULL {wc['FULL']['estimate']:.3f} vs {b} {wc[b]['estimate']:.3f}, difference "
                         f"{fmt(wc[f'FULL - {b}'], 1.0, 3)} ({blk['units']} arm units).")
        pg = r["program"]
        ab, pc = pg["abstention"], pg["predictive check of the program attempt"]
        e1 = pg["echo (report tally: string-equal answers, both answered)"]
        e2 = pg["echo (equivalence clusters, both programs wrong)"]
        train = ab["training panels"] or {}
        answered = ab["alt program answers (report tally: any answer, unweighted)"]
        joined = e2[JOINED]
        marginal = e2[TRAP_MARGINAL]
        lines += ["", "### The program attempt", "",
                  f"- Abstention prior {ab['prior (frozen artifact)']:.3f} (training panels: "
                  f"{train.get('abstained')}/{train.get('responses')} abstained); the alternative program answered "
                  f"in {100 * answered:.1f}% of the {pg['tool_alt_arms']} sweep arms (usable answer: "
                  f"{100 * ab['alt program usable answer, unweighted']:.1f}% unweighted, "
                  f"{100 * ab['alt program usable answer, weighted']:.1f}% weighted), i.e. it abstained "
                  f"{100 - 100 * ab['alt program usable answer, weighted']:.1f}% of the time (weighted).",
                  f"- Echo (report tally): a wrong alternative program repeated the stage-0 program's answer string "
                  f"in {e1['alt wrong and equal to stage-0 program']}/{e1['alt wrong']} cases "
                  f"({100 * (e1['rate'] or 0):.1f}%); by equivalence cluster, with both programs wrong: "
                  f"{joined}/{e2['pairs']} ({100 * (e2['rate'] or 0):.1f}%), vs kappa_same = "
                  f"{pg['kappa_same']:.3f} (trap-mixture marginal {marginal:.3f}).",
                  "", "| alternative program | FULL predicted | WV predicted | P2 predicted | realized |",
                  "|---|---|---|---|---|"]
        for k in ("abstain", "correct", "new", "echo"):
            cells = [f"{100 * pc[m][k]:.1f}%" if pc[m][k] is not None else "n/a" for m in MODELS]
            cells.append(f"{100 * pc['realized'][k]:.1f}%" if pc["realized"][k] is not None else "n/a")
            lines.append(f"| P({k}) | " + " | ".join(cells) + " |")
        lines.append("")
    combined = results.get("_combined (exploratory Stouffer over teams)")
    if combined:
        lines += ["## Both teams combined (exploratory; Stouffer over the two teams' one-sided bootstrap p-values)",
                  "", "| statistic | FULL vs WV: z, one-sided p (FULL better) | FULL vs P2: z, one-sided p |",
                  "|---|---|---|"]
        for name in combined["FULL vs WV"]:
            cw, cp = combined["FULL vs WV"][name], combined["FULL vs P2"][name]
            lines.append(f"| {name} | {cw['z']:+.2f}, {cw['p_one_sided (FULL better)']:.3f} | "
                         f"{cp['z']:+.2f}, {cp['p_one_sided (FULL better)']:.3f} |")
        lines.append("")
    if "_verdict" in results:
        lines += ["## Verdict", "", results["_verdict"], ""]
    return "\n".join(lines)


def combine(results, b="WV"):
    """Exploratory: Stouffer combination over the two teams of one-sided bootstrap p-values (direction FULL > b)."""
    from scipy.stats import norm
    stats = {"pooled Spearman difference": lambda r: r["ranking"][f"FULL vs {b}"]["pooled_spearman"][f"FULL - {b}"],
             "within-state concordance difference":
                 lambda r: r["ranking"][f"FULL vs {b}"]["within_state_concordance"][f"FULL - {b}"],
             "purchase effect at mu=0 (FULL decides)":
                 lambda r: r["paired"][f"FULL vs {b}"]["mu=0 (each model's first purchase)"]["difference"][
                     "purchase effect (FULL decides)"],
             "accuracy after at mu=0 (own decisions)":
                 lambda r: r["paired"][f"FULL vs {b}"]["mu=0 (each model's first purchase)"]["difference"][
                     "accuracy after (own decisions)"]}
    out = {}
    for name, get in stats.items():
        zs, parts = [], {}
        for pkg, r in results.items():
            if pkg.startswith("_"):
                continue
            c = get(r)
            one_sided = c["p"] / 2 if c["estimate"] > 0 else 1 - c["p"] / 2
            one_sided = min(max(one_sided, 1e-4), 1 - 1e-4)
            zs.append(float(norm.isf(one_sided)))
            parts[pkg] = {"estimate": c["estimate"], "p": c["p"]}
        z = float(sum(zs) / np.sqrt(len(zs)))
        out[name] = {"teams": parts, "z": z, "p_one_sided (FULL better)": float(norm.sf(z)),
                     "p_two_sided": float(min(1.0, 2 * norm.sf(abs(z))))}
    return out


def verdict(results):
    def word(c, b):
        if c["low"] > 0:
            return f"FULL beats {b}"
        if c["high"] < 0:
            return f"FULL loses to {b}"
        return "tie"

    parts = []
    for pkg, r in results.items():
        if pkg.startswith("_"):
            continue
        for b in ("WV", "P2"):
            blk = r["paired"][f"FULL vs {b}"]
            zero, star = blk["mu=0 (each model's first purchase)"], blk["both at the frozen mu*"]
            matched = blk["matched spend"]["block"]
            if not zero:
                continue
            d = {k: v["difference"]["accuracy after (own decisions)"] for k, v in
                 (("0", zero), ("star", star), ("matched", matched)) if v}
            parts.append(f"{r['team']}, FULL vs {b}: {word(d['0'], b)} at mu=0 ({fmt(d['0'])}, {zero['n_states']} "
                         f"states); {word(d['star'], b)} at the frozen mu* ({fmt(d['star'])}, {star['n_states']} "
                         f"states); {word(d['matched'], b)} at matched spend ({fmt(d['matched'])}).")
    return "\n".join(parts)


def report():
    sys.path[:0] = [str(REPO), str(REPO / "analysis")]
    import v6_results as V6R  # noqa: E402  (the paper's family-clustered bootstrap)
    data = load_states()
    if not data:
        raise SystemExit("no extracted states: run the extract step first (see the module docstring)")
    # the Boot resampler must reproduce _cluster_mean exactly
    probe = next(iter(data.values()))["states"]
    values = [float(s["decision0"]["FULL"]["correct"]) for s in probe]
    fam, w = [s["family_id"] for s in probe], [s["weight"] for s in probe]
    ref = V6R._cluster_mean(np.repeat(values, w), np.repeat(fam, w), DRAWS)
    mine = Boot(fam, w)(lambda x: np.mean(x), values)
    if abs(ref["low"] - mine["low"]) > 1e-12 or abs(ref["high"] - mine["high"]) > 1e-12:
        raise AssertionError("Boot does not reproduce analysis/v6_results._cluster_mean")
    results = {pkg: analyze(d) for pkg, d in data.items()}
    if len(data) > 1:
        results["_combined (exploratory Stouffer over teams)"] = {f"FULL vs {b}": combine(results, b)
                                                                  for b in ("WV", "P2")}
    results["_verdict"] = verdict(results)
    stale = {p: d.get("extract_source_sha256") for p, d in data.items()
             if d.get("extract_source_sha256") != extract_source_sha256()}
    if stale:
        print("warning: extracted states were written by a different extract source:", stale)
    results["_meta"] = {"script": "analysis/v8_w3_pricing.py", "draws": DRAWS,
                        "extract_source_sha256": extract_source_sha256(),
                        "inputs": {p: {"plan_sha256": d["plan_sha256"], "artifact_sha256": d["artifact_sha256"],
                                       "extract_script_sha256": d["script_sha256"],
                                       "extract_source_sha256": d.get("extract_source_sha256"),
                                       "n_states": d["n_states"]}
                                   for p, d in data.items()},
                        "bootstrap_check": {"_cluster_mean": [ref["low"], ref["high"]], "Boot": [mine["low"], mine["high"]]}}
    (OUT / "v8_w3_pricing.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    (OUT / "v8_w3_pricing.md").write_text(markdown(results), encoding="utf-8")
    print(results["_verdict"])
    print("wrote", OUT / "v8_w3_pricing.json", "and", OUT / "v8_w3_pricing.md")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "report"
    if command == "extract":
        package = sys.argv[sys.argv.index("--package") + 1] if "--package" in sys.argv else "lane"
        if package not in PACKAGES:
            raise SystemExit("--package must be lane or sat26")
        limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
        extract(package, limit)
    elif command == "report":
        report()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
