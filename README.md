<div align="center">

# MathMage

### Weighing Peers and Pricing Scaffolds for<br>Mathematical Reasoning in Multi-Agent Systems

<img alt="arXiv: Coming soon" src="https://img.shields.io/badge/arXiv-Coming_soon-b31b1b?style=flat&logo=arxiv&logoColor=white">
<a href="#teams-and-evaluation"><img alt="Model teams: 3" src="https://img.shields.io/badge/Model_teams-3-6f42c1?style=flat"></a>
<a href="#teams-and-evaluation"><img alt="Benchmarks: 20" src="https://img.shields.io/badge/Benchmarks-20-blue?style=flat"></a>
<a href="#results-at-a-glance"><img alt="Baselines: 14" src="https://img.shields.io/badge/Baselines-14-5445b5?style=flat"></a>
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-2b8a3e?style=flat"></a>

**Whose answer should a team trust, and when is another call worth its cost?**

</div>

This repository contains the code, frozen benchmark registries, fitted artifacts, aggregate results, and source provenance for the accompanying paper, titled “MathMage: Weighing Peers and Pricing Scaffolds for Mathematical Reasoning in Multi-Agent Systems.” The preprint is coming soon.

## Overview

Multi-agent systems for mathematical reasoning borrow the classroom's repertoire: peers propose and critique, a judge adjudicates, and a tutor offers hints. Yet the answer is usually a tally. Majority voting counts every answer alike, and fixed-round debate pays for help on every problem, though agreeing models may share a mistake and many problems need no help. On one AIME problem, two of three models answered 111 while the third and a member's program answered 669: a vote returns 111, and 669 is right.

MathMage treats a team of language models as **scaffolding** for a solver, after Vygotsky's zone of proximal development (ZPD), and makes a teacher's judgments explicit. A Bayesian team posterior, grounded in item response theory and fitted on **16 labelled problems** per team, weighs each answer by its source's reliability, an executed program included, and discounts echoes: a member repeating itself, or a reviser copying an answer it was shown. A controller then buys help (a new program, a judge's verdict, a hint, or a peer revision) only while its value of computation, the expected rise in the probability that the best answer is right, clears a frozen price per dollar. Peer revision and its price are fitted on 187 more problems. At test time, no gold answer is read.

Under plans frozen before any call, MathMage was tested against **fourteen baselines** on **144 problems** from contests held after every model's reported training cutoff. No baseline is both more accurate and cheaper; only multi-round discussion scores higher, never significantly, at 1.5 to 3 times the cost. MathMage leads 24 of 28 prespecified comparisons, 11 after Holm correction.

<p align="center">
  <a href="assets/figures/teaser.png">
    <img src="assets/figures/teaser.png" alt="Three panels: peers, a judge, a hint, and a program move a problem from beyond reach into a solver's zone of proximal development; MathMage weighs four candidate answers by reliability instead of counting them, and buys a judge's verdict, a program, a revision, or a hint only when its value of computation clears the price; and a scatter of accuracy against cost per 1,000 problems on the open-weight team's fifth wave, in which MathMage reaches about 79% at 42% of three-round debate's cost and no baseline is both more accurate and cheaper" width="560">
  </a>
  <br>
  <sub><strong>MathMage in one picture.</strong> (1) Peers, a judge, a hint, or an executed program can take a solver beyond what it reaches alone, into its zone of proximal development. (2) MathMage weighs answers by their sources' reliability instead of counting votes (a schematic example), and buys help only while its value per dollar clears a price μ*. (3) On post-cutoff contests, MathMage leads 24 of 28 prespecified comparisons, and no baseline is both more accurate and cheaper (open-weight team shown; every set in <a href="#every-baseline-on-every-set">the frontier below</a>). From the paper.</sub>
</p>

## Contents

- [Key findings](#key-findings)
- [How MathMage works](#how-mathmage-works)
- [Teams and evaluation](#teams-and-evaluation)
- [Results at a glance](#results-at-a-glance)
- [Repository guide](#repository-guide)
- [Using this repository](#using-this-repository)
- [Scope and interpretation](#scope-and-interpretation)
- [Authors](#authors)
- [Citation](#citation)
- [License](#license)

## Key findings

| Finding                                                       | Evidence from the paper                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| :------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **No baseline is both more accurate and cheaper.**      | On the prospective test, 144 problems from five contests held after every member's reported training cutoff, MathMage reaches **82.1%** on the 2026 team and **78.7%** on the open-weight team. It leads **24 of 28** prespecified comparisons with fourteen baselines, **11** after Holm correction. Only multi-round discussion scores higher, by 0.4–2.5 points and never significantly, at **1.5–3×** the cost. Across all five waves, none of the 57 baseline–set pairs is both more accurate and cheaper.                                                                                                                                   |
| **Weighing beats counting.**                            | Added to the members' vote one ingredient at a time, the program as a voter gains 0.1–4.2 points, weighting each author by its fitted ability **2.6–8.9**, and priced scaffolds 1.3–5.3; ability weights are the largest step on five of six sets and tied on the sixth. Pooled over all 821 test problems, MathMage leads the six non-debate baselines by **+4.9 to +13.5** points, each lead surviving Holm correction, and matches debate shown the program (+1.3 points, not significant after correction) at **75%** of its cost.                                                                                                                          |
| **Help is bought where the answer is in doubt.**        | Weighing alone is not enough: MathMage leads the ability-weighted vote with the program by +4.9 points [+3.6, +6.3]. Debate buys a revision from every member on every problem; MathMage buys **0.10–0.76** revisions per problem. Where every member was right, it spent only 9% (2026 team) and 26% (open-weight team) of its extra spending. Where none was, it answered 22.2% and 41.8% correctly against debate's 13.0% and 27.6%, chiefly by buying a second program and the judge's verdict. Where one or two members were right, debate's blanket round is ahead, by 1.4 and 4.9 points.                                                                             |
| **The team's most capable other is often its program.** | On half of the SAT-style team's MathArena problems the three members give three different answers. There the members' mean accuracy is 11%, while the program is right on **56%** of the problems for which it returns an answer (open-weight team: 10% and **73%**). The fitted model ranks the program first on the SAT-style and open-weight teams, and removing it costs 6.8 and 7.8 points on the original suites.                                                                                                                                                                                                                                                 |
| **A teammate's worked steps rescue more than a hint.**  | In a graded-help trial on fifth-wave members that answered wrongly while a teammate answered rightly, the 2026 team's next answer was right after a retry **22.8%** of the time, after the deployed and the informed hint 25.0% and 32.6%, and after part of a teammate's correct solution **66.3%** (+43.5 points over a retry, 95% interval [+28.4, +57.6]). Among copies of gpt-oss-120b a retry already rescued 52.4% and the partial solution 62.3% (+9.9 points, not significant), while both hints rescued fewer. A peer revision, which shows every teammate's full solution and the program, rescued **89.1%** and **80.4%** of the same learners. |
| **Sixteen labels suffice to pick answers.**             | On the SAT-style team, held-out stage-0 accuracy stayed at 61–63% as the calibration pool grew from the 16 training problems to over 300 recorded problems (open-weight team: 69–70%), and a Dawid–Skene fit that learns trust from agreement alone trails the posterior on every set, significantly on two. Sixteen labels did not suffice for the revision term, which is fitted on the fourth wave's 187 problems.                                                                                                                                                                                                                                                            |

Accuracy is macro accuracy (benchmarks weighted equally), with bootstrap intervals that resample families of near-duplicate problems, crossed with seeds; cost is the billed price per problem, shared stage-0 calls and the program included, one-off calibration not. Every wave but the first followed a timestamped plan, saved before its new calls, that fixed the problems, baselines, and comparisons, and applied Holm's correction within prespecified families. In all, the study graded 47,085 method–problem–seed runs on 821 test problems for $190.18. A final audit re-graded all 154,249 answers and fixed two grading faults; every number in the paper uses the corrected grades.

## How MathMage works

<p align="center">
  <a href="assets/figures/flow.png">
    <img src="assets/figures/flow.png" alt="A real trace on AIME 2026 II-9 for the SAT-style team: offline, 16 labelled training problems, 10 development families and 187 fourth-wave problems fit the response model, and the knee of an accuracy–cost curve sets the price at 3.6; at stage 0, o3-mini and the program answer 669 while Claude Haiku 4.5 and DeepSeek-V3 answer 111; the members' vote would pick 111, but weighing by ability picks 669 with probability 0.77; ranked by value of computation per dollar, a new program is bought, also says 669 and raises the probability to 0.94; peer revision is not worth its price, and MathMage answers 669 for $0.025 in all, graded correct afterwards" width="900">
  </a>
  <br>
  <sub><strong>MathMage on one problem, a real trace</strong> (AIME 2026 II-9, SAT-style team; bar lengths are schematic). (1) Offline, 16 labelled problems fit each author's ability θ; one maximal run on 10 development families, replayed at every price, sets μ* at its knee. (2) Members solve alone; a program runs. (3) The members' vote would pick 111; weighing by ability picks 669 (P = 0.77). (4) The best value per dollar, a new program (37 > μ* = 3.6), is bought; (5) it also says 669 (P = 0.94). (6) Revision is not worth its price (on this team μ<sub>D</sub> = μ*). (7) MathMage answers 669; gold is read only to grade it. From the paper.</sub>
</p>

1. **Calibrate once per team, then freeze.** Fit the response model on 16 labelled training problems (eight from AIME 2023, eight from HMMT February 2025): each author's ability, the program's included, the spread of difficulty, same-author correlation, how often wrong answers collide, an item-level trap type, evidence likelihoods, and hint lifts. Choose the price μ* on 10 development families by a knee rule: among prices whose accuracy lies within one point of the best, the one with the lowest mean cost. Fit peer revision's three parameters on the recorded debate revisions of the fourth wave's 187 problems and choose its price μ<sub>D</sub> by the same rule; the full method runs at μ<sub>D</sub>. Freeze everything before any test call.
2. **Solve alone.** In stage 0, each member solves the problem alone and ends with a certificate that lists its load-bearing claims. The coder also writes a program without seeing the other solutions; its executed answer is one more source, with a reliability of its own. Short checking programs test some certificate claims, and answers that agree symbolically or numerically form one cluster.
3. **Weigh the answers.** The posterior gives every candidate answer, and an answer no one has proposed yet, a probability of being right, averaging over the problem's difficulty and item type. It discounts echoes: a member repeating its own answer, or a reviser landing on an answer it was shown. A reliability-weighted vote is its special case.
4. **Price each scaffold.** Predict each affordable scaffold's value of computation: a fresh attempt, an alternative program, a diversified re-solve, a review of one candidate, the judge's verdict, or a tutor's hint in one of four formats (strategic, decomposition, Socratic, diagnosis) followed by a re-solve. Buy the best by value per dollar while it clears the price, within caps of four scaffolds, twenty calls, and $0.20 per problem.
5. **Then offer peer revision.** Once the scaffolds stop, price one member's revision, or a whole round, the same way. A member revises once, after reading its teammates' stage-0 solutions and the program.
6. **Answer, then grade.** Return the posterior's most probable answer. Reference answers stay in a sealed vault that only the grader reads, after the method has committed.

The next scaffold is chosen by value per dollar, whatever the price, so the run at any price is a prefix of the maximal run (μ = 0): one trace replays the scaffold phase at every price threshold.

## Teams and evaluation

| Team                  | Members                                                                                                                                                                             | Waves            | Implementation                                     |
| :-------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------- | :------------------------------------------------- |
| **SAT-style**   | o3-mini at low reasoning effort, Claude Haiku 4.5 (the judge), and DeepSeek-V3, which also writes the program: SAT's roster, with Haiku in place of the retired Claude Sonnet 4      | First three      | [`mathmage/`](mathmage/), [`configs/`](configs/) |
| **Open-weight** | Three independent instances of gpt-oss-120b at low reasoning effort, one of which writes the program                                                                                | All five         | [`lanes/open_weight/`](lanes/open_weight/)        |
| **2026**        | The SAT-style team with GPT-5-mini at low reasoning effort (the judge) in place of o3-mini, which OpenAI retired before the fourth wave; recalibrated on the same training problems | Fourth and fifth | [`lanes/sat26/`](lanes/sat26/)                    |

Each team's judge is its most discerning member on the training problems. The study ran in five waves, each under its own plan, and three follow-ups:

- **First wave: the original suites.** E1 (SAT-style team, 237 problems) adapts SAT's collection: AIME 2024–2026, HMMT February 2026, and the 114 text-only TheoremQA physics problems. E2 (open-weight team, 580 evaluations) is AIME 2024 and 2025 over eight seeds plus 100 MATH-500 problems.
- **Second and third waves: the MathArena 2025–26 contests.** AIME 2026, HMMT February 2026 and November 2025, and BrUMO, CMIMC, and SMT 2025 (216 problems; with AIME 2025, 1,968 evaluations on the open-weight team), and the rest of the original baseline matrix.
- **Fourth wave: 187 new problems** from five contests held between November 2025 and April 2026 (HMMT November 2025 and February 2026, PUMaC 2025, CMIMC 2026, and BrUMO 2026), with a mechanism layer of response banks, scaffold sweeps, and a crossed hint trial. Its recorded debate revisions fit the peer-revision term.
- **Fifth wave: the prospective test.** 144 new problems from five further contests held between October 2025 and November 2026 (the Purple Comet Math Meet 2026, the 28th Philippine Mathematical Olympiad, the New York State Math League 2026, the Caltech Math Meet 2026, and HMMT November 2026), in two batches, each frozen in its own plan before its calls.
- **Follow-ups.** Two parity follow-ups showed universal self-consistency, mixture-of-agents, and debate MathMage's executed program on every set; a third added nine published methods and a graded-help trial on the fifth wave's problems.

Every problem of the fourth and fifth waves postdates the reported training cutoff of every member that ran it.

Majority voting, universal self-consistency (USC), debate, and mixture-of-agents (MoA) reuse the members' stage-0 solutions; self-consistency draws its own samples at about matched cost (on the fifth wave, five samples of the strongest member). USC, MoA, and debate are also run with the coder's program in their prompts, and every judge-based method, MathMage included, uses the team's judge. Debate runs one round, fixed in every plan. On the fifth wave, nine published methods join them, reusing the team's solutions or samples where their protocols allow: debate for two and three rounds, ReConcile, Xolver, Self-Refine, Dynamic Cheatsheet, Self-MoA, CISC, and program-of-thought self-consistency. Adaptive-Consistency, early-stopping self-consistency, and cascades are replayed.

## Results at a glance

### Prospective test on post-cutoff contests

Macro accuracy (%) and cost per 1,000 problems on the fifth wave's 144 problems (2026 team: one seed; open-weight team: eight). **Bold** marks each column's most accurate method; <sup>∗</sup> marks a baseline over which MathMage's lead survives Holm correction within its prespecified family (the fifth wave's five comparisons or the follow-up's nine).

| Method                              | 2026 team<br>accuracy | 2026 team<br>$ per 1k | Open-weight<br>accuracy | Open-weight<br>$ per 1k |
| :---------------------------------- | :--------------: | :--------------: | :--------------: | :--------------: |
| Majority vote                       | 74.4<sup>∗</sup> |                                  16.2                                  | 62.5<sup>∗</sup> | 1.17 |
| Strongest member, SC@5              |       76.7       |                                  26.7                                  | 65.2<sup>∗</sup> | 1.95 |
| CISC                                |       77.9       |                                  30.4                                  | 66.1<sup>∗</sup> | 2.18 |
| Program-of-thought self-consistency | 61.6<sup>∗</sup> |                                   4.4                                   |       77.4       | 0.77 |
| Weighted vote + program             |       79.1       |                                  17.1                                  |       74.6       | 1.32 |
| USC + program                       |       78.9       |                                  18.7                                  | 70.9<sup>∗</sup> | 1.40 |
| MoA + program                       |       77.5       |                                  20.1                                  | 70.8<sup>∗</sup> | 1.58 |
| Self-MoA                            |       76.7       |                                  29.8                                  | 70.2<sup>∗</sup> | 2.31 |
| ReConcile + program                 |       82.5       |                                  37.6                                  |       76.4       | 2.56 |
| Debate + program                    |       80.5       |                                  37.6                                  |       77.0       | 2.37 |
| &emsp;two rounds                    |       83.5       |                                  55.2                                  |       78.2       | 3.36 |
| &emsp;three rounds                  |  **84.6**  |                                  72.7                                  |  **79.4**  | 4.32 |
| Adaptive debate + program           |       80.5       |                                  31.4                                  |       77.0       | 2.01 |
| Self-Refine                         |       78.8       |                                  12.0                                  | 63.5<sup>∗</sup> | 1.27 |
| Dynamic Cheatsheet                  | 70.8<sup>∗</sup> |                                  13.7                                  | 47.1<sup>∗</sup> | 0.64 |
| Xolver + program                    |       76.7       |                                  49.1                                  |       75.6       | 3.10 |
| **MathMage**                  |       82.1       |                                  24.1                                  |       78.7       | 1.80 |
| &emsp;without revision              |       81.9       |                                  19.9                                  |       76.4       | 1.71 |

Standard errors are 2.9–3.9 points, and vote ties are broken at random. SC@5: five samples of the strongest member; CISC: confidence-informed self-consistency. The weighted vote and adaptive debate are descriptive. MathMage's revisions are replayed: when it buys one, it receives that member's revision from the same problem's debate run, at its recorded cost.

### Every baseline on every set

<p align="center">
  <a href="assets/figures/frontier.png">
    <img src="assets/figures/frontier.png" alt="Scatter of accuracy difference from MathMage against cost relative to MathMage on a log scale, for 57 baseline–set pairs from all five waves: majority vote; self-consistency, CISC, and program-of-thought self-consistency; Self-Refine, Dynamic Cheatsheet, and Xolver; universal self-consistency with the program; mixture-of-agents and Self-MoA; and debate and ReConcile. No pair is more accurate and cheaper, 23 are less accurate and costlier, and the five above MathMage cost 1.3 to 3 times as much" width="560">
  </a>
  <br>
  <sub><strong>Accuracy and cost together.</strong> Every observed baseline–set pair, both teams and all five waves, against MathMage: the difference in accuracy against cost as a multiple of MathMage's (log scale; hollow markers: the first four waves). None of the 57 pairs is both more accurate and cheaper; 52 are less accurate, and in 34 the unadjusted interval for MathMage's lead excludes zero. The five that edge it, by 0.4–2.5 points and none significantly, cost 1.3–3.0× as much. DC: Dynamic Cheatsheet; PoT-SC: program-of-thought self-consistency. From the paper.</sub>
</p>

Pooled post hoc over all 821 test problems (1,428 team–problem pairs): the six sets of the first four waves, replayed with the revision term fitted on the fourth wave (its own sets cross-fitted), and the fifth wave. The lead is MathMage minus the method, in points, with an unadjusted 95% interval; <sup>∗</sup> marks a lead that survives Holm correction over the column's nine. The last two columns give the lead without the fourth wave, where revision was fitted, and each method's cost relative to MathMage's.

| Method                    |    Accuracy    |     MathMage's lead [95% CI]     | Sets led | Lead without the fourth wave | Cost (× MathMage) |
| :------------------------ | :------------: | :-------------------------------: | :------: | :--------------------------: | :----------------: |
| Majority vote             |      61.8      | +13.5<sup>∗</sup> [+11.5, +15.5] |   8/8   |      +12.8<sup>∗</sup>      |        0.64        |
| Self-consistency          |      64.0      | +10.8<sup>∗</sup> [+8.8, +12.7] |   8/8   |      +10.9<sup>∗</sup>      |        1.05        |
| Program first             |      66.4      |  +8.8<sup>∗</sup> [+7.1, +10.6]  |   8/8   |      +6.9<sup>∗</sup>      |        0.70        |
| Weighted vote + program   |      70.3      |  +4.9<sup>∗</sup> [+3.6, +6.3]  |   8/8   |      +3.8<sup>∗</sup>      |        0.70        |
| USC + program             |      68.9      |  +6.4<sup>∗</sup> [+4.8, +8.1]  |   8/8   |      +5.4<sup>∗</sup>      |        0.84        |
| MoA + program             |      69.7      |  +5.6<sup>∗</sup> [+3.9, +7.4]  |   8/8   |      +5.2<sup>∗</sup>      |        0.91        |
| Debate + program          |      73.9      |         +1.3 [+0.2, +2.5]         |   7/8   |             +0.8             |        1.33        |
| Adaptive debate + program |      73.9      |         +1.3 [+0.2, +2.5]         |   7/8   |             +0.8             |        1.18        |
| **MathMage**        | **75.3** |                                  |          |                              |        1.00        |
| &emsp;without revision    |      72.9      |  +2.4<sup>∗</sup> [+1.3, +3.5]  |   7/8   |             +1.2             |        0.89        |

Program first returns the program's answer whenever it gave one and the members' vote otherwise.

### The team's zone of proximal development

Like dynamic assessment, the help ladder measures a learner's zone by the least help that lets it succeed. Its learners are members that answered a fifth-wave problem wrongly while a teammate answered it rightly (92 on the 2026 team, 403 on the open-weight team); from the same recorded state, each kind of help runs in a separate branch. *Rescued* is the share whose next answer is right, with help that the leakage screen withheld counted as no rescue; *delivered* is the share of help the screen let through.

| Help                                                                          | 2026 team<br>rescued (%) | 2026 team<br>delivered (%) | Open-weight<br>rescued (%) | Open-weight<br>delivered (%) |
| :---------------------------------------------------------------------------- | :------------------: | :--------------------: | :--------------------: | :----------------------: |
| Z0: a fresh attempt                                                           |         22.8         |          100          |          52.4          |           100           |
| Z1: the deployed hint, written from the problem and the learner's certificate |         25.0         |           79           |          24.6          |            48            |
| Z2: an informed hint, written with the tutor's solution in view               |         32.6         |           74           |          35.7          |            51            |
| Z3: a partial solution, the tutor's own without its last steps and answer     |         66.3         |           73           |          62.3          |            70            |
| Z4: a peer revision, after every teammate's full solution and the program     |         89.1         |          100          |          80.4          |           100           |

Under the fitted models the proximal zone is thin: at τ = ½ a hint beats two fresh attempts only if it lifts ability by more than 0.88/a, and none of the fitted hint lifts does. Help opens a proximal band only if its lift exceeds what more retries reach, and a hint that withholds the solution's steps rarely does.

<p align="center">
  <a href="assets/figures/zpd.png">
    <img src="assets/figures/zpd.png" alt="Three panels: success probability against problem difficulty for one attempt, two attempts, and hints from right and wrong tutors, with a narrow hatched proximal zone; the proximal-zone share of each model falling from about 13 percent to near zero as the number of fresh attempts offered instead of one hint grows; and bars of initially wrong members rescued by one attempt, two attempts, a placebo, a wrong tutor's hint, and a right tutor's hint for both teams" width="900">
  </a>
  <br>
  <sub><strong>The zone of proximal development of a language-model team.</strong> (a) o3-mini under its fitted model: hatched, the proximal zone against one retry; two retries reach τ = ½ at a harder difficulty than a right tutor's hint. (b) The proximal share against the number K of retries offered instead of one hint: about 13% for SAT-style members at K = 1, at most 0.1% at K = 2. (c) The fourth wave's randomized hint trial: initially wrong members with a right tutor rescued by each arm (95% intervals; hollow: delivered hints only). From the paper's appendix.</sub>
</p>

## Repository guide

> [!NOTE]
> **What this release covers.** Code, registries, and aggregate results for all five waves and the three follow-ups; the artifacts that the later waves fitted and froze (MathMage-D's revision term and CISC's temperatures); and every method's per-problem outcomes on the fifth wave. Every aggregate file was recomputed with the grading audit's corrected grades, so its values are the paper's. The recorded model responses are not bundled (see [Inspect or reproduce the analyses](#inspect-or-reproduce-the-analyses)).

| Path                                                  | Contents                                                                                                                                  |
| :---------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------- |
| [`mathmage/`](mathmage/) | Posterior, policy, team engine, prompts, calibration, grading, provider client, and sandboxed tools: the SAT-style team's package |
| [`configs/`](configs/) | Model, routing, and spending configuration for the root package |
| [`lanes/open_weight/`](lanes/open_weight/) | The open-weight team's package and configuration, its launcher, its effort-selection protocol, and the training-only pilot that applied it |
| [`lanes/sat26/`](lanes/sat26/)                       | The 2026 team's package and configuration                                                                                                 |
| [`scripts/`](scripts/) | Registry builders, mock and live entry points, wave drivers, the grading guards, and the provenance check |
| [`analysis/`](analysis/) | Estimators, contrasts, robustness checks (`checks/`), the grading audit, and figure code for every wave and follow-up |
| [`data/registry/`](data/registry/) | Original problems, family and split assignments, named subsets, data card, and the separate answer vault |
| [`data/registry_ext/`](data/registry_ext/)           | Further MathArena 2025–26 contest problems and their provenance                                                                          |
| [`data/registry_v6/`](data/registry_v6/) | The fourth wave's 187 problems: source transcriptions, curation decisions, and hash manifest |
| [`data/registry_v8/`](data/registry_v8/) | The fifth wave's first batch, 117 problems: source transcriptions, curation decisions, and hash manifest |
| [`data/registry_v8c/`](data/registry_v8c/) | Its second batch, 27 problems from HMMT November 2026 |
| [`results/tables/`](results/tables/) | Aggregate JSON summaries for every wave and follow-up, recomputed with the audited grades, and the fifth wave's per-problem outcomes |
| [`results/artifacts/`](results/artifacts/) | MathMage-D's fitted revision term and prices, and CISC's temperatures, as the plans bound them |
| [`results/checks/`](results/checks/) | Outputs of the robustness checks in `analysis/checks/` |
| [`results/grading_audit/`](results/grading_audit/) | The grading audit's summary and per-program report |
| [`results/provenance.json`](results/provenance.json) | Source hashes that the frozen plans and manifests recorded before their calls                                                             |
| [`tests/`](tests/) | Tests of inference, calibration, policy, grading, label isolation, execution, and accounting |
| [`docs/reproducibility.md`](docs/reproducibility.md) | Code map, data provenance, recorded-run requirements, and release edits |

### Experiment map

| Stage                                                                         | Entry points                                                                                                                                                                       |
| :---------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Pilots and calibration                                                        | `scripts/pilot.py`, `scripts/offline_phase.py`, `lanes/open_weight/pilot_effort.py`                                                                                          |
| First wave: original suites, ablations, and ZPD continuations                  | `scripts/run_paid_program.py` (SAT-style), `lanes/open_weight/run_lane.py` (open-weight); single-study runners `scripts/run_e1_sat.py`, `run_ablations.py`, `run_zpd.py` |
| Second and third waves: MathArena 2025–26 contests and the baseline matrix   | `scripts/v4_followup.py`, `scripts/v5_followup.py`                                                                                                                             |
| Fourth wave: fresh set, mechanism layer, hint trial, and refitting             | `scripts/v6_followup.py`, `scripts/v6_fit.py`, `scripts/v6_guarded.py`                                                                                                       |
| First parity follow-up: baselines shown the program on the fourth wave's sets | `scripts/v7_parity.py` |
| Second parity follow-up: baselines shown the program on the remaining sets | `scripts/v8_parity.py` |
| Fifth wave: the prospective test of MathMage with priced peer revision | `scripts/v8_fresh.py`, `scripts/v8_mathmage_d.py`, `scripts/v8_fit_d.py`, `scripts/v8_data.py` |
| Third follow-up: nine published methods and the help ladder | `scripts/v9_wave.py`, `scripts/v9_fit.py` |
| Grading audit, and the analyses of the fifth wave and the follow-ups | `analysis/grading_audit.py`, `analysis/run_audited.py`, `analysis/v8_results.py`, `analysis/v9_results.py` |

The `v4`–`v9` script names are the identifiers under which the saved plans record the later waves and follow-ups: `v4` and `v5` the second and third waves, `v6` the fourth, `v7` the first parity follow-up, `v8` the second parity follow-up and the fifth wave, and `v9` the third follow-up; later drivers import earlier ones. `scripts/run_e2_xolver.py` keeps the name of the original E2 interface, built for a Qwen3-32B roster; the paper's open-weight team replaced that roster, as `lanes/open_weight/PROTOCOL.md` records.

### Paper provenance

Details that the paper leaves out, kept here for reproducibility:

- **Plans** (prefixes of the SHA-256 digests that every worker checked, freeze times in UTC, 2026). Wave 2 `9059dd14` (19 Oct 14:10); wave 3 `176be261` (20 Oct 17:44); wave 4 `31947c37` and `35bde66e` (24 Oct 07:20 and 10:47); first parity follow-up `b7217454` (25 Oct 08:08); second parity follow-up `c29178e0` (14 Nov 10:50); fifth wave, batch b `1849bec0` (14 Nov 14:50) and batch c `dbd90dcf` (14 Nov 22:06); third follow-up `fe995e78` (fourth-wave fitting, 18 Nov 18:34) and `269e868c` (fifth-wave runs, 18 Nov 20:03). The plan files label comparisons H1–H3 (wave 2), H6–H8 (wave 3), H9–H10 (wave 4), P1–P2 (first parity follow-up), A1–A4 (second parity follow-up), D1–D2 with secondary analyses E1–E5 (wave 5), and families L and Z (third follow-up); the paper names them in words.
- **Operational amendments**, each logged in the program's amendment log: extra worker processes that traverse the same units in reverse order; one HTTP 502 and several network drops, reconciled against provider usage records with the worst-case cost kept on the ledger; ledger compactions; changes of worker count; one correction.
- **Budget.** Spending caps of $75, then $151, $155.5, and $230.8. The first three waves cost $67.06, the fourth wave $49.94, the two parity follow-ups $4.73 and $11.47, the fifth wave $15.26, and the third follow-up $31.89, with $9.45 more for its fitting runs on the fourth wave and its pilot; with $0.38 of earlier pilot and offline calls, the total is $190.18. Interrupted calls are booked at worst-case cost, so the ledger slightly exceeds the providers' usage records.
- **o3-mini retirement.** Before the fourth wave every o3-mini request returned HTTP 404 (`model_not_found`), hence the 2026 team.
- **Fresh-set screening.** Near-duplicates were screened with Python `difflib` (SequenceMatcher ratio ≥ 0.85 on normalized text), the fifth wave's against every earlier wave's problems; each wave's registry, answer vault, transcriptions, and manifest are hashed into its plan.
- **Fourth-wave operations.** Stage-1 and stage-2 plan files, checked by hash by every worker; a grading guard runs the frozen equivalence check in a child process (30 s deadline, memoised results, 0.75 s for answers that already hit the deadline; verified identical on 31 test pairs).
- **Grading audit (17–18 Nov).** Under heavy load that guard graded right answers wrong, and the frozen numeric check accepts an infinite answer for any finite gold answer. `analysis/grading_audit.py` re-graded every recorded answer unguarded and wrote the corrected rows to an overlay (the recorded files stay untouched); `analysis/v6_results.py` installs it, with the same robust equivalence, for every analysis, and `analysis/run_audited.py` replaces `scripts/v6_guarded.py` for analyses that grade. Reported runs, the fourth wave's hint and dense trials included: 154,249 answers, 475 wrong to right, 80 infinite answers right to wrong, and five fallback answers re-chosen ([`results/grading_audit/report.json`](results/grading_audit/report.json)).
- **Batch c freeze.** Before batch c's plan froze, batch b's analysis had run once by script as a code test, with only its exit code read. A first freeze recorded batch b's jobs because of a driver bug and was discarded before any call; `scripts/v8_prereg_c.py` froze the plan again with the unchanged driver. The analysis plan that batch c inherits verbatim carries a timing sentence that describes batch b.

## Using this repository

### Install and check

Use Python **3.11 or newer**. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e '.[dev]'
python -m pytest
```

### Verify the frozen sources

```bash
python scripts/verify_provenance.py
```

Before its first model call, every plan and manifest of the study recorded SHA-256 hashes of what it would run. This command recomputes the 45 recorded bindings that this release can reproduce: the protocol digests of the three team packages, the drivers, the model configurations, the registries, the fitted artifacts, and the grading audit module. It should report `45 of 45 recorded bindings reproduced`: the frozen code, configurations and data here are byte for byte those that the recorded runs bound. The [reproducibility guide](docs/reproducibility.md#source-provenance-and-release-edits) lists the few files that differ from the development tree.

### Run a small mock study

```bash
python scripts/pilot.py --limit 3
python scripts/offline_phase.py --train-limit 2 --dev-limit 2 --no-public-logs
python scripts/run_e1_sat.py --limit 3 --artifacts runs/offline_sat_mock/artifacts.json
python scripts/run_ablations.py --limit 2 --artifacts runs/offline_sat_mock/artifacts.json
```

These commands default to **mock mode**, need no API key or network access, and write synthetic responses under `runs/`. They exercise collection, calibration, evaluation and the ablations; their scores are not the paper's results. `--no-public-logs` skips the optional download of public MathArena responses, and mock artifacts are marked synthetic, so they cannot authorize a live run.

### Inspect or reproduce the analyses

The aggregate summaries in [`results/tables/`](results/tables/) can be read directly: `v8_results.json` holds the fifth wave's prespecified comparisons, `v9_results.json` the published baselines and the help ladder, and `v8_holistic.json` the comparison over all 821 test problems. Three figures of the first four waves redraw from them without any model call:

```bash
python analysis/fig_frontier.py --draft
python analysis/fig_cost.py --draft
python analysis/fig_v6.py --draft
```

**Raw live runs are not bundled.** Recomputing the paper's statistics needs the recorded agent outputs, graded records, frozen calibration artifacts, and manifests; the follow-up drivers, including their `mocktest` modes, need them as well. With them in place, `python analysis/run_audited.py analysis/v9_results.py --package sat26` reruns an analysis under the grading audit; the [reproducibility guide](docs/reproducibility.md) gives the expected layout. A new live study reads `OPENROUTER_API_KEY`, prices an itemized plan with `--live --estimate`, and runs only with that plan's `--approved-plan` identifier, under a budget ledger.

## Scope and interpretation

- **The scope is narrow.** The study covers English mathematics and physics problems with checkable final answers, solved by three-member teams of low-effort or mid-tier models, on problems where an executed program can help. Every method runs the members at the reasoning effort fixed in its team's plan, so the comparisons hold the team fixed and vary how it is used. Without executable checks the posterior reduces to weighted, echo-discounted voting with a judge, which was not tested.
- **Inference is label-free; calibration is supervised.** MathMage uses labels that the label-free baselines do not: per team, 16 training problems, 10 development families, and the fourth wave's 187 problems for the revision term (the ability-weighted vote uses the same 16). Reference answers and source solutions are kept apart from the problem views sent to agents. Calibration is repeated whenever a member changes, a one-off cost that the per-problem costs leave out.
- **Revisions are replayed.** MathMage's revisions are the recorded first-round calls of debate shown the program. A revision's prompt holds only stage-0 material, so the recorded response and its billed cost are what MathMage would have received; but the controller with revision did not run end to end live, so its latency is reconstructed.
- **Probabilities depend on the fitted model.** Posterior confidence and zone assignments are model-based estimates, not labels observed problem by problem. Prices are coherent within the model but need not be calibrated: on the open-weight team a second program was predicted to add 8.3 points and added 1.7.
- **Execution supplies evidence, not proof.** A program that returns an answer need not model the problem faithfully, and certificate checks and reviews are fallible evidence.
- **Hint screening has limits.** Structural screens reject obvious answer leakage; they do not establish semantic non-leakage or that a hint leaves meaningful work for its recipient.
- **Tool availability changes the experiment.** Generated Python runs in an isolated Docker backend or an explicitly selected local-process backend, which offers only limited isolation. Live tool-enabled methods need their selected runtime and matching calibration artifacts.
- **A post-cutoff date lowers one contamination risk.** The fourth and fifth waves postdate every member's reported training cutoff. A later release date lowers the risk that a problem was seen in training; it does not rule it out.
- **The recorded settings are historical.** Model identifiers, provider routing, token limits, and prices describe the study as run, and a provider may update a model behind a stable identifier. OpenAI has retired o3-mini, so the SAT-style team cannot be rerun as recorded; the 2026 team is its replacement and ran one seed per problem.
- **Some baselines are reimplemented.** ReConcile, Xolver, Self-Refine, and Dynamic Cheatsheet run from their papers' protocols and, where released, their prompts, on these teams and problems, with the adaptations the paper lists; SAT's own roster can no longer be run.

See the paper's limitations section for the full account.

## Authors

Withheld for anonymity.

## Citation

Citation details will be added once the paper is de-anonymized.

## License

The code is released under the [MIT License](LICENSE). Benchmark problems, solutions, and source materials keep their original licenses and attribution requirements. The fourth and fifth waves' problems were transcribed from the organizers' public problem and solution files (HMMT, PUMaC, CMIMC, BrUMO, Purple Comet, the Philippine Mathematical Olympiad, NYSML, and the Caltech Math Meet): the problems remain theirs, the transcriptions are released for research use with a source link and attribution for every item, and any will be removed on an organizer's request. MathArena's data are used under their release terms, and the Dynamic Cheatsheet prompts in [`scripts/v9_prompts/`](scripts/v9_prompts/) keep their authors' MIT license. Provenance is recorded with the registries (see the [reproducibility guide](docs/reproducibility.md#data-and-provenance)).
