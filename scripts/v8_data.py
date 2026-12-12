"""v8 registry: the fifth wave's fresh contests, transcribed from the organizers' official sources.

Sources (all held after every member's reported training cutoff, the latest being Claude Haiku 4.5's July 2025
training data): HMMT November 2026 (General, Theme, Team; Guts), Purple Comet 2026 (High School), the Caltech Math
Meet 2026 (Individual, Tiebreaker), NYSML 2026 (Team, Individual, Tiebreaker) and the 28th Philippine Mathematical
Olympiad (Qualifying Stage Part III, Area Stage Part I).  None had been used by any earlier wave.

Each problem was transcribed from page images of the official problem file, its answer copied from the official
solutions or answer key, and both were re-checked by an independent verifier who recomputed every included answer
(one JSONL file per contest, kept with the registry as ``transcriptions/``).  Only problems with a single exact final
answer are kept; estimation, proof, multiple-choice, set-valued, chained and figure-dependent problems are excluded
with a recorded reason.  As scripts/v6_data.py, plus four checks the fourth wave lacked:
  - the near-duplicate screen (normalized text, difflib ratio >= 0.85) also covers data/registry_v6 and its excluded
    transcription rows, so no fifth-wave problem repeats any problem an earlier wave transcribed;
  - official answers longer than 60 characters are rejected (pathological closed forms stalled grading in wave 4);
  - every official answer must grade correct against itself under the frozen grader (exact_correct);
  - GPT-5-mini's cutoff (2024-05) is recorded with the others.

    python -I scripts/v8_data.py <folder with the transcription JSONL files> [--partial] [--out <dir>]
"""
from __future__ import annotations

import difflib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from mathmage import paths  # noqa: E402
from mathmage.data.registry import Item, Registry, load_registry  # noqa: E402
from mathmage.experiments.artifacts import atomic_json, file_digest  # noqa: E402
from mathmage.grading.vault import VaultRecord, save_vault  # noqa: E402
from mathmage.grading import verify as VERIFY  # noqa: E402

V8 = paths.DATA / "registry_v8"
V6 = paths.DATA / "registry_v6"
EXT = paths.DATA / "registry_ext"
THRESHOLD = 0.85
MAX_ANSWER_CHARS = 60
FILES = ("hmmt_nov_2026", "hmmt_nov_2026_guts", "purple_comet_2026", "cmm_2026", "nysml_2026", "pmo_2025")
REQUIRED = ("item_id", "benchmark", "round", "number", "item_date", "source_url", "problem", "answer",
            "answer_type", "domain", "included", "exclude_reason")
CELL = {name: name for name in FILES}     # one macro-averaging cell per contest file
CUTOFFS = {"o3-mini-low": "2023-10", "gpt-5-mini-low": "2024-05", "deepseek-v3": "2024-07",
           "haiku-4.5": "2025-07 (training data)", "gpt-oss-120b-low": "2024-06"}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def load_rows(folder: Path, partial: bool = False) -> list[dict]:
    rows = []
    for name in FILES:
        path = folder / f"{name}.jsonl"
        if not path.exists():
            if partial:                          # testing only: a provisional registry from finished files
                continue
            raise SystemExit(f"missing transcription file {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                missing = [key for key in REQUIRED if key not in row]
                if missing:
                    raise SystemExit(f"{path.name}: {row.get('item_id')} lacks {missing}")
                rows.append(row)
    ids = [row["item_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate item_id across transcription files")
    return rows


def earlier_problems(out_dir=None):
    """Every problem an earlier wave registered or transcribed: base, extension, v6 items and v6 excluded rows, and,
    when building the second fifth-wave batch (registry_v8c), the first batch's items."""
    out = [(it.item_id, it.split, normalize(it.problem)) for it in load_registry().all()]
    first = paths.DATA / "registry_v8"
    if out_dir is not None and Path(out_dir).resolve() != first.resolve() and (first / "items.parquet").exists():
        out += [(it.item_id, "v8b", normalize(it.problem))
                for it in Registry.from_frame(pd.read_parquet(first / "items.parquet")).all()]
    out += [(it.item_id, it.split, normalize(it.problem))
            for it in Registry.from_frame(pd.read_parquet(EXT / "items.parquet")).all()]
    out += [(it.item_id, "v6", normalize(it.problem))
            for it in Registry.from_frame(pd.read_parquet(V6 / "items.parquet")).all()]
    seen = {i for i, _, _ in out}
    for path in sorted((V6 / "transcriptions").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["item_id"] not in seen and str(row.get("problem", "")).strip():
                    out.append((row["item_id"], "v6-transcribed", normalize(row["problem"])))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    folder = Path(args[0]) if args else None
    if folder is None or not folder.is_dir():
        raise SystemExit(__doc__)
    partial = "--partial" in sys.argv
    out_dir = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else V8
    if "--contests" in sys.argv:                     # a batch: only these contest files (all must exist)
        global FILES
        FILES = tuple(sys.argv[sys.argv.index("--contests") + 1].split(","))
        unknown = [f for f in FILES if f not in CELL]
        if unknown:
            raise SystemExit(f"unknown contests {unknown}")
    rows = load_rows(folder, partial)
    overrides_path = folder / "curation_overrides.json"
    overrides = json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}
    unknown = sorted(set(overrides) - {row["item_id"] for row in rows})
    if unknown and not partial:
        raise SystemExit(f"curation overrides name unknown items: {unknown}")
    for row in rows:
        if row["item_id"] in overrides and row["included"]:
            row["included"], row["exclude_reason"] = False, overrides[row["item_id"]]
    kept = [row for row in rows if row["included"]]
    for row in kept:
        if not str(row["problem"]).strip() or not str(row["answer"]).strip():
            raise SystemExit(f"{row['item_id']}: empty problem or answer")
        if row["item_date"] <= "2025-07":
            raise SystemExit(f"{row['item_id']}: not after every member's cutoff")
        if row["benchmark"] not in CELL:
            raise SystemExit(f"{row['item_id']}: unknown contest {row['benchmark']}")

    reference = earlier_problems(out_dir)
    family, excluded, matches = {}, {}, []
    for k, row in enumerate(kept):
        text = normalize(row["problem"])
        family[row["item_id"]] = f"fam-{row['item_id']}"
        answer = str(row["answer"]).strip()
        if len(answer) > MAX_ANSWER_CHARS:
            excluded[row["item_id"]] = f"official answer longer than {MAX_ANSWER_CHARS} characters"
            continue
        if not VERIFY.exact_correct(answer, answer):
            excluded[row["item_id"]] = "official answer does not grade correct against itself"
            continue
        for item_id, split, other in reference:
            matcher = difflib.SequenceMatcher(None, text, other, autojunk=False)
            if matcher.quick_ratio() >= THRESHOLD and matcher.ratio() >= THRESHOLD:
                matches.append({"new": row["item_id"], "registry": item_id, "split": split})
                excluded[row["item_id"]] = f"near-duplicate of earlier {split} item {item_id}"
        for earlier in kept[:k]:
            matcher = difflib.SequenceMatcher(None, text, normalize(earlier["problem"]), autojunk=False)
            if matcher.quick_ratio() >= THRESHOLD and matcher.ratio() >= THRESHOLD:
                matches.append({"new": row["item_id"], "registry": earlier["item_id"], "split": "new"})
                family[row["item_id"]] = family[earlier["item_id"]]

    items, answers = [], []
    for row in kept:
        if row["item_id"] in excluded:
            continue
        answer = str(row["answer"]).strip()
        items.append(Item(item_id=row["item_id"], benchmark=CELL[row["benchmark"]], source=row["source_url"],
                          problem=str(row["problem"]).strip(), answer_format="exact", domain=row["domain"],
                          family_id=family[row["item_id"]], split="test", item_date=row["item_date"],
                          band="olympiad", kind="olympiad",
                          extra=json.dumps({"contest": row["benchmark"], "round": row["round"],
                                            "number": int(row["number"])})))
        answers.append(VaultRecord(item_id=row["item_id"], answer=answer,
                                   answer_type="integer" if re.fullmatch(r"-?\d+", answer) else "latex",
                                   answer_format="exact", solution=str(row.get("solution_excerpt", ""))))
    out_dir.mkdir(parents=True, exist_ok=True)
    Registry(items).save(out_dir / "items.parquet")
    save_vault(answers, out_dir / "answers.parquet")
    copies = out_dir / "transcriptions"
    present = [name for name in FILES if (folder / f"{name}.jsonl").exists()]
    if copies.resolve() != folder.resolve():
        copies.mkdir(exist_ok=True)
        for name in present:
            shutil.copy2(folder / f"{name}.jsonl", copies / f"{name}.jsonl")
        if overrides_path.exists():
            shutil.copy2(overrides_path, copies / "curation_overrides.json")
    counts = {}
    for row in rows:
        entry = counts.setdefault(row["benchmark"], {"total": 0, "kept": 0, "excluded": {}})
        entry["total"] += 1
        reason = (excluded.get(row["item_id"]) if row["included"] else row["exclude_reason"]) or ""
        if row["included"] and row["item_id"] not in excluded:
            entry["kept"] += 1
        else:
            key = reason.split(":")[0][:60] or "unspecified"
            entry["excluded"][key] = entry["excluded"].get(key, 0) + 1
    manifest = {
        "purpose": "v8 fifth wave: fresh post-cutoff contests transcribed from official sources; earlier registries "
                   "unchanged",
        "items": len(items), "cells": sorted({it.benchmark for it in items}),
        "per_contest": counts, "near_duplicate_threshold": THRESHOLD, "near_duplicates": matches,
        "excluded_after_transcription": excluded,
        "items_sha256": file_digest(out_dir / "items.parquet"), "answers_sha256": file_digest(out_dir / "answers.parquet"),
        "transcriptions_sha256": {name: file_digest(copies / f"{name}.jsonl") for name in present},
        "curation_overrides": overrides,
        "partial_testing_registry": partial,
        "base_registry_sha256": file_digest(paths.REGISTRY / "items.parquet"),
        "ext_registry_sha256": file_digest(EXT / "items.parquet"),
        "v6_registry_sha256": file_digest(V6 / "items.parquet"),
        "training_cutoffs": CUTOFFS,
        "strict_post_cutoff": "every v8 item postdates every member of every team (latest cutoff 2025-07)",
    }
    atomic_json(out_dir / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("items", "cells", "per_contest", "near_duplicates",
                                               "excluded_after_transcription")}, indent=1))


if __name__ == "__main__":
    main()
