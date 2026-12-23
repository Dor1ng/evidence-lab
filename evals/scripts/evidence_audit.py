"""Recompute historical results by question ID, without executing a model."""

import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess
import zipfile

from evals.run_eval import _questions_sha256, _corpus_sha256, load_questions
from evals.scripts import build_v1_report as v1

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "evals"
ARCHIVE = ROOT.parents[1] / "archive/evidence-lab"
R0 = "week6-pool-20-linear-w50-ctx5-r0"
CASES = {
    **{R0[:-1] + str(i): ("all", [R0[:-1] + str(i)]) for i in range(3)},
    "sprint-vector": ("dev", ["zip:retrieval-vector"]),
    "sprint-hybrid": ("dev", ["zip:retrieval-dev"]),
    "01-vector": ("dev", ["task01-dev-vector-only"]),
    "01-linear": ("dev", ["task01-dev-linear"]),
    "02-linear-full": (
        "all",
        ["task02-full-dev-vector-gateoff", "task02-full-test-vector-gateoff"],
    ),
}
# Review of returned answers against the frozen expected_answer in the raw run.
# Missing/refused answerable items are scored separately as incorrect.
INCOMPLETE = {
    "E05": "提到与 CLI 共用服务，未明确列出两种导入入口",
    "E06": "未完整交代 Week 4 与 Week 5–6 的阶段边界",
    "E26": "缺 0.4/0.6 权重及 C1–C3 对应关系",
    "E28": "未说明候选、耗时、费用和 SQLite 持久化",
    "E31": "未交代冲突题的评测拒答要求",
    "E36": "未明确无引用且无错误的要求",
}


def index(rows, expected=None):
    mapping = {}
    for row in rows:
        if row["id"] in mapping:
            raise ValueError("duplicate " + row["id"])
        mapping[row["id"]] = row
    if expected is not None and set(mapping) != set(expected):
        raise ValueError(f"unexpected/missing IDs {set(mapping)^set(expected)}")
    return mapping


def splits(all_ids, data):
    dev, test = set(data["dev"]), set(data["test"])
    if (
        dev & test
        or dev | test != set(all_ids)
        or len(data["dev"]) + len(data["test"]) != len(all_ids)
    ):
        raise ValueError("invalid partition")
    return {"all": set(all_ids), "dev": dev, "test": test}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf8").strip()


def load(name):
    if name.startswith("zip:"):
        path = "output/evidence-lab-sprint-final/" + name[4:] + ".jsonl"
        with (ARCHIVE / "history-20261217.csv").open(encoding="utf-8-sig") as f:
            checksum = next(r["sha256"] for r in csv.DictReader(f) if r["path"] == path)
        with zipfile.ZipFile(ARCHIVE / "history-20261217.zip") as z:
            raw = z.read(path)
        if sha256(raw).hexdigest().lower() != checksum.lower():
            raise ValueError("archive checksum mismatch")
        path = "history-20261217.zip!" + path
    else:
        path = (
            "evals/reports/evidence-audit/blind.jsonl"
            if name == "blind"
            else "evals/results/" + name + ".jsonl"
        )
        raw = (ROOT / path).read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    config = rows[0]["experiment_config"]
    if any(row["experiment_config"] != config for row in rows):
        raise ValueError("mixed configuration " + path)
    return rows, dict(path=path, sha256=sha256(raw).hexdigest(), config=config)


def coverage(q, hits, exact=False):
    return sum(
        any(
            v1.retrieval_evidence_is_covered(e, [h])
            and (
                not exact
                or v1.normalize_whitespace(e["quote"])
                in v1.normalize_whitespace(h.get("text", ""))
            )
            for h in hits
        )
        for e in q["expected_sources"]
    )


def audit(name, scope, files, questions, groups, nli):
    sources, results = [], []
    for file in files:
        records, meta = load(file)
        split = meta["config"].get("dataset_split", "all")
        index(records, groups[split])
        meta["same_question_hash"] = meta["config"][
            "dataset_sha256"
        ] == _questions_sha256([q for k, q in questions.items() if k in groups[split]])
        sources.append(meta)
        results.extend(records)
    rs = index(results, groups[scope])
    qs = [q for k, q in questions.items() if k in rs]
    rows = [rs[q["id"]] for q in qs]
    generated = name.startswith("week6") or name == "02-linear-full"
    review = name == R0
    if review:
        if {v["source_sha256"] for v in nli} != {sources[0]["sha256"]}:
            raise ValueError("NLI source mismatch")
        if Counter((v["id"], v["claim_id"]) for v in nli) != Counter(
            (r["id"], c["claim_id"]) for r in rows for c in r["claims"]
        ):
            raise ValueError("NLI alignment failed")
    details = []
    for q, r in zip(qs, rows, strict=True):
        total = len(q["expected_sources"])
        candidate, selected = r["candidate_hits"][:5], r["selected_hits"]
        recalled = coverage(q, candidate)
        refused = r["answer"].strip() == v1.INSUFFICIENT_EVIDENCE_ANSWER
        ok, reasons = v1.score_result(q, r) if generated else (None, [])
        stages = []
        if recalled < total:
            stages.append("recall")
        if coverage(q, selected) < total:
            stages.append("context")
        if r["errors"]:
            stages.append("runtime")
        if generated and not ok:
            stages.append(
                "validation"
                if r["errors"] or any("cited" in x for x in reasons)
                else "generation"
            )
        fact = reason = None
        if review and q["answerable"]:
            reason = (
                "未给出答案"
                if refused or not r["answer"].strip()
                else INCOMPLETE.get(q["id"])
            )
            fact = not reason
            if not fact and "generation" not in stages:
                stages.append("generation")
        details.append(
            dict(
                id=q["id"],
                trace_id=r["trace_id"],
                query_changed=q["query"] != r["query"],
                expected=total,
                recall=recalled,
                exact_candidate=coverage(q, candidate, True),
                selected=coverage(q, selected),
                exact_selected=coverage(q, selected, True),
                strict=ok,
                reasons=reasons,
                stages=stages,
                errors=r["errors"],
                latency_ms=r["latency_ms"],
                fact=fact,
                fact_reason=reason,
                refused=refused if generated else None,
                answerable=q["answerable"],
            )
        )
    recall = v1.calculate_recall_at_5(qs, rows)
    assert recall[0] == sum(x["recall"] for x in details)
    result = dict(
        sources=sources,
        recall=recall,
        n=len(details),
        changed_queries=[x["id"] for x in details if x["query_changed"]],
        errors=sum(bool(x["errors"]) for x in details),
        total_latency_ms=sum(x["latency_ms"] for x in details),
    )
    for k in ["exact_candidate", "selected", "exact_selected"]:
        result[k] = [sum(x[k] for x in details), recall[1]]
    if generated:
        result.update(
            strict=[sum(x["strict"] for x in details), len(details)],
            citation=v1.calculate_citation_validity(rows),
            structural=v1.calculate_supported_claim_ratio(rows),
        )
        for flag, k in [(True, "false_refusal"), (False, "refusal")]:
            group = [x for x in details if x["answerable"] == flag]
            result[k] = [sum(x["refused"] for x in group), len(group)]
    if review:
        rated = [x["fact"] for x in details if x["fact"] is not None]
        result.update(
            fact_ai=[sum(rated), len(rated)],
            nli=[sum(x["label"] == "supported" for x in nli), len(nli)],
        )
    return result, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    questions = index(v1.load_jsonl(v1.QUESTIONS_PATH))
    groups = splits(questions, json.loads(v1.SPLITS_PATH.read_bytes()))
    nli = v1.load_jsonl(EVAL / "reports/evidence-audit/nli-r0.jsonl")
    runs = {}
    for name, (scope, files) in CASES.items():
        result, details = audit(name, scope, files, questions, groups, nli)
        runs[name] = result
        (out / (name + ".jsonl")).write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in details),
            encoding="utf8",
        )
        print(name, {k: v for k, v in result.items() if k != "sources"})
    blind = index(load_questions("blind"))
    runs["blind"], details = audit(
        "blind", "blind", ["blind"], blind, {"blind": set(blind)}, []
    )
    (out / "blind-details.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in details),
        encoding="utf8",
    )
    provenance = dict(
        head=git("rev-parse", "HEAD"),
        dirty=git("status", "--short", "--", "app", "evals/scripts", "evals/datasets"),
        working_tree_sha256={
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for base in ["app", "evals/scripts"]
            for p in (ROOT / base).rglob("*.py")
        },
        platform=platform.platform(),
        python=platform.python_version(),
        cpu=platform.processor(),
        audit_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs={
            str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
            for p in [
                v1.QUESTIONS_PATH,
                v1.SPLITS_PATH,
                EVAL / "datasets/holdout-v2.jsonl",
                EVAL / "run_eval.py",
                EVAL / "scripts/build_v1_report.py",
            ]
        },
        current_corpus=_corpus_sha256(),
        question_hash=_questions_sha256(list(questions.values())),
    )
    (out / "summary.json").write_text(
        json.dumps(dict(audit=provenance, runs=runs), indent=2, ensure_ascii=False),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
