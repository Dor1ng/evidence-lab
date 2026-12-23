"""Independent offline NLI proxy for archived claims. No API calls."""

import argparse
import hashlib
import json
from pathlib import Path

from app.claim_semantics import ErlangshenNLIEvaluator, EvidenceQuote


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model = ErlangshenNLIEvaluator(local_files_only=True)
    raw = args.source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        for line in raw.splitlines():
            row = json.loads(line)
            for claim in row["claims"]:
                evidence = [
                    EvidenceQuote(
                        citation_id=e["citation_id"],
                        quote=e["quote"],
                        chunk_id=e["chunk_id"],
                    )
                    for e in claim["evidence"]
                ]
                v = model.evaluate(claim=claim["text"], evidence=evidence)
                print(
                    json.dumps(
                        dict(
                            id=row["id"],
                            claim_id=claim["claim_id"],
                            source_sha256=digest,
                            label=v.label,
                            error=v.failure_reason,
                            model=model.model_id,
                            version=model.model_version,
                        ),
                        ensure_ascii=False,
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    main()
