"""Select a fixed batch-matched repeat from the frozen formal case order."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys


PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from comparison_bench.dataset import load_cases, prompt_for_batch


BATCH_POSITIONS=(1,4,7,10,13,16)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    args=parser.parse_args()
    study=args.study.resolve()
    original=json.loads((study/"luna-direct/config.json").read_text(encoding="utf-8"))
    frozen=study/"frozen-code"
    paths=[frozen/Path(path) for path in original["source_hashes"]]
    for (path,expected) in zip(paths,original["source_hashes"].values()):
        if sha256(path.read_bytes()).hexdigest()!=expected:
            parser.error(f"Source changed: {path}")
    cases={x["id"]:x for x in load_cases(paths)}
    order=original["case_ids"]
    batch_size=original["batch_size"]
    batches=[[cases[cid] for cid in order[i*batch_size:(i+1)*batch_size]] for i in BATCH_POSITIONS]
    if any(len(batch)!=batch_size for batch in batches):
        parser.error("The frozen repeat slots must all be complete batches.")
    selection=study/"repetition-input.jsonl"
    manifest=study/"repetition-plan.json"
    if selection.exists() or manifest.exists():
        parser.error("A repeat plan is already recorded.")
    with selection.open("x",encoding="utf-8") as stream:
        for row in (case for batch in batches for case in batch):
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    plan={
        "source_run":"luna-direct",
        "original_case_order_sha256":sha256(json.dumps(order).encode()).hexdigest(),
        "method":"fixed full batches by position, chosen without scores",
        "batch_positions_zero_indexed":BATCH_POSITIONS,
        "batch_size":batch_size,
        "case_ids":[case["id"] for batch in batches for case in batch],
        "prompt_hashes":[sha256(prompt_for_batch(batch,"full").encode()).hexdigest() for batch in batches],
        "cohort_composition":{
            "authored":sum(not x["id"].startswith("wdi-") for batch in batches for x in batch),
            "wdi":sum(x["id"].startswith("wdi-") for batch in batches for x in batch),
        },
    }
    manifest.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps({"n":len(plan["case_ids"]),"plan":str(manifest),"cohort":plan["cohort_composition"]},indent=2))


if __name__=="__main__":
    main()
