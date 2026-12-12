"""Recompute numeric reference results from released source measurements."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from comparison_bench.dataset import load_cases
from comparison_bench.formula import evaluate_formula
from comparison_bench.transport import parse_answer


def verify(data, witnesses, complete):
    cases = {case["id"]:case for case in load_cases(data)}
    checked = set()
    count = {}
    for file in witnesses:
        count[file.stem] = 0
        for index,line in enumerate(file.read_text(encoding="utf-8").splitlines(),1):
            if not line.strip():
                continue
            try:
                item=parse_answer(line)
                case_id=item["id"]
                if set(item)!= {"id","formula"} or case_id in checked or case_id not in cases:
                    raise ValueError("Witness ID is unknown, repeated or malformed.")
                case=cases[case_id]
                gold=case["gold"]
                result=gold.get("numeric_result")
                if result is None:
                    raise ValueError("Unexpected numeric witness for a null result.")
                measurements={m["id"]:m for m in case["measurements"]}
                value,obs=evaluate_formula(item["formula"],measurements)
                if value is None or abs(value-Decimal(result["value"]))>Decimal(result["abs_tol"]):
                    raise ValueError(f"The witness gives {value}; gold is {result['value']}.")
                allowed=set(gold.get("optional_evidence_ids",[])).union(*gold["required_evidence_groups"])
                if any(measurements[mid]["evidence_id"] not in allowed for mid in obs):
                    raise ValueError("The witness uses a non-supporting evidence passage.")
                checked.add(case_id)
                count[file.stem]+=1
            except (KeyError,TypeError,ValueError) as exc:
                raise ValueError(f"{file}:{index}: {exc}") from exc
    expected={cid for cid,c in cases.items() if c["gold"].get("numeric_result") is not None}
    if complete and expected!=checked:
        raise ValueError(f"Missing numeric witnesses for {sorted(expected-checked)}")
    return {"verified":len(checked),"calculable":len(expected),"per_file":count}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",nargs="+",type=Path,default=sorted((PROJECT/"comparison_bench/data/validation").glob("*.jsonl")))
    parser.add_argument("--witnesses",nargs="+",type=Path,default=sorted((PROJECT/"comparison_bench/data/witnesses").glob("*.jsonl")))
    parser.add_argument("--require-complete",action="store_true")
    args=parser.parse_args()
    try:
        result=verify(args.data,args.witnesses,args.require_complete)
    except (OSError,ValueError) as exc:
        parser.exit(2,f"error: {exc}\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
