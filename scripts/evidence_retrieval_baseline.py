"""BM25 passage selection diagnostic for frozen evidence packets."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys


PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from comparison_bench.dataset import load_cases


def tokens(text):
    return re.findall(r"[a-z0-9]+",text.casefold())


def ranked_passages(case):
    passages=case["evidence"]
    query=set(tokens(case["question"]+" "+(case.get("numeric_target") or "")))
    counts=[Counter(tokens(item["text"])) for item in passages]
    doc_freq=Counter(term for doc in counts for term in doc)
    lengths=[sum(doc.values()) for doc in counts]
    avg_len=sum(lengths)/len(lengths)

    def bm25(index):
        total=0.0
        for term in query:
            frequency=counts[index][term]
            if frequency:
                df=doc_freq[term]
                inverse=math.log1p((len(counts)-df+0.5)/(df+0.5))
                total+=inverse*2.2*frequency/(frequency+1.2*(0.25+0.75*lengths[index]/avg_len))
        return total

    order=sorted(
        range(len(passages)),
        key=lambda i: (-bm25(i),hashlib.sha256(f"{case['id']}:{passages[i]['id']}".encode()).digest()),
    )
    return [passages[i]["id"] for i in order]


def summarize(cases,k):
    coverage,precision,joint,recall=0,0,0,0.0
    for case in cases:
        picked=set(ranked_passages(case)[:k])
        groups=[set(g) for g in case["gold"]["required_evidence_groups"]]
        permitted=set(case["gold"].get("optional_evidence_ids",[])).union(*groups)
        hit=sum(bool(picked & group) for group in groups)
        meets=hit==len(groups)
        precise=picked.issubset(permitted)
        coverage+=meets
        precision+=precise
        joint+=meets and precise
        recall+=hit/len(groups)
    return {"cases":len(cases),"k":k,"all_groups":coverage,"only_supported":precision,
            "joint_evidence_pass":joint,"mean_group_recall":recall/len(cases)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",nargs="+",type=Path,required=True)
    args=parser.parse_args()
    source=load_cases(args.data)
    result={}
    for subset in ("all","authored","wdi"):
        cases=[c for c in source if subset=="all" or c["id"].startswith("wdi-")== (subset=="wdi")]
        if cases:
            result[subset]=[summarize(cases,k) for k in (2,3,4,5)]
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
