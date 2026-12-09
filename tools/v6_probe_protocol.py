"""Independent per-checkpoint streams and complete-cohort accounting."""
from collections import Counter

import numpy as np


def probe_seeds(master,train_seed,update):
    return [int(x)&0x7fffffff for x in np.random.SeedSequence([master,train_seed,update]).generate_state(9)]


def complete_counts(rows, per_cell, frontier):
    counts=np.zeros((3,3),dtype=int)
    seen=set()
    sizes=Counter()
    for row in rows:
        index=(row["band"],row["interval"])
        if not all(k in (0,1,2) for k in index):
            raise ValueError("Unexpected speed or sampled task index")
        key=index+(row["pair_id"],)
        if key in seen or row["course_success"] and row["failed_before_push"]:
            raise ValueError("Duplicate or inconsistent planned evaluation")
        seen.add(key)
        sizes[index]+=1
        counts[index]+=int(row["course_success"])
    if len(sizes)!=9 or set(sizes.values())!={per_cell}:
        raise ValueError("Each of nine planned cells must finish before updating")
    if frontier:
        return counts.sum(axis=1,keepdims=True).tolist(), 3*per_cell
    return counts.tolist(),per_cell
