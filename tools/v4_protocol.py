"""Frozen V4 gate mathematics and runtime assertions."""
from math import isfinite


def auc(values, amplitudes):
    return sum((right-left)*(values[left]+values[right])/2
               for left,right in zip(amplitudes,amplitudes[1:]))/(amplitudes[-1]-amplitudes[0])


def dev_verdict(rows, maximum_drop, *, learns, numerical):
    failures=[not row["motion_pass"] for row in rows]
    sustained=any(a and b for a,b in zip(failures,failures[1:]))
    delta=rows[-1]["recovery_auc"]-rows[0]["recovery_auc"]
    return {"passed":not failures[-1] and not sustained and delta>=-maximum_drop and learns and numerical,
            "final_motion_pass":not failures[-1], "sustained_failure":sustained,
            "recovery_auc_delta":delta,"learns":learns,"numerical":numerical}


def optimizer_receipt(requested, groups, algorithm):
    if not groups or not isfinite(requested) or requested<=0 or any(x!=requested for x in [*groups,algorithm]):
        raise ValueError(f"Effective optimizer LR differs from frozen plan: {groups}, {algorithm}, expected {requested}")
    return groups


def force_receipt(allowed, active, maximum):
    if not isfinite(maximum) or (not allowed and (active or maximum!=0)):
        raise ValueError("Invalid or unintended actual physical force")
    return {"active_samples":active,"max_abs_force_N":maximum}
