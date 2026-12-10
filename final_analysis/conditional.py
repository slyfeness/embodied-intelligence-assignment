"""Paired descriptive posture analysis restricted to shared outcome strata."""
from collections import defaultdict
from statistics import mean

from final_analysis.audit import OUT, STAT, SEEDS, band, table, read, save, key, model_folder

def main():
    data={}
    for method in ("BASE","B","G"):
        for seed in SEEDS:
            data[method,seed]=table(model_folder(method,seed)/"expanded.csv")
    out=[]
    for method in ("B","G"):
        for seed in SEEDS:
            alternatives=defaultdict(list)
            for old,new in zip(data["BASE",seed],data[method,seed],strict=True):
                assert key(old)==key(new)
                both=old["success"]==new["success"]=="True"
                if both:
                    alternatives["both_success"].append((old,new))
                if old["stop"]==new["stop"]=="HORIZON":
                    alternatives["both_full_horizon"].append((old,new))
                if old["stop"]=="FALL" and new["stop"]=="HORIZON" and new["success"]=="False":
                    alternatives["fall_to_tracking_failure"].append((old,new))
                if old["stop"]==new["stop"]=="HORIZON" and abs(float(new["vx"]))>=1.75:
                    alternatives["both_full_horizon_fast"].append((old,new))
            for cohort,pairs in alternatives.items():
                vals={k:mean(float(new[k])-float(old[k]) for old,new in pairs)
                      for k in ("roll_rmse_deg","pitch_rmse_deg","rmse_v","rmse_yaw")}
                out.append(dict(method=method,seed=seed,stratum=cohort,episodes=len(pairs),**vals))
    save("CONDITIONAL_POSTURE",out)

if __name__=="__main__":
    main()
