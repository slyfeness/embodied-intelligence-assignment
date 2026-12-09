"""Validate the independent short-running PPO cases before the main controls."""
import numpy as np

from go1study.project import ROOT, load_json, write_json

def check():
    plan=load_json(ROOT/"configs/v7_smoke_plan.json")
    results={}
    for label,item in plan["runs"].items():
        out=ROOT/"logs/diagnostic"/label/str(item["seed"])
        receipt=load_json(out/"receipt.json")
        assert receipt["condition"]==item and receipt["completed_updates"]==2
        assert receipt["environment_steps"]==2*128*24
        assert receipt["actual_learning_rate"]==3e-5
        assert sorted(receipt["checked"])==[0,1,2]
        effective=load_json(out/"effective_configuration.json")
        initial=load_json(out/"initialization.json")
        schedule=load_json(out/"sampling_decisions.json")
        assert schedule[0]["probe"]["policy_sha256"]==initial["baseline_sha256"]==item["source_sha256"]
        register={k:effective["rsl_rl"]["algorithm"][k] for k in ("learning_rate","clip_param","num_learning_epochs","num_mini_batches")}
        assert register==dict(learning_rate=3e-5,clip_param=.2,num_learning_epochs=5,num_mini_batches=4)
        results[item["group"]]=dict(receipt=receipt,sampling=schedule,
            native_rewards=effective["native_rewards"],ppo=register)
    assert set(results)=={"C0","D1","D2","A1","A2"}
    d1,d2,a1,a2=[results[a]["sampling"][0] for a in ("D1","D2","A1","A2")]
    assert len({x["shared_probe_sha256"] for x in (d1,d2,a1,a2)})==1
    assert all(d1["q"]==x["q"]==x["applied_q"] for x in (d1,d2,a1,a2))
    assert [x["update"] for x in results["D2"]["sampling"]]==[0,1]
    assert results["C0"]["receipt"]["actual_force"]["active_samples"]==0
    assert all(x["native_rewards"]==results["D1"]["native_rewards"] for x in results.values())
    assert all(x["ppo"]==results["D1"]["ppo"] for x in results.values())
    params={k:x["receipt"]["condition"] for k,x in results.items()}
    assert params["A1"]["speed_probabilities"]==params["A2"]["speed_probabilities"]
    assert params["D1"]["speed_probabilities"]!=params["A1"]["speed_probabilities"]
    assert params["D1"]["conditional_no_force"]==params["A1"]["conditional_no_force"]
    for name in ("A1","A2"):
        assert np.isclose(np.dot(params[name]["speed_probabilities"],params[name]["conditional_no_force"]),.3)
    out=ROOT/"results/smoke_regression"
    write_json(out/"native_control_checks.json",results)
    print("V7 real-path regression passed: five two-update runs, one shared smoke t0, inherited rewards and PPO",flush=True)

if __name__=="__main__":
    check()
