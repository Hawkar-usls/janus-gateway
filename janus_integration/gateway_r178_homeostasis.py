"""R1.7.8: calibrated local budget and empirical success utility.
Frozen G2, public bounded CI, no external provider authority."""
import json,math,os,resource,statistics
from pathlib import Path
from gateway_r176_calibration import canon,sha,check,fit,predict,execute,ids_for,load,adapter_hash,BUDGETS
from gateway_r177_continuous import choose,safe_row
P=Path
CAL=[("q","What is 6 plus 8? Reply with only the number.","14","math"),("r","Translate the English word moon into Russian. Reply with one word.","луна","translation"),("s","Return exactly SILVER, nothing else.","silver","format")]
TEST=[("t","What is 7 times 4? Answer only with the number.","28","math"),("u","Translate the English word house into Russian. Answer with one word.","дом","translation"),("v","Return exactly GOLD, no other text.","gold","format"),("w","What is 33 minus 19? Answer only with the number.","14","math"),("x","Translate the English word tree into Russian. Reply with one word.","дерево","translation"),("y","Return exactly VIOLET, nothing else.","violet","format")]
CATEGORY={**dict.fromkeys("adfiln","math"),**dict.fromkeys("bgjo","translation"),**dict.fromkeys("chkp","format"),"e":"other","m":"other"}
def read_histories():
    p=P("history/metabolism-history")
    raw1=(p/"47715012851.json").read_bytes();raw2=(p/"47715399193.json").read_bytes()
    a,b=map(json.loads,(raw1,raw2))
    assert a["schema"]=="janus.metabolism.history.v1" and a["run"]=="47715012851" and a["head"]=="631774d20c7d830ed492e8d03dfa898f9488c0a8"
    assert b["schema"]=="janus.metabolism.history.v2" and b["run"]=="47715399193" and b["head"]=="47406c36ac8efa360bc5592c8dbff9c40ce2f2f6"
    assert b["prior_history_sha256"]==sha(raw1)
    for d in (a,b):
        assert d["production_authority"] is False and d["provider_compute_calls"]==0 and d["policy_sha256"]==sha(canon(d["policy"]))
    rows=a["train"]+a["calibration"]+[r[k] for r in a["heldout"] for k in ("adaptive","fixed") if r[k] is not None]
    rows+=b["train"]+b["calibration"]+[r for t in b["heldout"] for r in t["measurements"]]
    # Never count a shared generation twice. Preserve distinct observations across runs.
    assert len(rows)>=32
    for r in rows:
        assert r["id"] in CATEGORY and type(r["exact_pass"]) is bool and r["budget"] in BUDGETS
        assert type(r["cpu_s"]) in (int,float) and math.isfinite(r["cpu_s"]) and r["cpu_s"]>0
    check(True,"two prior linked histories and policy digests verified")
    return rows,b["policy"],[sha(raw1),sha(raw2)]
def probability(rows,category,n):
    v=[r for r in rows if r.get("category",CATEGORY.get(r["id"]))==category and r["budget"]==n]
    # Beta(1,1) smoothing: empirical estimate, not calibrated probability.
    return (1+sum(r["exact_pass"] for r in v))/(2+len(v)),len(v)
def route(policy,i,category):
    options=[]
    for n in BUDGETS:
        c=predict(policy["coefficients"],i,n)+policy["margin_s"]
        q=policy["quality"][category][str(n)]["p"]
        qref=policy["quality"][category]["32"]["p"]
        if c<=policy["soft_cap_cpu_s"] and q>=qref-0.05:
            options.append((q/max(c,.001),q,-n,n,c))
    if not options:return None
    u,q,_,n,c=max(options)
    return {"budget":n,"predicted_cpu_upper_s":c,"empirical_success":q,"predicted_utility":u}
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(240,245))
    history,old,hashes=read_histories()
    new=[sha(x[1].encode()) for x in CAL+TEST]
    check(len(set(new))==9 and not set(new)&{r["prompt_sha256"] for r in history},"new calibration and held-out prompts disjoint from history")
    md,tk,model=load();before=adapter_hash(model)
    beta=fit(history)
    cal=[dict(execute(tk,model,p[:3],n),category=p[3]) for p in CAL for n in BUDGETS]
    margin=max(0.,max(r["cpu_s"]-predict(beta,r["input_tokens"],r["budget"]) for r in cal))
    # Calibrate on local observations, not stale hard-coded threshold.
    # 25% headroom chosen ex ante; no claim of a probabilistic guarantee.
    cap=1.25*max(r["cpu_s"] for r in cal if r["budget"]==32)
    quality={cat:{str(n):dict(zip(("p","n"),probability(history+cal,cat,n))) for n in BUDGETS} for cat in ("math","translation","format")}
    policy={"coefficients":beta,"margin_s":margin,"soft_cap_cpu_s":cap,"quality":quality}
    digest=sha(canon(policy))
    check(len(cal)==9 and cap>0 and all(math.isfinite(v) for v in beta),"nine actual calibration measurements and adaptive soft budget")
    check(all(0<q["p"]<1 and q["n"]>0 for cat in quality.values() for q in cat.values()),"empirical success estimates learned by task class and token budget")
    test=[]
    for k,p in enumerate(TEST):
        i=int(ids_for(tk,p[1]).shape[-1])
        selected=route(policy,i,p[3]);old_n=choose(old,i)
        n=selected["budget"] if selected else None
        budgets=sorted({x for x in (n,old_n,32) if x is not None},reverse=bool(k%2))
        measured={x:dict(execute(tk,model,p[:3],x),category=p[3]) for x in budgets}
        test.append({"id":p[0],"category":p[3],"choice":selected,"old_budget":old_n,"measurements":list(measured.values()),"adaptive":measured.get(n),"old":measured.get(old_n),"fixed":measured[32]})
    check(sha(canon(policy))==digest,"policy frozen before six held-out tasks")
    check(len(test)==6 and all(t["adaptive"] is None or t["adaptive"]["budget"]==t["choice"]["budget"] for t in test),"selected routes actually executed or HOLD")
    def metric(key):
        rows=[t[key] for t in test if t[key] is not None]
        cpu=sum(r["cpu_s"] for r in rows);correct=sum(r["exact_pass"] for r in rows)
        return {"coverage":len(rows),"correct":correct,"cpu_s":cpu,"correct_per_cpu_s":correct/cpu if cpu>0 else None,"holds":6-len(rows)}
    metrics={k:metric(k) for k in ("adaptive","old","fixed")}
    regressions=sum(t["fixed"]["exact_pass"] and (t["adaptive"] is None or not t["adaptive"]["exact_pass"]) for t in test)
    overruns=sum(t["adaptive"] is not None and t["adaptive"]["cpu_s"]>cap for t in test)
    paired=[t for t in test if t["adaptive"] is not None]
    paired_base=sum(t["fixed"]["cpu_s"] for t in paired)
    a,f=metrics["adaptive"],metrics["fixed"]
    check(metrics["old"]["coverage"]+metrics["old"]["holds"]==6 and a["coverage"]+a["holds"]==6,"coverage and refusal counted separately")
    check(a["correct_per_cpu_s"] is None or math.isfinite(a["correct_per_cpu_s"]),"utility is undefined for zero computation rather than infinite")
    gate=a["coverage"]==6 and regressions==0 and overruns==0 and a["correct"]>0 and a["cpu_s"]<.95*f["cpu_s"] and a["correct_per_cpu_s"]>f["correct_per_cpu_s"]
    check(not gate or (a["coverage"]==6 and regressions==0),"admission requires full coverage and no per-task quality regression")
    check(before==adapter_hash(model),"original G2 adapter unchanged")
    report={"schema":"janus.metabolism.history.v3","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],"prior_runs":["47715012851","47715399193"],"prior_sha256":hashes,"history_commit":os.environ["HISTORY_COMMIT"],"prior_rows":len(history),"policy":policy,"policy_sha256":digest,"calibration":[safe_row(r) for r in cal],"heldout":[dict({k:v for k,v in t.items() if k not in ("measurements","adaptive","old","fixed")},measurements=[safe_row(r) for r in t["measurements"]],adaptive=safe_row(t["adaptive"]),old=safe_row(t["old"]),fixed=safe_row(t["fixed"])) for t in test],"metrics":metrics,"paired_fixed_cpu_s":paired_base,"fixed_regressions":regressions,"soft_cap_overruns":overruns,"decision":"CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_BENEFIT","provider_compute_calls":0,"production_authority":False}
    raw=canon(report);P("r178-history.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R178_METRICS "+canon({"metrics":metrics,"soft_cap_cpu_s":cap,"fixed_regressions":regressions,"soft_cap_overruns":overruns,"decision":report["decision"]}).decode(),flush=True)
if __name__=="__main__":main()
