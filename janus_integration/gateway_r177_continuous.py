"""R1.7.7: consume verified prior Git history and compare frozen policies.
Finite public CI experiment, not native organ admission or a cloud service."""
import json,math,os,re,resource,statistics
from pathlib import Path
from gateway_r176_calibration import canon,sha,check,fit,predict,execute,ids_for,load,adapter_hash,BUDGETS
TRAIN=[("i","What is 9 plus 6? Reply with only the number.","15"),("j","Translate dog into Russian. Reply with only the word.","собака"),("k","Return exactly ORANGE, nothing else.","orange")]
CAL=[("l","What is 20 divided by 4? Answer only with the number.","5"),("m","Name the opposite of hot. Use one English word.","cold")]
TEST=[("n","What is 17 minus 8? Answer with only the number.","9"),("o","Translate sun into Russian. Reply with only the word.","солнце"),("p","Return exactly PURPLE. Nothing else.","purple")]
def read_history():
    p=Path("history/metabolism-history/47715012851.json")
    raw=p.read_bytes();assert len(raw)<65536
    d=json.loads(raw)
    assert d["schema"]=="janus.metabolism.history.v1" and d["run"]=="47715012851" and d["head"]=="631774d20c7d830ed492e8d03dfa898f9488c0a8"
    assert d["provider_compute_calls"]==0 and d["production_authority"] is False
    assert d["policy_sha256"]==sha(canon(d["policy"]))
    assert re.fullmatch("[a-f0-9]{64}",d["source_report_sha256"])
    train=d["train"];cal=d["calibration"];held=d["heldout"]
    assert len(train)==9 and len(cal)==4 and len(held)==3
    rows=train+cal+[r[k] for r in held for k in ("adaptive","fixed") if r[k] is not None]
    for r in rows:
        assert r["budget"] in BUDGETS and type(r["exact_pass"]) is bool
        assert type(r["input_tokens"]) is int and 0<r["input_tokens"]<3072
        assert type(r["cpu_s"]) in (float,int) and math.isfinite(r["cpu_s"]) and r["cpu_s"]>0
        assert re.fullmatch("[a-f0-9]{64}",r["prompt_sha256"])
    check(len(rows)>=16,"previous measured history loaded and policy digest validated")
    return d,rows,sha(raw)
def choose(policy,i):
    return min((n for n in policy["qualified_budgets"] if predict(policy["coefficients"],i,n)+policy["calibration_margin_s"]<=policy["soft_cap_cpu_s"]),default=None)
def safe_row(r):
    if r is None:return None
    return dict({k:v for k,v in r.items() if k!="raw_text"},raw_sha256=sha(r["raw_text"].encode()))
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(240,245))
    old,history,history_sha=read_history()
    new_hashes=[sha(x[1].encode()) for x in TRAIN+CAL+TEST]
    check(len(set(new_hashes))==8 and not set(new_hashes)&{r["prompt_sha256"] for r in history},"all eight current prompts excluded from previous history")
    old_policy=old["policy"];old_sha=sha(canon(old_policy))
    md,tk,model=load();before=adapter_hash(model)
    train=[execute(tk,model,p,n) for p in TRAIN for n in BUDGETS]
    beta=fit(history+train)
    check(len(train)==9 and all(math.isfinite(x) for x in beta),"cost model updated using old and new measurements")
    cal=[execute(tk,model,p,n) for p in CAL for n in (8,32)]
    margin=max(0.,max(r["cpu_s"]-predict(beta,r["input_tokens"],r["budget"]) for r in cal))
    quality=old["train"]+train
    qualified=[n for n in BUDGETS if sum(r["exact_pass"] for r in quality if r["budget"]==n)>=sum(r["exact_pass"] for r in quality if r["budget"]==32)]
    policy={"coefficients":beta,"calibration_margin_s":margin,"soft_cap_cpu_s":old_policy["soft_cap_cpu_s"],"qualified_budgets":qualified}
    new_sha=sha(canon(policy))
    check(len(cal)==4 and policy["soft_cap_cpu_s"]==old_policy["soft_cap_cpu_s"],"separate calibration and unchanged comparison budget")
    held=[]
    for k,item in enumerate(TEST):
        i=int(ids_for(tk,item[1]).shape[-1]);a=choose(old_policy,i);b=choose(policy,i)
        budgets=sorted({n for n in (a,b,32) if n is not None},reverse=bool(k%2))
        measured={n:execute(tk,model,item,n) for n in budgets}
        held.append({"id":item[0],"input_tokens":i,"old_budget":a,"candidate_budget":b,"measurements":[measured[n] for n in budgets],"old":measured.get(a),"candidate":measured.get(b),"fixed":measured[32]})
    check(sha(canon(old_policy))==old_sha and sha(canon(policy))==new_sha,"both policies frozen before control execution")
    check(len(held)==3 and all(t["candidate"] is None or t["candidate"]["budget"]==t["candidate_budget"] for t in held),"actual selected routes or explicit HOLD")
    check(all(len(t["measurements"])==len({r["budget"] for r in t["measurements"]}) for t in held),"identical budgets share one measured inference")
    fixed=[t["fixed"] for t in held]
    old_mae=statistics.mean(abs(r["cpu_s"]-predict(old_policy["coefficients"],r["input_tokens"],32)) for r in fixed)
    new_mae=statistics.mean(abs(r["cpu_s"]-predict(beta,r["input_tokens"],32)) for r in fixed)
    paired=[t for t in held if t["candidate"] is not None]
    common=[t for t in paired if t["old"] is not None]
    candidate_cpu=sum(t["candidate"]["cpu_s"] for t in paired);fixed_cpu=sum(t["fixed"]["cpu_s"] for t in paired)
    old_regress=sum(t["old"] is not None and t["old"]["exact_pass"] and (t["candidate"] is None or not t["candidate"]["exact_pass"]) for t in held)
    fixed_regress=sum(t["fixed"]["exact_pass"] and (t["candidate"] is None or not t["candidate"]["exact_pass"]) for t in held)
    over=sum(t["candidate"]["cpu_s"]>policy["soft_cap_cpu_s"] for t in paired)
    metrics={"old_mae_s":old_mae,"candidate_mae_s":new_mae,"candidate_coverage":len(paired),"old_coverage":sum(t["old"] is not None for t in held),"candidate_exact":sum(t["candidate"]["exact_pass"] for t in paired),"fixed_exact":sum(t["fixed"]["exact_pass"] for t in held),"old_exact":sum(t["old"] is not None and t["old"]["exact_pass"] for t in held),"candidate_cpu_paired_s":candidate_cpu,"fixed_cpu_paired_s":fixed_cpu,"common_count":len(common),"old_cpu_common_s":sum(t["old"]["cpu_s"] for t in common),"candidate_cpu_common_s":sum(t["candidate"]["cpu_s"] for t in common),"fixed_regressions":fixed_regress,"old_regressions":old_regress,"soft_cap_overruns":over}
    check(all(math.isfinite(float(v)) and v>=0 for v in metrics.values()),"cost and quality outcomes measured without discarding failures")
    gate=len(paired)==3 and len(common)==3 and not fixed_regress and not old_regress and not over and candidate_cpu<fixed_cpu and metrics["candidate_cpu_common_s"]<metrics["old_cpu_common_s"] and new_mae<old_mae and metrics["candidate_exact"]>0
    check(not gate or (metrics["candidate_coverage"]==3 and metrics["fixed_regressions"]==0 and metrics["old_regressions"]==0),"conservative admission gate")
    check(before==adapter_hash(model),"language model adapter unchanged")
    evidence={"schema":"janus.metabolism.history.v2","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],"prior_run":old["run"],"prior_history_sha256":history_sha,"prior_history_commit":os.environ["HISTORY_COMMIT"],"prior_rows":len(history),"old_policy_sha256":old_sha,"policy":policy,"policy_sha256":new_sha,"train":[safe_row(r) for r in train],"calibration":[safe_row(r) for r in cal],"heldout":[dict({k:v for k,v in t.items() if k not in ("measurements","old","candidate","fixed")},measurements=[safe_row(r) for r in t["measurements"]],old=safe_row(t["old"]),candidate=safe_row(t["candidate"]),fixed=safe_row(t["fixed"])) for t in held],"metrics":metrics,"decision":"CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_BENEFIT","production_authority":False,"provider_compute_calls":0}
    raw=canon(evidence);Path("r177-history.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R177_METRICS "+canon(metrics).decode(),flush=True)
    print("R177_DECISION "+evidence["decision"],flush=True)
if __name__=="__main__":main()
