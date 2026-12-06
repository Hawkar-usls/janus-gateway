"""Fit, calibrate and execute a small cost policy on disjoint synthetic prompts.
All generation is from pinned frozen G2. Public CI only, not production admission."""
import hashlib,json,math,os,re,resource,statistics,subprocess,time
from pathlib import Path
import numpy as np
import torch
from gateway_r15_g2 import load,adapter_hash
P=Path
TRAIN=[("a","What is 2 + 3? Answer with only the number.","5"),("b","Translate the English word cat into Russian. Answer with only the translated word.","кот"),("c","Return exactly the word GREEN. Do not add any other text.","green")]
CAL=[("d","What is 12 minus 5? Answer with only the number.","7"),("e","Name the planet on which humans live. Reply with just the English name.","earth")]
TEST=[("f","What is 4 times 3? Answer with only the number.","12"),("g","Translate the English word water into Russian. Answer with only the translated word.","вода"),("h","Return exactly the word BLUE. Do not add any other text.","blue")]
BUDGETS=[8,16,32]
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def check(v,label):
    if not v:raise AssertionError(label)
    print("PASS "+label,flush=True)
def norm(s):return s.strip().casefold()
def rss():
    return int(next(l for l in P("/proc/self/status").read_text().splitlines() if l.startswith("VmRSS:")).split()[1])
def ids_for(tk,p):
    return tk.apply_chat_template([{"role":"system","content":"Follow the user's instructions precisely. Answer briefly."},{"role":"user","content":p}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
def execute(tk,model,item,n):
    ident,p,target=item;ids=ids_for(tk,p);t=time.process_time();w=time.monotonic();before=rss()
    with torch.inference_mode():
        seq=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=n,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
    elapsed=time.process_time()-t;wall=time.monotonic()-w
    tokens=seq[0,ids.shape[-1]:].tolist();raw=tk.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return {"id":ident,"prompt_sha256":sha(p.encode()),"input_tokens":int(ids.shape[-1]),"budget":n,"generated_tokens":len(tokens),"cpu_s":elapsed,"wall_s":wall,"rss_before_kib":before,"rss_after_kib":rss(),"peak_process_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"exact_pass":norm(raw)==target,"raw_text":raw}
def vec(input_tokens,budget):return [1.,input_tokens/64.,budget/32.]
def fit(rows):
    x=np.array([vec(r["input_tokens"],r["budget"]) for r in rows]);y=np.array([r["cpu_s"] for r in rows])
    return np.linalg.solve(x.T@x+np.diag([.000001,.1,.1]),x.T@y).tolist()
def predict(beta,i,n):return max(0.,sum(a*b for a,b in zip(beta,vec(i,n))))
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(240,245))
    check(not ({x[0] for x in TRAIN}&{x[0] for x in CAL}|{x[0] for x in TRAIN}&{x[0] for x in TEST}|{x[0] for x in CAL}&{x[0] for x in TEST}),"disjoint prompt identities")
    md,tk,model=load();before=adapter_hash(model)
    train=[execute(tk,model,p,n) for p in TRAIN for n in BUDGETS]
    beta=fit(train);baseline=statistics.mean(r["cpu_s"] for r in train)
    check(len(train)==9 and all(math.isfinite(x) for x in beta),"fit nine actual training runs")
    cal=[execute(tk,model,p,n) for p in CAL for n in (8,32)]
    # Fixed calibration residual bound, not a statistically guaranteed interval.
    margin=max(0.,max(r["cpu_s"]-predict(beta,r["input_tokens"],r["budget"]) for r in cal))
    cap=statistics.median(r["cpu_s"] for r in train if r["budget"]==32)
    qualified=[n for n in BUDGETS if sum(r["exact_pass"] for r in train if r["budget"]==n)>=sum(r["exact_pass"] for r in train if r["budget"]==32)]
    check(len(cal)==4 and math.isfinite(margin),"calibration on separate prompts")
    frozen={"coefficients":beta,"calibration_margin_s":margin,"soft_cap_cpu_s":cap,"qualified_budgets":qualified,"mean_baseline":baseline}
    fingerprint=sha(canon(frozen));test=[]
    for k,item in enumerate(TEST):
        i=int(ids_for(tk,item[1]).shape[-1])
        possible=[n for n in qualified if predict(beta,i,n)+margin<=cap]
        choice=min(possible,default=None)
        # Counterbalance order. A HOLD means no adaptive execution; baseline remains a research comparator only.
        selected=None;fixed=None
        if k%2==0 and choice is not None:selected=execute(tk,model,item,choice)
        fixed=execute(tk,model,item,32)
        if k%2==1 and choice is not None:selected=execute(tk,model,item,choice)
        test.append({"id":item[0],"selected_budget":choice,"forecast_cpu_s":None if choice is None else predict(beta,i,choice),"adaptive":selected,"fixed":fixed})
    check(sha(canon(frozen))==fingerprint,"policy frozen before held-out runs")
    check(len(test)==3 and all(t["adaptive"] is None or t["adaptive"]["budget"]==t["selected_budget"] for t in test),"selected routes actually executed or explicit HOLD")
    check(all(t["selected_budget"] is None or t["selected_budget"] in qualified for t in test),"training quality gate preserved")
    fixed=[t["fixed"] for t in test]
    mae=statistics.mean(abs(r["cpu_s"]-predict(beta,r["input_tokens"],r["budget"])) for r in fixed)
    mean_mae=statistics.mean(abs(r["cpu_s"]-baseline) for r in fixed)
    pairs=[t for t in test if t["adaptive"] is not None]
    costs={"paired_count":len(pairs),"adaptive_cpu_s":sum(t["adaptive"]["cpu_s"] for t in pairs),"fixed_cpu_s":sum(t["fixed"]["cpu_s"] for t in pairs),"adaptive_exact":sum(t["adaptive"]["exact_pass"] for t in pairs),"fixed_exact":sum(t["fixed"]["exact_pass"] for t in pairs),"adaptive_holds":len(test)-len(pairs),"soft_cap_overruns":sum(t["adaptive"]["cpu_s"]>cap for t in pairs),"heldout_predictor_mae_s":mae,"heldout_mean_mae_s":mean_mae}
    check(all(math.isfinite(float(v)) for v in costs.values()),"held-out costs and exact quality recorded")
    check(before==adapter_hash(model),"frozen adapter unchanged")
    # Negative outcomes are valid measurements, not grounds for automatic promotion.
    report={"schema":"janus.gateway.r176.measurements.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],"scope":"synthetic public CI exact-answer tasks; single host; no provider calls","policy":frozen,"policy_sha256":fingerprint,"train":train,"calibration":cal,"heldout":test,"metrics":costs,"provider_compute_calls":0,"production_authority":False,"checks":9}
    data=canon(report);P("r176-report.json").write_bytes(data)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(data)+"\n")
    print("R176_METRICS "+canon(costs).decode(),flush=True)
if __name__=="__main__":main()
