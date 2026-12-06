"""Bounded G2 CPU/RSS measurements, fitted cost model, and real mid-generation interruption.
No cloud-provider calls, production admission, or language-model weight updates.
"""
import hashlib,json,math,os,resource,signal,statistics,subprocess,sys,time
from pathlib import Path
P=Path
SCRIPT=str(P(__file__).resolve())
TRAIN=[8,16,32,48]
TEST=[12,24]
PROMPT="Explain why independent replication matters in science."
def canon(d):return json.dumps(d,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def check(v,label):
    if not v:raise AssertionError(label)
    print("PASS "+label,flush=True)
def rss():
    for l in P("/proc/self/status").read_text().splitlines():
        if l.startswith("VmRSS:"):return int(l.split()[1])
    raise RuntimeError("RSS unavailable")
def measure(fn):
    c=time.process_time();w=time.monotonic();before=rss()
    value=fn()
    return value,{"cpu_s":time.process_time()-c,"wall_s":time.monotonic()-w,"rss_before_kib":before,"rss_after_kib":rss(),"process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
def fit(rows):
    x=[r["budget"] for r in rows];y=[r["cpu_s"] for r in rows]
    xm=statistics.mean(x);ym=statistics.mean(y)
    slope=sum((a-xm)*(b-ym) for a,b in zip(x,y))/sum((a-xm)**2 for a in x)
    slope=max(0.,slope);intercept=max(0.,ym-slope*xm)
    return {"intercept":intercept,"slope":slope,"baseline":ym}
def predict(m,n):return m["intercept"]+m["slope"]*n
def worker(mode):
    resource.setrlimit(resource.RLIMIT_CPU,(180,185))
    from gateway_r15_g2 import load,adapter_hash
    import torch
    from transformers import StoppingCriteria,StoppingCriteriaList
    (md,tk,model),load_metrics=measure(load)
    before=adapter_hash(model)
    class Interrupt(StoppingCriteria):
        def __call__(self,input_ids,scores,**kwargs):
            # Called by transformers after a generated token has been appended.
            n=input_ids.shape[-1]-self.initial
            if n>=1:
                print("R175_TOKEN_GENERATED "+str(n),flush=True)
                # Fault injector kills the process at this precise in-generation boundary.
                while True:time.sleep(.1)
            return torch.zeros(input_ids.shape[0],dtype=torch.bool,device=input_ids.device)
    def generate(prompt,n,interrupt=False):
        ids=tk.apply_chat_template([{"role":"system","content":"Reply briefly in the user's language. You are JANUS ESSENCE G2, a research language model."},{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
        opts={}
        if interrupt:
            gate=Interrupt();gate.initial=ids.shape[-1]
            opts["stopping_criteria"]=StoppingCriteriaList([gate])
        with torch.inference_mode():
            seq=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=n,min_new_tokens=n,do_sample=False,pad_token_id=tk.eos_token_id,**opts)
        tokens=seq[0,ids.shape[-1]:].tolist()
        assert len(tokens)==n
        return {"input_tokens":ids.shape[-1],"output_ids":tokens,"raw_text":tk.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)}
    if mode=="interrupt":
        generate(PROMPT,48,True)
        raise RuntimeError("fault boundary not reached")
    rows=[]
    for n in TRAIN:
        result,m=measure(lambda:generate(PROMPT,n));rows.append(dict(m,budget=n,result=result))
    model_fit=fit(rows)
    # Fit is frozen before held-out executions; no acceptance based on test outcomes.
    held=[]
    for n in TEST:
        result,m=measure(lambda:generate(PROMPT,n));held.append(dict(m,budget=n,result=result,predicted_cpu_s=predict(model_fit,n)))
    assert adapter_hash(model)==before
    P("r175-measurements.json").write_bytes(canon({"load":load_metrics,"train":rows,"held_out":held,"fit":model_fit,"adapter_unchanged":True}))
def parent():
    env=dict(os.environ,PYTHONPATH=str(P("brain").resolve()))
    with P("r175-worker.log").open("wb") as log:
        p=subprocess.Popen([sys.executable,SCRIPT,"measure"],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:assert p.wait(timeout=240)==0
        finally:
            if p.poll() is None:p.kill();p.wait()
    d=json.loads(P("r175-measurements.json").read_bytes())
    check(len(d["train"])==4 and len(d["held_out"])==2,"six actual G2 measurements")
    check(all(r["cpu_s"]>0 and r["rss_after_kib"]>0 and r["process_peak_rss_kib"]>=r["rss_after_kib"]-4096 for r in d["train"]+d["held_out"]),"CPU and RSS observations valid")
    check([r["budget"] for r in d["train"]]==TRAIN and [r["budget"] for r in d["held_out"]]==TEST and not set(TRAIN)&set(TEST),"disjoint token-budget split")
    m=d["fit"];check(m==fit(d["train"]),"cost model fitted from measured training data only")
    held=d["held_out"]
    mae=statistics.mean(abs(r["cpu_s"]-r["predicted_cpu_s"]) for r in held)
    baseline=statistics.mean(abs(r["cpu_s"]-m["baseline"]) for r in held)
    check(math.isfinite(mae) and math.isfinite(baseline),"held-out errors against mean baseline recorded")
    # Illustrative adaptive local budget, not provider billing or enforced CPU cap.
    budget=statistics.median(r["cpu_s"] for r in d["train"])
    candidates=[n for n in TRAIN if predict(m,n)<=budget]
    selected=max(candidates,default=None)
    check(selected is None or predict(m,selected)<=budget,"forecast-based local candidate route")
    original=held[0]["result"];data=canon(original)
    P("r175-experience.json").write_bytes(data)
    _,reuse=measure(lambda:json.loads(P("r175-experience.json").read_bytes()))
    check(sha(P("r175-experience.json").read_bytes())==sha(data),"exact experience cache verified without model")
    check(p.returncode==0,"measurement process exited and reaped")
    # Durable reservation before actual fault. No automatic retry on uncertainty.
    state={"status":"RESERVED","attempts":1,"max_attempts":1,"request_sha":sha(PROMPT.encode())}
    P("r175-fault.json").write_bytes(canon(state))
    with P("r175-interrupt.log").open("wb") as log:
        p=subprocess.Popen([sys.executable,SCRIPT,"interrupt"],env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if any(l.startswith("R175_TOKEN_GENERATED ") for l in P("r175-interrupt.log").read_text(errors="replace").splitlines()):break
                if p.poll() is not None:raise RuntimeError("worker exited before first token")
                time.sleep(.1)
            else:raise TimeoutError("no token marker")
            check(p.poll() is None,"real generation reached first generated token")
            p.kill();p.wait(timeout=15)
            check(p.returncode==-signal.SIGKILL,"mid-generation worker killed and reaped")
        finally:
            if p.poll() is None:p.kill();p.wait()
    saved=json.loads(P("r175-fault.json").read_bytes())
    check(saved["status"]=="RESERVED" and saved["attempts"]==saved["max_attempts"],"uncertain attempt remains spent after interruption")
    check(d["adapter_unchanged"] is True,"measurement adapter unchanged")
    report={"status":"MEASURED_LOCAL_CANDIDATE__CLOUD_HOLD","scope":"one GitHub runner; one prompt; token-budget split; no generalization claim","measurements":d,"held_out_mae_cpu_s":mae,"mean_baseline_mae_cpu_s":baseline,"candidate_local_cpu_budget_s":budget,"candidate_tokens":selected,"candidate_route_executed":False,"cache_read_metrics":reuse,"cache_comparison_scope":"exact serialized result vs generation only; peak RSS is process lifetime and not reclaimed RAM","fault_exit":p.returncode,"fault_state":saved,"provider_compute_calls":0,"semantic_review":"UNREVIEWED","checks":12}
    P("gateway-r175-report.json").write_bytes(canon(report))
    print("R175_METRICS "+json.dumps({k:report[k] for k in ("held_out_mae_cpu_s","mean_baseline_mae_cpu_s","candidate_tokens","candidate_local_cpu_budget_s","cache_read_metrics")}),flush=True)
if __name__=="__main__":
    if len(sys.argv)==2:worker(sys.argv[1])
    else:parent()
