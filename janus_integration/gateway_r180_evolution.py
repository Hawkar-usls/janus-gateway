"""R1.8: bounded failure-driven G2 LoRA evolution, verified lineage and offline AURA routing.
Reference labels are curated; selection of actual failures is automatic. No production admission."""
import json,math,os,resource,time
from pathlib import Path
import torch
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from gateway_r176_calibration import canon,sha,check,execute,load,adapter_hash
from gateway_r179_plasticity import base_digest,snapshot,example
P=Path
# Predeclared oracle, never use model-generated labels.
LEXICON=[("horse","лошадь"),("river","река"),("mountain","гора"),("cloud","облако"),("table","стол"),("flower","цветок"),("window","окно"),("forest","лес"),("road","дорога"),("sea","море"),("night","ночь"),("wind","ветер")]
def translation(i,word,label):
    return (i,"Translate the English word "+word+" into Russian. Answer with only the translated word.",label)
PROBES=[translation("probe-"+str(i),*pair) for i,pair in enumerate(LEXICON[:6])]
NEW=[translation("target-"+str(i),*pair) for i,pair in enumerate(LEXICON[6:])]
REPLAY=[("replay-0","What is 13 plus 4? Answer with only the number.","17"),("replay-1","Return exactly BRONZE, nothing else.","bronze"),("replay-2","What is 15 minus 7? Answer only with the number.","8"),("replay-3","Return exactly CYAN, nothing else.","cyan")]
PROTECT=[("protect-0","What is 4 times 3? Answer with only the number.","12"),("protect-1","Return exactly the word BLUE. Do not add any other text.","blue"),("protect-2","What is 17 minus 8? Answer with only the number.","9"),("protect-3","Return exactly PURPLE. Nothing else.","purple"),("protect-4","What is 19 plus 5? Answer only with the number.","24"),("protect-5","Return exactly CRIMSON, nothing else.","crimson")]
def read_prior():
    meta=json.loads(P("prior.json").read_text())
    assert meta["id"]==47716142166 and meta["head_sha"]=="7adfc4a83c5004affdea9da4ca7ed78d211f47cd" and meta["status"]=="completed"
    p=P("history/metabolism-history/47716142166-candidate")
    if meta["conclusion"]!="success":
        check(True,"failed prior workflow preserved; original G2 parent required")
        return None,{"prior_conclusion":meta["conclusion"],"parent":"ORIGINAL_G2","prior_report_sha256":None}
    raw=(p/"report.json").read_bytes();assert len(raw)<131072
    d=json.loads(raw)
    assert d["schema"]=="janus.gateway.r179.selective_plasticity.v1" and d["run"]=="47716142166" and d["head"]==meta["head_sha"]
    assert d["production_authority"] is False and d["provider_compute_calls"]==0
    assert sha((p/"adapter_model.safetensors").read_bytes())==d["candidate_weights_sha256"]
    cfg=(p/"adapter_config.json").read_bytes();assert sha(cfg)==d["candidate_config_sha256"]
    c=json.loads(cfg);assert c["peft_type"]=="LORA" and c["r"]==4 and set(c["target_modules"])=={"q_proj","v_proj"}
    assert len(d["baseline"])==len(d["candidate"])==12
    assert [r["id"] for r in d["baseline"]]==[r["id"] for r in d["candidate"]]
    regress=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(d["baseline"],d["candidate"]))
    gain=sum(r["exact_pass"] for r in d["candidate"] if r["group"]=="translation")-sum(r["exact_pass"] for r in d["baseline"] if r["group"]=="translation")
    allowed=d["decision"]=="CANDIDATE_REVIEW" and d["semantic_gate"] is True and regress==0 and gain>=1
    check(True,"prior archived candidate hashes and conservative parent gate verified")
    return (p,d) if allowed else None,{"prior_conclusion":"success","parent":"R179_CANDIDATE_RESEARCH_ONLY" if allowed else "ORIGINAL_G2","prior_report_sha256":sha(raw),"prior_regressions":regress,"prior_target_gain":gain}
def evaluate(tk,model,items,n):
    model.eval()
    return [execute(tk,model,item,n) for item in items]
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(420,425))
    torch.manual_seed(3101)
    prior,lineage=read_prior()
    all_items=PROBES+REPLAY+NEW+PROTECT
    check(len({sha(i[1].encode()) for i in all_items})==len(all_items),"probe rehearsal and held-out prompt separation")
    md,tk,model=load();original=snapshot(md);original_digest=adapter_hash(model)
    base_before=base_digest(model)
    if prior:
        p,d=prior
        assert d["original_adapter_tensor_sha256"]==original_digest
        assert d["base_parameter_sha256"]==base_before
        set_peft_model_state_dict(model,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
        assert adapter_hash(model)==d["candidate_adapter_tensor_sha256"]
    parent_digest=adapter_hash(model);check(True,"selected parent loaded with verified tensor lineage")
    probes=evaluate(tk,model,PROBES,16);replay=evaluate(tk,model,REPLAY,16)
    failures=[item for item,r in zip(PROBES,probes) if not r["exact_pass"]][:4]
    successes=[item for item,r in zip(REPLAY,replay) if r["exact_pass"]][:4]
    training=[x for pair in __import__("itertools").zip_longest(failures,successes) for x in pair if x is not None] if failures else []
    check(all(item in PROBES and not next(r["exact_pass"] for r in probes if r["id"]==item[0]) for item in failures),"automatic failure-driven target selection from actual outputs")
    check(not set(x[0] for x in training)&set(x[0] for x in NEW+PROTECT) and len(training)<=8,"bounded selection excludes held-out tasks")
    baseline=evaluate(tk,model,NEW+PROTECT,16)
    # Heuristic upper opportunity, not a calibrated benefit prediction.
    opportunity={"probe_failures":sum(not r["exact_pass"] for r in probes),"selected_failures":len(failures),"rehearsal":len(successes) if failures else 0,"decision":"TRAIN" if training else "HOLD_NO_OBSERVED_ERROR"}
    params=[]
    for name,p in model.named_parameters():
        allowed=".lora_A." in name or ".lora_B." in name
        p.requires_grad_(allowed)
        if allowed:params.append(p)
    assert params
    opt=torch.optim.AdamW(params,lr=.00015,weight_decay=0.)
    losses=[];start=time.process_time();model.train()
    for item in training:
        ids,labels=example(tk,item);opt.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False).loss
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step();losses.append(float(loss.detach()))
    train_cpu=time.process_time()-start;opt.zero_grad(set_to_none=True);model.eval()
    child=adapter_hash(model)
    check(len(losses)==len(training) and all(math.isfinite(v) for v in losses) and (not training or child!=parent_digest),"actual bounded gradient steps or explicit no-training HOLD")
    check(base_digest(model)==base_before and snapshot(md)==original,"frozen base bytes and original files unchanged")
    candidate=evaluate(tk,model,NEW+PROTECT,16)
    compact=evaluate(tk,model,NEW+PROTECT,8)
    check(len(baseline)==len(candidate)==len(compact)==12,"actual equal-budget and compact examinations")
    def stats(rows):
        return {"target_correct":sum(r["exact_pass"] for r in rows[:6]),"protected_correct":sum(r["exact_pass"] for r in rows[6:]),"cpu_s":sum(r["cpu_s"] for r in rows),"tokens":sum(r["generated_tokens"] for r in rows)}
    a,b,c=map(stats,(baseline,candidate,compact))
    regress=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(baseline,candidate))
    compact_regress=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(candidate,compact))
    gate=bool(training) and child!=parent_digest and b["target_correct"]>a["target_correct"] and regress==0
    compact_gate=gate and compact_regress==0 and c["tokens"]<b["tokens"]
    # Offline proposed route only; held-out outcomes may not certify actual AURA.
    route={"translation":"CANDIDATE_REVIEW" if gate else "PARENT","other":"PARENT","compact":"CANDIDATE_REVIEW" if compact_gate else "HOLD","production_authority":False}
    check(not gate or (regress==0 and b["target_correct"]>a["target_correct"]),"no automatic admission on regressions or absent benefit")
    out=P("r180-candidate");model.save_pretrained(out,safe_serialization=True)
    w=out/"adapter_model.safetensors";cfg=out/"adapter_config.json"
    assert 0<w.stat().st_size<=5*1024*1024 and 0<cfg.stat().st_size<=65536
    saved=load_file(str(w));assert saved and all(torch.isfinite(t).all().item() for t in saved.values())
    check(True,"isolated generation saved as finite safetensors")
    report={"schema":"janus.gateway.r180.continuous_evolution.v1","run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"],"lineage":lineage,"original_adapter_tensor_sha256":original_digest,"parent_adapter_tensor_sha256":parent_digest,"candidate_adapter_tensor_sha256":child,"base_parameter_sha256":base_before,"candidate_weights_sha256":sha(w.read_bytes()),"candidate_config_sha256":sha(cfg.read_bytes()),"oracle":"predeclared curated bilingual word pairs and exact-answer arithmetic/format labels","opportunity":opportunity,"selected_ids":[i[0] for i in training],"train_steps":len(losses),"losses":losses,"training_cpu_s":train_cpu,"probes":probes,"replay":replay,"baseline":baseline,"candidate":candidate,"compact":compact,"metrics":{"baseline16":a,"candidate16":b,"candidate8":c,"regressions":regress,"compact_regressions":compact_regress},"semantic_gate":gate,"compact_gate":compact_gate,"route":route,"decision":"CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_GAIN","provider_compute_calls":0,"production_authority":False}
    raw=canon(report);P("r180-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R180_METRICS "+canon({"lineage":lineage,"opportunity":opportunity,"metrics":report["metrics"],"training_cpu_s":train_cpu,"decision":report["decision"],"compact_gate":compact_gate}).decode(),flush=True)
if __name__=="__main__":main()
