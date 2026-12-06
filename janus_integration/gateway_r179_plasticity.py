"""R1.7.9 bounded selective LoRA update on observed translation weakness.
Frozen base, original checkout untouched, isolated candidate, no production promotion."""
import hashlib,json,math,os,resource,statistics,time
from pathlib import Path
import torch
from gateway_r176_calibration import canon,sha,check,execute,load,adapter_hash
P=Path
# Failure-derived training examples plus rehearsal, all distinct from the evaluation set.
TRAIN=[("a","Translate the English word dog into Russian. Answer with only the translated word.","собака"),("b","Translate the English word water into Russian. Answer with only the translated word.","вода"),("c","Translate the English word sun into Russian. Answer with only the translated word.","солнце"),("d","Translate the English word apple into Russian. Answer with only the translated word.","яблоко"),("e","Translate the English word book into Russian. Answer with only the translated word.","книга"),("f","Translate the English word fish into Russian. Answer with only the translated word.","рыба"),("g","What is 3 plus 4? Reply with only the number.","7"),("h","Return exactly BLACK, nothing else.","black"),("i","Name Earth's natural satellite. Reply with just the English name.","moon"),("j","What is 8 minus 2? Reply with only the number.","6"),("k","Return exactly WHITE, nothing else.","white"),("l","What is 5 times 3? Reply with only the number.","15")]
TARGET=[("m","Translate the English word bird into Russian. Answer with only the translated word.","птица"),("n","Translate the English word bread into Russian. Answer with only the translated word.","хлеб"),("o","Translate the English word snow into Russian. Answer with only the translated word.","снег"),("p","Translate the English word star into Russian. Answer with only the translated word.","звезда"),("q","Translate the English word door into Russian. Answer with only the translated word.","дверь"),("r","Translate the English word milk into Russian. Answer with only the translated word.","молоко")]
RETAIN=[("s","What is 4 times 3? Answer with only the number.","12"),("t","Return exactly the word BLUE. Do not add any other text.","blue"),("u","What is 17 minus 8? Answer with only the number.","9"),("v","Return exactly PURPLE. Nothing else.","purple"),("w","What is 11 plus 12? Reply with only the number.","23"),("x","Return exactly AMBER, nothing else.","amber")]
SYSTEM="Follow the user's instructions precisely. Answer briefly."
def base_digest(model):
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        if ".lora_A." in name or ".lora_B." in name:continue
        h.update(name.encode());h.update(str(tuple(p.shape)).encode());h.update(str(p.dtype).encode())
        h.update(memoryview(p.detach().cpu().contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()
def read_history():
    p=P("history/metabolism-history")
    a_raw=(p/"47715012851.json").read_bytes();b_raw=(p/"47715399193.json").read_bytes();a,b=map(json.loads,(a_raw,b_raw))
    assert a["schema"]=="janus.metabolism.history.v1" and a["run"]=="47715012851"
    assert b["schema"]=="janus.metabolism.history.v2" and b["run"]=="47715399193" and b["prior_history_sha256"]==sha(a_raw)
    for d in (a,b):
        assert d["production_authority"] is False and d["provider_compute_calls"]==0 and d["policy_sha256"]==sha(canon(d["policy"]))
    failed=[r for r in b["train"] if r["id"]=="j" and not r["exact_pass"]]
    assert len(failed)==3
    assert next(t for t in a["heldout"] if t["id"]=="g")["fixed"]["exact_pass"] is False
    assert next(t for t in b["heldout"] if t["id"]=="o")["fixed"]["exact_pass"] is False
    check(True,"actual translation weakness bound to two historical receipts")
    return [sha(a_raw),sha(b_raw)]
def snapshot(md):
    return {str(p.relative_to(md)):sha(p.read_bytes()) for p in sorted(md.rglob("*")) if p.is_file()}
def example(tk,item):
    _,p,target=item
    msgs=[{"role":"system","content":SYSTEM},{"role":"user","content":p}]
    pre=tk.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
    full=tk.apply_chat_template(msgs+[{"role":"assistant","content":target}],tokenize=True,add_generation_prompt=False)
    assert full[:len(pre)]==pre and len(full)>len(pre) and len(full)<=128
    ids=torch.tensor([full],dtype=torch.long);labels=ids.clone();labels[:,:len(pre)]=-100
    return ids,labels
def run_eval(tk,model,n):
    model.eval()
    return [dict(execute(tk,model,item,n),group="translation" if item in TARGET else "retention") for item in TARGET+RETAIN]
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(420,425))
    torch.manual_seed(3101)
    hist=read_history()
    hashes=[sha(i[1].encode()) for i in TRAIN+TARGET+RETAIN]
    check(len(set(hashes))==24,"training and evaluation prompts disjoint")
    md,tk,model=load();original=snapshot(md);original_adapter=adapter_hash(model)
    baseline=run_eval(tk,model,16)
    check(len(baseline)==12,"twelve actual baseline answers")
    base_before=base_digest(model)
    trainable=[]
    for name,p in model.named_parameters():
        allowed=".lora_A." in name or ".lora_B." in name
        p.requires_grad_(allowed)
        if allowed:trainable.append((name,p))
    check(bool(trainable) and all((".lora_A." in n or ".lora_B." in n) for n,p in trainable),"only original LoRA tensors trainable")
    params=[p for _,p in trainable];optimizer=torch.optim.AdamW(params,lr=0.0002,weight_decay=0.)
    losses=[];start=time.process_time()
    model.train()
    # One bounded pass, deterministic order interleaves translation and rehearsal.
    for idx in [0,6,1,7,2,8,3,9,4,10,5,11]:
        ids,labels=example(tk,TRAIN[idx]);optimizer.zero_grad(set_to_none=True)
        loss=model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False).loss
        assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step();losses.append(float(loss.detach()))
    cpu_train=time.process_time()-start;optimizer.zero_grad(set_to_none=True)
    model.eval()
    check(len(losses)==12 and all(math.isfinite(x) for x in losses),"twelve real gradient updates completed")
    candidate_adapter=adapter_hash(model)
    check(candidate_adapter!=original_adapter,"candidate LoRA tensor digest changed")
    check(base_digest(model)==base_before,"all frozen base parameter bytes unchanged")
    check(snapshot(md)==original,"original adapter files unchanged")
    full=run_eval(tk,model,16);compact=run_eval(tk,model,8)
    check(len(full)==len(compact)==12,"candidate evaluated at equal and shorter budgets")
    def stats(rows):
        return {"target_correct":sum(r["exact_pass"] for r in rows if r["group"]=="translation"),"retention_correct":sum(r["exact_pass"] for r in rows if r["group"]=="retention"),"tokens":sum(r["generated_tokens"] for r in rows),"cpu_s":sum(r["cpu_s"] for r in rows)}
    a,b,c=map(stats,(baseline,full,compact))
    reg=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(baseline,full) if x["group"]=="retention")
    short_reg=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(full,compact))
    semantic_gate=b["target_correct"]>=a["target_correct"]+1 and reg==0
    compact_gate=semantic_gate and short_reg==0 and c["tokens"]<b["tokens"]
    check(all(math.isfinite(t["cpu_s"]) for t in (a,b,c)),"quality and measured resource outcomes recorded separately")
    out=P("r179-candidate");model.save_pretrained(out,safe_serialization=True)
    weights=out/"adapter_model.safetensors";config=out/"adapter_config.json"
    assert weights.is_file() and config.is_file() and weights.stat().st_size<=5*1024*1024 and config.stat().st_size<=65536
    # Load serialization to ensure all saved tensors finite; no pickle.
    from safetensors.torch import load_file
    saved=load_file(str(weights));assert saved and all(torch.isfinite(t).all().item() for t in saved.values())
    check(True,"bounded candidate safetensors saved and validated")
    report={"schema":"janus.gateway.r179.selective_plasticity.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"history_sha256":hist,"original_adapter_tensor_sha256":original_adapter,"candidate_adapter_tensor_sha256":candidate_adapter,"base_parameter_sha256":base_before,"candidate_weights_sha256":sha(weights.read_bytes()),"candidate_config_sha256":sha(config.read_bytes()),"trainable_parameters":sum(p.numel() for p in params),"train_steps":12,"training_cpu_s":cpu_train,"losses":losses,"metrics":{"baseline16":a,"candidate16":b,"candidate8":c,"retention_regressions":reg,"compact_regressions":short_reg},"baseline":baseline,"candidate":full,"compact":compact,"semantic_gate":semantic_gate,"compact_gate":compact_gate,"decision":"CANDIDATE_REVIEW" if semantic_gate else "HOLD_NO_PROVEN_GAIN","provider_compute_calls":0,"production_authority":False}
    raw=canon(report);P("r179-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R179_METRICS "+canon({"metrics":report["metrics"],"training_cpu_s":cpu_train,"trainable_parameters":report["trainable_parameters"],"decision":report["decision"],"compact_gate":compact_gate}).decode(),flush=True)
if __name__=="__main__":main()
