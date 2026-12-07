"""R1.8.6: compare output-only CE and contrastive alignment on matched diagnostic failures.
Frozen G2; curated labels; validation-only selection; no production authority."""
import json,math,os,resource,time,unicodedata
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash,ids_for
from gateway_r179_plasticity import base_digest,snapshot,example
from gateway_r182_semantic import read_gen
from gateway_r183_representation import TEST
from gateway_r184_decoding import LABELS,prompt
from gateway_r185_expression import Residual,REPLAY,PROTECT,task,norm
P=Path
STRATEGIES=[("ce-low",.0005,0.),("ce-high",.003,0.),("contrast-high",.003,1.)]
VALID=[task("val-bat0","bat","A nocturnal bat hung from a tree.","летучая мышь"),task("val-bat1","bat","A cricket bat lay on the field.","бита"),task("val-seal0","seal","A marine seal caught a fish.","тюлень"),task("val-seal1","seal","The official seal marked the document.","печать"),("val-math","What is 16 plus 7? Answer only with the number.","23"),("val-format","Return exactly JADE, nothing else.","jade")]
NOVEL=[task("novel-club0","club","She joined a chess club.","клуб"),task("novel-club1","club","The guard held a heavy wooden club.","дубинка"),task("novel-scale0","scale","The fish lost a scale from its skin.","чешуя"),task("novel-scale1","scale","She weighed the parcel on a scale.","весы")]
def receipt():
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47719384601 and meta["head_sha"]=="9eb2b9cf4dc289471bc984c4fd5f87cb1180e987" and meta["status"]=="completed" and meta["conclusion"]=="success"
    root=P("history/metabolism-history");a=(root/"47719384601-expression/report.json").read_bytes();b=(root/"47719091126-decoding.json").read_bytes()
    prev,diag=map(json.loads,(a,b))
    assert prev["schema"]=="janus.gateway.r185.expression.v1" and prev["decision"]=="HOLD_NO_PROVEN_GAIN" and prev["diagnostic_sha256"]==sha(b)
    assert diag["schema"]=="janus.gateway.r184.decoding.v1" and len(diag["rows"])==16
    assert all(x["production_authority"] is False and x["provider_compute_calls"]==0 for x in (prev,diag))
    assert sha((root/"47719384601-expression/decoder.safetensors").read_bytes())==prev["decoder_sha256"]
    p,d,h=read_gen("47717577027","093b4ae07f422c47d2dc3692d46f04e099927c7f")
    assert diag["parent_report_sha256"]==h and prev["parent_report_sha256"]==h and diag["parent_adapter_tensor_sha256"]==d["candidate_adapter_tensor_sha256"]
    check(True,"previous failed output decoder and matched diagnostic lineage verified")
    return p,d,diag,[sha(a),sha(b),h]
def evaluate(tk,m,items,decoder=None):
    out=[];head=m.get_output_embeddings()
    def patch(module,args):return (decoder(args[0]),)+args[1:]
    handle=head.register_forward_pre_hook(patch) if decoder is not None else None
    try:
        for i,p,y in items:
            ids=ids_for(tk,p);t=time.process_time()
            target,lab=example(tk,(i,p,y));first=int(lab[0,ids.shape[1]])
            assert first>=0
            with torch.inference_mode():
                z=m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True).logits[0,-1].float()
                rank=1+int((z>z[first]).sum())
                margin=float(z[first]-z.max())
                seq=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=16,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
            tok=seq[0,ids.shape[1]:].tolist();raw=tk.decode(tok,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            out.append({"id":i,"prompt_sha256":sha(p.encode()),"expected":y,"raw":raw,"exact_pass":norm(raw)==norm(y),"first_rank":rank,"first_logit_margin":margin,"tokens":len(tok),"cpu_s":time.process_time()-t})
    finally:
        if handle:handle.remove()
    return out
def stat(rows,n):
    return {"target_correct":sum(r["exact_pass"] for r in rows[:n]),"protected_correct":sum(r["exact_pass"] for r in rows[n:]),"mean_first_rank":sum(r["first_rank"] for r in rows[:n])/n,"mean_first_margin":sum(r["first_logit_margin"] for r in rows[:n])/n,"cpu_s":sum(r["cpu_s"] for r in rows),"tokens":sum(r["tokens"] for r in rows)}
def reg(a,b):return sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(a,b))
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(600,605));torch.manual_seed(3101)
    p,prev,diag,hist=receipt()
    train=[];sources=[]
    # Select actual failed free responses for which both restricted scores favor the correct answer.
    for lemma,a,b in TEST:
        for j,s in enumerate(a[:2]+b[:2]):
            row=next(x for x in diag["rows"] if x["id"]==lemma+"-"+str(j))
            pr=prompt(lemma,s);assert row["prompt_sha256"]==sha(pr.encode())
            if not row["free_correct"] and row["forced_mean_correct"] and row["forced_sum_correct"]:
                train.append(("train-"+row["id"],pr,LABELS[lemma][j//2]));sources.append(row["id"])
    train=train[:8];sources=sources[:8];assert len(train)>=3
    train+=REPLAY
    transfer=[( "transfer-"+lemma+str(sense),prompt(lemma,ctx[2]),LABELS[lemma][sense]) for lemma,a,b in TEST for sense,ctx in enumerate((a,b))]
    exam=transfer+NOVEL+PROTECT
    check(len(exam)==18 and len({sha(x[1].encode()) for x in train+VALID+exam})==len(train)+len(VALID)+len(exam),"diagnostic-driven examples and disjoint validation and exam prompts")
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert orig==prev["original_adapter_tensor_sha256"] and base==prev["base_parameter_sha256"]
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);assert par==prev["candidate_adapter_tensor_sha256"]
    for v in m.parameters():v.requires_grad_(False)
    m.eval();head=m.get_output_embeddings();dim=head.weight.shape[1]
    cached=[]
    for i,pr,y in train:
        ids,labels=example(tk,(i,pr,y));pre=ids_for(tk,pr);cache={}
        def capture(module,args):cache["h"]=args[0].detach().clone()
        hook=head.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        finally:hook.remove()
        mask=labels[0,1:]!=-100;x=cache["h"][0,:-1][mask].clone();target=labels[0,1:][mask].clone()
        with torch.inference_mode():seq=m.generate(pre,attention_mask=torch.ones_like(pre),max_new_tokens=16,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
        wrong=seq[0,pre.shape[1]:].tolist()
        pos=next((j for j,(a,b) in enumerate(zip(target.tolist(),wrong)) if a!=b),None) if i.startswith("train-") else None
        cached.append((x,target,pos,wrong[pos] if pos is not None else None))
    check(sum(x[2] is not None for x in cached)>=3,"real free-generation errors supply contrastive token negatives")
    baseline_val=evaluate(tk,m,VALID);results=[];weights={}
    out=P("r186-candidates");out.mkdir()
    for name,lr,contrast in STRATEGIES:
        torch.manual_seed(186);dec=Residual(dim);opt=torch.optim.AdamW(dec.parameters(),lr=lr,weight_decay=0.)
        losses=[];start=time.process_time();dec.train()
        for epoch in range(3):
            for x,y,pos,neg in cached:
                opt.zero_grad(set_to_none=True);z=head(dec(x)).float()
                ce=torch.nn.functional.cross_entropy(z,y)
                ranking=torch.nn.functional.softplus(1.-(z[pos,y[pos]]-z[pos,neg])) if pos is not None else ce*0
                loss=ce+contrast*ranking;assert torch.isfinite(loss);loss.backward()
                torch.nn.utils.clip_grad_norm_(dec.parameters(),1.,error_if_nonfinite=True);opt.step()
                losses.append(float(loss.detach()))
        cpu=time.process_time()-start;dec.eval()
        v=evaluate(tk,m,VALID,dec);vs=stat(v,4)
        file=out/(name+".safetensors");save_file({k:t.detach().cpu().contiguous() for k,t in dec.state_dict().items()},str(file))
        assert 0<file.stat().st_size<=1048576 and all(torch.isfinite(t).all().item() for t in load_file(str(file)).values())
        results.append({"name":name,"lr":lr,"contrast_weight":contrast,"steps":len(losses),"losses":losses,"training_cpu_s":cpu,"validation":v,"metrics":vs,"validation_regressions":reg(baseline_val,v),"weights_sha256":sha(file.read_bytes())})
        weights[name]=file
    check(len(results)==3 and len({r["weights_sha256"] for r in results})==3,"three distinct bounded output-only candidates trained and preserved")
    # Predeclared rank: no regression first, then validation target accuracy, first-token rank, name.
    chosen=min(results,key=lambda r:(r["validation_regressions"],-r["metrics"]["target_correct"],r["metrics"]["mean_first_rank"],r["name"]))
    eligible=chosen["validation_regressions"]==0 and chosen["metrics"]["target_correct"]>stat(baseline_val,4)["target_correct"]
    check(True,"finalist fixed using validation only before held-out generation")
    dec=Residual(dim);dec.load_state_dict(load_file(str(weights[chosen["name"]])));dec.eval()
    a=evaluate(tk,m,exam);b=evaluate(tk,m,exam,dec)
    check(len(a)==len(b)==18,"actual free generation and first-token ranks on held-out tasks")
    def finalstat(rows):
        s=stat(rows,12);s.update(transfer_correct=sum(r["exact_pass"] for r in rows[:8]),novel_correct=sum(r["exact_pass"] for r in rows[8:12]));return s
    x,y=finalstat(a),finalstat(b);r=reg(a,b)
    gate=eligible and y["transfer_correct"]>x["transfer_correct"] and y["novel_correct"]>=x["novel_correct"] and r==0
    check(adapter_hash(m)==par and base_digest(m)==base and snapshot(md)==original,"all G2 parameter bytes and original files unchanged")
    report={"schema":"janus.gateway.r186.alignment.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"history_sha256":hist,"parent_adapter_tensor_sha256":par,"base_parameter_sha256":base,"source_ids":sources,"training_count":len(train),"contrast_count":sum(x[2] is not None for x in cached),"hidden_size":dim,"rank":8,"validation_baseline":baseline_val,"candidates":results,"finalist":chosen["name"],"validation_gate":eligible,"baseline":a,"candidate":b,"metrics":{"baseline":x,"candidate":y,"regressions":r},"decision":"CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_GAIN","production_authority":False,"provider_compute_calls":0}
    raw=canon(report);P("r186-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R186_METRICS "+canon({"finalist":chosen["name"],"validation_gate":eligible,"metrics":report["metrics"],"decision":report["decision"],"validation":[{"name":r["name"],"metrics":r["metrics"],"regressions":r["validation_regressions"]} for r in results]}).decode(),flush=True)
if __name__=="__main__":main()
