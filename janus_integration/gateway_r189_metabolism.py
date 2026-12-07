"""R1.8.9: relation/rule assimilation; output-only versus internal LoRA plasticity.
Pinned registry evidence, bounded research branches; no native admission."""
import json,math,os,resource,time
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash
from gateway_r179_plasticity import base_digest,snapshot,example
from gateway_r182_semantic import read_gen
from gateway_r185_expression import Residual,evaluate,norm,REPLAY,PROTECT
from gateway_r187_generalization import OLD,OLD_REPLAY
from gateway_r188_memory import load_sources,field
P=Path
def truth(x):return "YES" if x else "NO"
def row(i,p,y):return (i,p,str(y))
def build(d):
    s=d["SWARM"]["results"]["metrics"];e=d["EYE"]["counts"];h=d["HRAIN"];f=d["FLOW"];a=d["HOME"]
    router=s["paired_router"]["router"];nopeer=s["paired_router"]["nopeer_router"];n=s["n"]
    gain=s["effects"]["essence"]["real_vs_absent"]["gain"];wins=s["effects"]["essence"]["real_vs_absent"]["wins"];loss=s["effects"]["essence"]["real_vs_absent"]["losses"]
    edges=e["relation_edges"];resolved=e["resolved_relation_edges"];errors=e["parse_error_records"];files=e["files_indexed"];blobs=h["coverage"]["cataloged_blob_count"]
    # Rules explicitly distinguish recorded comparison from causal/general conclusion.
    triples=[
      ("router",router,nopeer,"SWARM R2.3B router","no-peer router"),
      ("peer",wins,loss,"ESSENCE peer wins","peer losses"),
      ("edges",resolved,edges,"EYE resolved edges","all relation edges"),
      ("catalog",files,blobs,"EYE indexed files","HRAiN catalogued blobs")]
    train=[];closed=[]
    for i,x,y,xa,ya in triples:
        for rel,word,ans in [("gt","greater than",truth(x>y)),("eq","equal to",truth(x==y))]:
            train.append(row("train-"+i+rel,"Pinned JANUS record: "+xa+" = "+str(x)+", "+ya+" = "+str(y)+". Is the first "+word+" the second? Answer YES or NO.",ans))
            train.append(row("rec-"+i+rel,"In the pinned JANUS record, is "+xa+" "+word+" "+ya+"? Answer YES or NO.",ans))
            closed.append(row("closed-"+i+rel,"Recall the recorded comparison of "+xa+" with "+ya+". Is it "+word+"? Reply YES or NO.",ans))
    train += [
      row("train-peer-net","Evidence: peer wins = "+str(wins)+", losses = "+str(loss)+". Calculate wins minus losses. Return only the integer.",gain),
      row("train-router-net","Evidence: router = "+str(router)+", no-peer = "+str(nopeer)+". Calculate router minus no-peer. Return only the integer.",router-nopeer),
      row("train-peer-cause","Evidence: a peer router ties the matched no-peer control. Is a positive peer benefit demonstrated by this comparison? Answer YES or NO.","NO"),
      row("train-eye-missing","Evidence: EYE records "+str(errors)+" parse errors. Does this alone establish the cause of the errors? Answer YES or NO.","NO"),
      row("train-hrain-auth","Evidence: HRAiN catalog is read-only and scientific authority is not granted. Does catalog coverage prove a scientific claim? Answer YES or NO.","NO"),
      row("train-control-positive","A matched intervention scores 9 and its control scores 6. Is its observed score higher? Answer YES or NO.","YES"),
      row("train-missing","A report records a planned experiment but no result. Give its actual score as an integer or UNKNOWN.","UNKNOWN"),
      row("train-result","A report records a completed experiment with score 7. Give its actual score as an integer or UNKNOWN.","7")]
    # Held source families and counterfactual controls never used for training.
    planned=f["exam"]["planned_runs"];pair=f["exam"]["paired_instances_per_price"];auth=a["authority_delta"]
    held=[
      row("held-flow-order",f"FLOW preregistration: {planned} planned trials, {pair} paired instances per price. Is the first count larger? Reply YES or NO.",truth(planned>pair)),
      row("held-flow-equal",f"FLOW preregistration records {planned} trials and {pair} instances per price. Are these counts equal? Reply YES or NO.",truth(planned==pair)),
      row("held-flow-difference",f"FLOW record: planned count {planned}, instances per price {pair}. Subtract the second count from the first. Reply with an integer.",planned-pair),
      row("held-flow-unknown","FLOW preregistration has results = null. What is the actual score in this snapshot? Reply with an integer or UNKNOWN.","UNKNOWN"),
      row("held-home-auth",f"HOME checkpoint authority delta = {auth}. Is the recorded increase in authority positive? Reply YES or NO.",truth(auth>0)),
      row("held-home-cause","HOME checkpoint records a source-cohort pass, but explicitly does not grant full issue acceptance. Does the pass alone establish full acceptance? Reply YES or NO.","NO"),
      row("cf-greater","Hypothetical matched experiment: new score 18, control score 12. Is the new score larger? Reply YES or NO.","YES"),
      row("cf-less","Hypothetical matched experiment: new score 12, control score 18. Is the new score larger? Reply YES or NO.","NO"),
      row("cf-zero","Hypothetical experiment: wins 8, losses 8. Give wins minus losses as an integer.","0"),
      row("cf-negative","Hypothetical experiment: wins 3, losses 9. Give wins minus losses as an integer.","-6"),
      row("cf-observed","Hypothetical matched experiment: intervention 21, control 14. Is a positive observed difference present? Reply YES or NO.","YES"),
      row("cf-unknown","A hypothetical experiment is planned for 21 tasks; no outcome is reported. How many were correct? Reply with an integer or UNKNOWN.","UNKNOWN")]
    return train+OLD_REPLAY+REPLAY,closed,held
def receipt():
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47850516377 and meta["head_sha"]=="baaa987b3f25877cb204ad9910e16a0e63ea1094" and meta["status"]=="completed" and meta["conclusion"]=="success"
    root=P("history/metabolism-history");r=root/"47850516377-memory";g=root/"47801668519-generalization"
    x=(r/"report.json").read_bytes();y=(g/"report.json").read_bytes();d,q=map(json.loads,(x,y))
    assert d["decision"]=="HOLD_NO_PROVEN_GAIN" and d["metrics"]["candidate"]["correct"]==0 and d["metrics"]["evidence_regressions"]==1
    assert d["history_sha256"][0]==sha(y) and q["finalist"]=="gentle"
    assert sha((r/"decoder.safetensors").read_bytes())==d["decoder_sha256"]
    w=g/"gentle.safetensors";assert sha(w.read_bytes())==d["parent_decoder_sha256"]
    p,prev,h=read_gen("47717577027","093b4ae07f422c47d2dc3692d46f04e099927c7f")
    assert d["history_sha256"][-1]==h and d["parent_adapter_tensor_sha256"]==prev["candidate_adapter_tensor_sha256"]
    check(True,"failed memory branch preserved and GENTLE parent lineage verified")
    return p,prev,w,[sha(x),sha(y),h],d["sources"]
def stat(rows):
    return {"closed":sum(r["exact_pass"] for r in rows[:8]),"held_source":sum(r["exact_pass"] for r in rows[8:14]),"counterfactual":sum(r["exact_pass"] for r in rows[14:20]),"protected":sum(r["exact_pass"] for r in rows[20:]),"cpu_s":sum(r["cpu_s"] for r in rows),"tokens":sum(r["tokens"] for r in rows)}
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(720,725));torch.manual_seed(3101)
    docs,sources=load_sources();p,prev,w,hist,old_sources=receipt();assert sources==old_sources
    train,closed,held=build(docs);exam=closed+held+OLD+PROTECT
    check(len(train)==31 and len(exam)==29 and len({sha(x[1].encode()) for x in train+exam})==60,"relation curriculum and exam prompts disjoint")
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert orig==prev["original_adapter_tensor_sha256"] and base==prev["base_parameter_sha256"]
    weights=load_file(str(p/"adapter_model.safetensors"));set_peft_model_state_dict(m,weights,adapter_name="default")
    par=adapter_hash(m);assert par==prev["candidate_adapter_tensor_sha256"]
    head=m.get_output_embeddings();dim=head.weight.shape[1];gentle=Residual(dim);gentle.load_state_dict(load_file(str(w)));gentle.eval()
    def arm(items,dec):
        m.eval();hook=head.register_forward_pre_hook(lambda module,args:(dec(args[0]),)+args[1:])
        try:return evaluate(tk,m,items)
        finally:hook.remove()
    baseline=arm(exam,gentle)
    for v in m.parameters():v.requires_grad_(False)
    cached=[]
    for item in train:
        ids,labels=example(tk,item);cache={}
        def capture(module,args):cache["h"]=args[0].detach().clone()
        hook=head.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        finally:hook.remove()
        mask=labels[0,1:]!=-100;cached.append((cache["h"][0,:-1][mask].clone(),labels[0,1:][mask].clone()))
    dec=Residual(dim);dec.load_state_dict(load_file(str(w)));anchors=[v.detach().clone() for v in dec.parameters()]
    opt=torch.optim.AdamW(dec.parameters(),lr=.0005,weight_decay=0.);losses=[];t=time.process_time()
    for x,y in cached:
        opt.zero_grad(set_to_none=True);z=head(dec(x)).float()
        prox=sum((v-a).square().sum() for v,a in zip(dec.parameters(),anchors))/sum(v.numel() for v in dec.parameters())
        loss=torch.nn.functional.cross_entropy(z,y)+100.*prox;assert torch.isfinite(loss);loss.backward()
        torch.nn.utils.clip_grad_norm_(dec.parameters(),.5,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
    out_cpu=time.process_time()-t;dec.eval();output=arm(exam,dec)
    check(len(losses)==31 and adapter_hash(m)==par,"output-only branch trained without changing internal adapter")
    out=P("r189-candidates");out.mkdir()
    save_file({k:v.detach().cpu().contiguous() for k,v in dec.state_dict().items()},str(out/"output.safetensors"))
    # Internal branch starts from same G2 and same frozen GENTLE decoder.
    for v in gentle.parameters():v.requires_grad_(False)
    params=[]
    for name,v in m.named_parameters():
        active=".lora_A." in name or ".lora_B." in name;v.requires_grad_(active)
        if active:params.append(v)
    anchors=[v.detach().clone() for v in params];opt=torch.optim.AdamW(params,lr=.0001,weight_decay=0.)
    ll=[];t=time.process_time();m.train()
    hook=head.register_forward_pre_hook(lambda module,args:(gentle(args[0]),)+args[1:])
    try:
        for item in train:
            ids,labels=example(tk,item);opt.zero_grad(set_to_none=True)
            ce=m(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False).loss
            prox=sum((v-a).square().sum() for v,a in zip(params,anchors))/sum(v.numel() for v in params)
            loss=ce+100.*prox;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True);opt.step();ll.append(float(loss.detach()))
    finally:hook.remove()
    inner_cpu=time.process_time()-t;opt.zero_grad(set_to_none=True);m.eval();child=adapter_hash(m)
    check(len(ll)==31 and child!=par,"actual internal LoRA plasticity with frozen output decoder")
    inner=arm(exam,gentle);m.save_pretrained(out/"internal",safe_serialization=True)
    check(base_digest(m)==base and snapshot(md)==original,"base and original model files unchanged")
    files={"output.safetensors":out/"output.safetensors","adapter_model.safetensors":out/"internal/adapter_model.safetensors","adapter_config.json":out/"internal/adapter_config.json"}
    for k,f in files.items():
        assert 0<f.stat().st_size<=5*1024*1024
        if k.endswith(".safetensors"):assert all(torch.isfinite(v).all().item() for v in load_file(str(f)).values())
    check(True,"both distinct experimental branches serialized")
    metrics={k:stat(r) for k,r in (("baseline",baseline),("output",output),("internal",inner))}
    reg={k:sum(a["exact_pass"] and not b["exact_pass"] for a,b in zip(baseline,r)) for k,r in (("output",output),("internal",inner))}
    # Both hypotheses are preregistered; no winner selection on this exam.
    eligible={k:reg[k]==0 and metrics[k]["closed"]>metrics["baseline"]["closed"] and metrics[k]["held_source"]+metrics[k]["counterfactual"]>metrics["baseline"]["held_source"]+metrics["baseline"]["counterfactual"] for k in reg}
    report={"schema":"janus.gateway.r189.metabolism.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"sources":sources,"history_sha256":hist,"parent_adapter_tensor_sha256":par,"internal_adapter_tensor_sha256":child,"base_parameter_sha256":base,"parent_decoder_sha256":sha(w.read_bytes()),"training_prompt_sha256":[sha(x[1].encode()) for x in train],"exam_prompt_sha256":[sha(x[1].encode()) for x in exam],"losses":{"output":losses,"internal":ll},"training_cpu_s":{"output":out_cpu,"internal":inner_cpu},"weights_sha256":{k:sha(f.read_bytes()) for k,f in files.items()},"rows":{"baseline":baseline,"output":output,"internal":inner},"metrics":metrics,"regressions":reg,"eligible":eligible,"decision":"RESEARCH_REVIEW" if any(eligible.values()) else "HOLD_NO_PROVEN_GAIN","production_authority":False,"provider_compute_calls":0}
    raw=canon(report);P("r189-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R189_METRICS "+canon({"metrics":metrics,"regressions":reg,"eligible":eligible,"decision":report["decision"],"training_cpu_s":report["training_cpu_s"]}).decode(),flush=True)
if __name__=="__main__":main()
