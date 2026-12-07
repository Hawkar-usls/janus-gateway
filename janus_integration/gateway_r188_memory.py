"""R1.8.8: source-bound memory assimilation vs retrieval, frozen G2.
Finite experiment. No peer inference, paid provider, native or production authority."""
import json,math,os,resource,time,hashlib
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash
from gateway_r179_plasticity import base_digest,snapshot,example
from gateway_r182_semantic import read_gen
from gateway_r185_expression import Residual,evaluate,norm,REPLAY,PROTECT
from gateway_r187_generalization import OLD,OLD_REPLAY
P=Path
# Source blobs fetched directly from exact commits; verify Git object identity.
SOURCES={
"SWARM":("872aa5c46006a427ece7c143baa34c8d9b6ddd40","data/SWARM_INTELLIGENCE_R2_3B.json","22249633aebec2dcacad9c007a117ecef1528186"),
"EYE":("de7b678e22da6f3485bff71b67ced79928c50aad","EYE/generated/EYE-TRAINING-RECEIPT.json","b08dba2b382d4ceaf9f90b9b069bc2029f59018e"),
"HRAIN":("5f4b458cda5f9bb90d70c24393ea5138512872f2","assets/hrain-full-memory/manifest.json","f8e052fda5f15497ea801be48001850dbc80121c"),
"FLOW":("7df0b3cbbb520fb497920820120cd94b7718747e","data/FLOW_R2_5_EXPLORATION_HOMEOSTASIS_RECEIPT.json","f798770a17f13a9579258a258e729393a6bcecb2"),
"HOME":("daf1bc3b2c75358fe1584722dab06b8c2d582eff","data/autonomy_loop/CHECKPOINT.json","e033d513fd5033689ee5f7174cf915e2910cbced"),
"AUDIT":("b4c817fe65b75b1a33002ba97b27e1b6b76ac881","data/JANUS_GATEWAY_R1_8_7_CROSS_MODULE_AUDIT.json",None)}
def field(d,path):
    for k in path.split("."):d=d[k]
    return d
# Training facts are actual scalar fields, not arbitrary summaries.
FACTS=[
("swarm-router","SWARM","results.metrics.paired_router.router","correct answers of the R2.3B router"),
("swarm-total","SWARM","results.metrics.n","total assessment tasks in R2.3B"),
("swarm-nopeer","SWARM","results.metrics.paired_router.nopeer_router","correct answers of the R2.3B no-peer router"),
("swarm-effect","SWARM","results.metrics.effects.essence.real_vs_absent.gain","net ESSENCE real-peer gain versus absent peer in R2.3B"),
("eye-files","EYE","counts.files_indexed","files indexed in the EYE training receipt"),
("eye-errors","EYE","counts.parse_error_records","parse-error records in the EYE training receipt"),
("eye-relations","EYE","counts.resolved_relation_edges","resolved relation edges in the EYE training receipt"),
("hrain-blobs","HRAIN","coverage.cataloged_blob_count","cataloged blobs in the HRAiN full-memory manifest")]
HELD=[
("flow-planned","FLOW","exam.planned_runs","planned synthetic trial count in FLOW R2.5"),
("flow-paired","FLOW","exam.paired_instances_per_price","paired instances per price in FLOW R2.5"),
("flow-parent","FLOW","implementation.parent_pr","parent pull request number in FLOW R2.5"),
("home-authority","HOME","authority_delta","authority delta in the HOME checkpoint")]
def load_sources():
    docs={};receipts={}
    for name,(commit,path,blob) in SOURCES.items():
        raw=P("memory/"+name+".json").read_bytes()
        assert 0<len(raw)<=2*1024*1024
        got=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
        assert blob is None or blob==got
        docs[name]=json.loads(raw);receipts[name]={"commit":commit,"path":path,"blob":got,"sha256":sha(raw)}
    a=docs["AUDIT"];assert a["r187"]["run"]==47801668519 and a["gs_delta"]==0 and a["native_bindings_verified"] is False
    check(True,"five exact memory source blobs plus cross-module audit verified")
    return docs,receipts
def prompt(i,desc,value,mode):
    if mode==0:p="In the pinned JANUS project memory, what is the "+desc+"? Return only the integer."
    elif mode==1:p="Give only the recorded integer for the "+desc+" in the pinned JANUS snapshot."
    else:p="Recall the "+desc+" from the specified JANUS snapshot. Answer with just its number."
    return (i,p,str(value))
def evprompt(i,desc,value,evidence):
    return (i,"Source evidence: "+evidence+"\nQuestion: What is the "+desc+"? Answer with only the integer, or UNKNOWN if absent.",str(value))
def stats(rows,n):
    return {"correct":sum(x["exact_pass"] for x in rows[:n]),"protected_correct":sum(x["exact_pass"] for x in rows[n:]),"cpu_s":sum(x["cpu_s"] for x in rows),"tokens":sum(x["tokens"] for x in rows)}
def reg(a,b):
    assert [x["id"] for x in a]==[x["id"] for x in b]
    return sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(a,b))
def receipt():
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47801668519 and meta["head_sha"]=="8c7a4c185cec9f2acaca1ec9faf6800cbe0d690d" and meta["status"]=="completed" and meta["conclusion"]=="success"
    root=P("history/metabolism-history");r=root/"47801668519-generalization";q=root/"47795382007-alignment"
    raw=(r/"report.json").read_bytes();old=(q/"report.json").read_bytes();d,z=map(json.loads,(raw,old))
    assert d["decision"]=="HOLD_NO_PROVEN_GAIN" and d["finalist"]=="gentle" and d["validation_gate"] is False and d["prior_report_sha256"]==sha(old)
    assert z["decision"]=="HOLD_NO_PROVEN_GAIN" and z["finalist"]=="ce-low"
    gw=r/"gentle.safetensors";cw=q/"ce-low.safetensors"
    assert sha(gw.read_bytes())==next(c["weights_sha256"] for c in d["candidates"] if c["name"]=="gentle")
    assert sha(cw.read_bytes())==next(c["weights_sha256"] for c in z["candidates"] if c["name"]=="ce-low")==d["held_decoder_sha256"]
    p,prev,h=read_gen("47717577027","093b4ae07f422c47d2dc3692d46f04e099927c7f")
    assert d["parent_report_sha256"]==h and d["parent_adapter_tensor_sha256"]==prev["candidate_adapter_tensor_sha256"]
    check(True,"held GENTLE and CE LOW lineage and bytes verified")
    return p,prev,gw,cw,[sha(raw),sha(old),h]
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(600,605));torch.manual_seed(3101)
    docs,receipts=load_sources();p,prev,gw,cw,hist=receipt()
    facts=[(i,f,k,desc,field(docs[f],k)) for i,f,k,desc in FACTS]
    held=[(i,f,k,desc,field(docs[f],k)) for i,f,k,desc in HELD]
    assert all(type(v) is int for i,f,k,desc,v in facts+held)
    check(not {x[1] for x in facts}&{x[1] for x in held},"training and novel evidence source families disjoint")
    train=[prompt("train-"+i+"-"+str(m),desc,v,m) for i,f,k,desc,v in facts for m in (0,1)]
    # Train extraction and abstention only on training families, not held evidence.
    train+=[evprompt("extract-"+i,desc,v,desc+" = "+str(v)+".") for i,f,k,desc,v in facts[:3]]
    train+=[evprompt("unknown-eye","exact EYE future index size","UNKNOWN","The EYE receipt reports an historical index count."),evprompt("unknown-swarm","future SWARM result","UNKNOWN","The source records an earlier assessment only.")]
    train+=OLD_REPLAY+REPLAY
    recall=[prompt("recall-"+i,desc,v,2) for i,f,k,desc,v in facts]
    protect=OLD+PROTECT;closed=recall+protect
    novel=[evprompt("held-"+i,desc,v,desc+" = "+str(v)+".") for i,f,k,desc,v in held]
    flow=docs["FLOW"];n=field(flow,"exam.planned_runs");k=field(flow,"exam.paired_instances_per_price")
    assert n%k==0
    novel+=[("held-derived-flow","Source evidence: FLOW planned trials = "+str(n)+", paired instances per price = "+str(k)+". Compute planned trials divided by paired instances per price. Return only the integer.",str(n//k))]
    novel+=[evprompt("held-unknown-flow","actual final score of the FLOW R2.5 exam","UNKNOWN","The pinned receipt reports planned trials only; exam results = null."),evprompt("held-unknown-home","number of private ACKs in the HOME checkpoint","UNKNOWN","The checkpoint reports current phase and authority delta only.")]
    check(len(train)==28 and len(closed)==17 and len(novel)==7 and len({sha(x[1].encode()) for x in train+closed+novel})==52,"source-derived curriculum and disjoint evaluation prompt hashes")
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert orig==prev["original_adapter_tensor_sha256"] and base==prev["base_parameter_sha256"]
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);assert par==prev["candidate_adapter_tensor_sha256"]
    for t in m.parameters():t.requires_grad_(False)
    m.eval();head=m.get_output_embeddings();dim=head.weight.shape[1]
    gentle=Residual(dim);gentle.load_state_dict(load_file(str(gw)));gentle.eval()
    ce=Residual(dim);ce.load_state_dict(load_file(str(cw)));ce.eval()
    def eval_arm(items,decoder=None):
        h=head.register_forward_pre_hook(lambda module,args:(decoder(args[0]),)+args[1:]) if decoder is not None else None
        try:return evaluate(tk,m,items)
        finally:
            if h:h.remove()
    a=eval_arm(closed);b=eval_arm(closed,ce);g=eval_arm(closed,gentle);ne=eval_arm(novel,gentle)
    cached=[]
    for item in train:
        ids,labels=example(tk,item);cache={}
        def capture(module,args):cache["h"]=args[0].detach().clone()
        h=head.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        finally:h.remove()
        mask=labels[0,1:]!=-100;x=cache["h"][0,:-1][mask].clone();y=labels[0,1:][mask].clone()
        assert 0<len(y)<=24;cached.append((x,y))
    check(len(cached)==28,"actual frozen head inputs captured from source-derived supervision")
    dec=Residual(dim);dec.load_state_dict(load_file(str(gw)));anchors=[v.detach().clone() for v in dec.parameters()]
    opt=torch.optim.AdamW(dec.parameters(),lr=.0005,weight_decay=0.)
    losses=[];start=time.process_time()
    # Fixed bounded exploration, no adaptive production scheduler.
    for epoch in range(3):
        dec.train()
        for x,y in cached:
            opt.zero_grad(set_to_none=True);z=head(dec(x)).float()
            prox=sum((v-u).square().sum() for v,u in zip(dec.parameters(),anchors))/sum(v.numel() for v in dec.parameters())
            loss=torch.nn.functional.cross_entropy(z,y)+100.*prox
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(dec.parameters(),.5,error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()))
    cpu=time.process_time()-start;dec.eval()
    check(len(losses)==84,"84 actual output-only updates within fixed experiment budget")
    c=eval_arm(closed,dec);nc=eval_arm(novel,dec)
    # Exact structured field extraction is a retrieval ceiling for the four lookup tasks only.
    # It does not measure model reasoning or recall.
    retrieval=[{"id":"held-"+i,"source":f,"path":k,"value":str(field(docs[f],k))} for i,f,k,desc,v in held]
    check(all(r["value"]==novel[j][2] for j,r in enumerate(retrieval)),"structured lookup comparator bound to four source fields")
    sa,sb,sg,sc=[stats(r,8) for r in (a,b,g,c)]
    r0,r1,r2=reg(a,c),reg(b,c),reg(g,c)
    ns=lambda r:{"extraction":sum(x["exact_pass"] for x in r[:4]),"reasoning":sum(x["exact_pass"] for x in r[4:5]),"abstention":sum(x["exact_pass"] for x in r[5:])}
    ng,nnew=ns(ne),ns(nc)
    gate=sc["correct"]>max(sa["correct"],sb["correct"],sg["correct"]) and r0==r1==r2==0 and reg(ne,nc)==0
    check(adapter_hash(m)==par and base_digest(m)==base and snapshot(md)==original,"all existing G2 weights unchanged")
    out=P("r188-decoder.safetensors");save_file({k:v.detach().cpu().contiguous() for k,v in dec.state_dict().items()},str(out))
    assert 0<out.stat().st_size<=1048576 and all(torch.isfinite(v).all().item() for v in load_file(str(out)).values())
    check(True,"separate memory assimilation decoder serialized")
    report={"schema":"janus.gateway.r188.memory.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"history_sha256":hist,"sources":receipts,"facts":[{"id":i,"source":f,"path":k,"value":v} for i,f,k,desc,v in facts],"held_facts":retrieval,"parent_adapter_tensor_sha256":par,"base_parameter_sha256":base,"parent_decoder_sha256":sha(gw.read_bytes()),"decoder_sha256":sha(out.read_bytes()),"training_prompt_sha256":[sha(x[1].encode()) for x in train],"closed_prompt_sha256":[sha(x[1].encode()) for x in closed],"novel_prompt_sha256":[sha(x[1].encode()) for x in novel],"losses":losses,"training_cpu_s":cpu,"closed":{"base":a,"ce_low":b,"gentle":g,"candidate":c},"evidence":{"gentle":ne,"candidate":nc},"metrics":{"base":sa,"ce_low":sb,"gentle":sg,"candidate":sc,"regressions":[r0,r1,r2],"evidence_gentle":ng,"evidence_candidate":nnew,"evidence_regressions":reg(ne,nc),"retrieval_lookup":4},"decision":"MEMORY_CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_GAIN","production_authority":False,"provider_compute_calls":0}
    raw=canon(report);P("r188-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R188_METRICS "+canon({"metrics":report["metrics"],"decision":report["decision"],"training_cpu_s":cpu}).decode(),flush=True)
if __name__=="__main__":main()
