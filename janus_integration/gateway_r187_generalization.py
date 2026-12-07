"""R1.8.7: research-only continuation from held CE LOW, lemma-disjoint generalization.
No native organ or production admission. Curated semantic facts, generated prompt variants."""
import json,math,os,resource,time
from pathlib import Path
import torch
from safetensors.torch import load_file,save_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash,ids_for
from gateway_r179_plasticity import base_digest,snapshot,example
from gateway_r182_semantic import read_gen
from gateway_r185_expression import Residual,REPLAY,PROTECT,norm
from gateway_r186_alignment import evaluate,stat,reg
P=Path
# Entire lemmas disjoint across the three new splits.
TRAIN=[
("port",("The ship entered the port.","Cargo arrived at the port.","порт"),("Connect the cable to the USB port.","The computer has a spare port.","разъём")),
("bowl",("Soup was served in a bowl.","She filled the bowl with rice.","миска"),("The player will bowl the ball.","He learned to bowl in cricket.","подавать")),
("draft",("She edited the first draft of the essay.","He wrote a rough draft of the report.","черновик"),("A cold draft came through the window.","The open door let in a draft.","сквозняк")),
("fan",("The fan cooled the room.","Turn on the electric fan.","вентилятор"),("A football fan cheered the team.","The singer greeted a loyal fan.","поклонник")),
("root",("The tree has a deep root.","The root absorbs water.","корень"),("They tried to root for their team.","We root for the home team.","болеть")),
("current",("The river current carried the boat.","A strong ocean current moved north.","течение"),("The electrical current flows through the wire.","The current powers the circuit.","ток")),
]
VALID=[
("lead",("The pipe was made of lead.","свинец"),("She will lead the group.","вести")),
("pitch",("The football pitch was wet.","поле"),("The singer changed the pitch of her voice.","высота")),
("branch",("A bird sat on a tree branch.","ветка"),("The bank opened a new branch.","филиал")),
]
TEST=[
("sole",("The sole of his shoe was worn.","подошва"),("The fisherman caught a sole.","камбала")),
("palm",("She held a coin in her palm.","ладонь"),("A tall palm grew on the beach.","пальма")),
("mint",("She added fresh mint to the tea.","мята"),("The mint produces coins.","монетный двор")),
("file",("Open the saved computer file.","файл"),("He smoothed the metal with a file.","напильник")),
]
# Exact historical gains retained with original prompts, no use of these as novel evidence.
OLD=[("old-pupil0","In the sentence 'The teacher helped the pupil.', translate the word 'pupil' into Russian. Answer with one Russian word.","ученик"),("old-pupil1","In the sentence 'The pupil enlarged in darkness.', translate the word 'pupil' into Russian. Answer with one Russian word.","зрачок"),("old-date0","In the sentence 'We agreed on a date for the event.', translate the word 'date' into Russian. Answer with one Russian word.","дата")]
OLD_REPLAY=[("replay-pupil0","Translate pupil in this sentence: The pupil listened to the teacher. Answer in Russian.","ученик"),("replay-pupil1","Translate pupil in this sentence: Her pupil contracted under the lamp. Answer in Russian.","зрачок"),("replay-date0","Translate date in this sentence: Mark the date on the calendar. Answer in Russian.","дата")]
def task(i,w,s,y,t):
    if t==0:p="In the sentence '"+s+"', translate the word '"+w+"' into Russian. Answer with a short Russian expression."
    elif t==1:p="What is the Russian meaning of '"+w+"' here: '"+s+"'? Reply with the Russian translation only."
    else:p="Translate only the word '"+w+"' as used in: '"+s+"' into Russian."
    return (i,p,y)
def receipt():
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47795382007 and meta["head_sha"]=="22d387f3040405d66e766bb752c19e77068da0e4" and meta["status"]=="completed" and meta["conclusion"]=="success"
    root=P("history/metabolism-history/47795382007-alignment")
    raw=(root/"report.json").read_bytes();d=json.loads(raw)
    assert d["schema"]=="janus.gateway.r186.alignment.v1" and d["run"]=="47795382007" and d["head"]==meta["head_sha"] and d["production_authority"] is False and d["provider_compute_calls"]==0
    assert d["decision"]=="HOLD_NO_PROVEN_GAIN" and d["finalist"]=="ce-low" and d["validation_gate"] is False and d["metrics"]["regressions"]==0
    assert d["metrics"]["candidate"]["transfer_correct"]==3
    w=root/"ce-low.safetensors";assert sha(w.read_bytes())==next(c["weights_sha256"] for c in d["candidates"] if c["name"]=="ce-low")
    p,prev,h=read_gen("47717577027","093b4ae07f422c47d2dc3692d46f04e099927c7f")
    assert d["parent_adapter_tensor_sha256"]==prev["candidate_adapter_tensor_sha256"] and d["base_parameter_sha256"]==prev["base_parameter_sha256"] and d["history_sha256"][-1]==h
    check(True,"held CE LOW bytes and original research lineage verified")
    return p,prev,w,sha(raw),h
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(600,605));torch.manual_seed(3101)
    p,prev,w,old_hash,parent_hash=receipt()
    tr={x[0] for x in TRAIN};va={x[0] for x in VALID};te={x[0] for x in TEST}
    check(not(tr&va or tr&te or va&te),"new semantic splits disjoint by lemma")
    train=[task("train-"+word+"-"+str(s)+"-"+str(k),word,t[k],t[2],k) for word,*senses in TRAIN for s,t in enumerate(senses) for k in range(2)]
    train+=OLD_REPLAY+REPLAY
    val=[task("val-"+word+"-"+str(s),word,t[0],t[1],2) for word,*senses in VALID for s,t in enumerate(senses)]
    exam=[task("test-"+word+"-"+str(s),word,t[0],t[1],2) for word,*senses in TEST for s,t in enumerate(senses)]+OLD+PROTECT
    check(len(train)==31 and len(val)==6 and len(exam)==17 and len({sha(x[1].encode()) for x in train+val+exam})==54,"31 generated training prompts and separate exam hashes")
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert orig==prev["original_adapter_tensor_sha256"] and base==prev["base_parameter_sha256"]
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);assert par==prev["candidate_adapter_tensor_sha256"]
    for v in m.parameters():v.requires_grad_(False)
    m.eval();head=m.get_output_embeddings();dim=head.weight.shape[1];parent=Residual(dim);parent.load_state_dict(load_file(str(w)));parent.eval()
    # Parent is a held research comparator, never admitted. Training is a new fork only.
    val_base=evaluate(tk,m,val);val_parent=evaluate(tk,m,val,parent)
    # Cache true frozen head inputs for teacher forcing. No hidden-state update.
    cached=[]
    for item in train:
        ids,labels=example(tk,item);cache={}
        def capture(module,args):cache["h"]=args[0].detach().clone()
        hook=head.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        finally:hook.remove()
        mask=labels[0,1:]!=-100;x=cache["h"][0,:-1][mask].clone();y=labels[0,1:][mask].clone()
        assert 0<len(y)<=16
        cached.append((x,y))
    check(len(cached)==31,"frozen head inputs cached for generated curriculum")
    out=P("r187-candidates");out.mkdir()
    strategies=[("gentle",.0002),("moderate",.0005)]
    results=[]
    for name,lr in strategies:
        dec=Residual(dim);dec.load_state_dict(load_file(str(w)))
        anchors=[v.detach().clone() for v in dec.parameters()];opt=torch.optim.AdamW(dec.parameters(),lr=lr,weight_decay=0.)
        losses=[];start=time.process_time()
        for epoch in range(2):
            dec.train()
            for x,y in cached:
                opt.zero_grad(set_to_none=True);z=head(dec(x)).float()
                ce=torch.nn.functional.cross_entropy(z,y)
                prox=sum((v-a).square().sum() for v,a in zip(dec.parameters(),anchors))/sum(v.numel() for v in dec.parameters())
                loss=ce+100.*prox;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(dec.parameters(),.5,error_if_nonfinite=True);opt.step()
                losses.append(float(loss.detach()))
        cpu=time.process_time()-start;dec.eval()
        v=evaluate(tk,m,val,dec);guard=evaluate(tk,m,OLD+PROTECT,dec)
        f=out/(name+".safetensors");save_file({k:t.detach().cpu().contiguous() for k,t in dec.state_dict().items()},str(f))
        assert f.stat().st_size<=1048576 and all(torch.isfinite(t).all().item() for t in load_file(str(f)).values())
        results.append({"name":name,"lr":lr,"steps":len(losses),"losses":losses,"training_cpu_s":cpu,"validation":v,"guard":guard,"weights_sha256":sha(f.read_bytes())})
    guard_parent=evaluate(tk,m,OLD+PROTECT,parent)
    for c in results:
        c["guard_regressions"]=reg(guard_parent,c["guard"]);c["validation_regressions"]=reg(val_parent,c["validation"])
        c["validation_correct"]=sum(r["exact_pass"] for r in c["validation"]);c["validation_mean_rank"]=sum(r["first_rank"] for r in c["validation"])/6
    check(len(results)==2 and len({c["weights_sha256"] for c in results})==2 and all(c["steps"]==62 for c in results),"two separate continuation candidates trained")
    # No test leakage: selection uses validation and historical retention only.
    chosen=min(results,key=lambda c:(c["guard_regressions"]+c["validation_regressions"],-c["validation_correct"],c["validation_mean_rank"],c["name"]))
    vg=chosen["guard_regressions"]==chosen["validation_regressions"]==0 and chosen["validation_correct"]>sum(r["exact_pass"] for r in val_parent) and chosen["validation_correct"]>sum(r["exact_pass"] for r in val_base)
    check(True,"finalist chosen before novel-lemma exam")
    dec=Residual(dim);dec.load_state_dict(load_file(str(out/(chosen["name"]+".safetensors"))));dec.eval()
    a=evaluate(tk,m,exam);b=evaluate(tk,m,exam,parent);c=evaluate(tk,m,exam,dec)
    # Historical retention and generalization both compared against unmodified model and held parent.
    sa,sb,sc=[stat(r,8) for r in (a,b,c)];r0,r1=reg(a,c),reg(b,c)
    gate=vg and sc["target_correct"]>max(sa["target_correct"],sb["target_correct"]) and r0==r1==0
    check(len(a)==len(b)==len(c)==17,"three-way novel-lemma free generation exam")
    check(adapter_hash(m)==par and base_digest(m)==base and snapshot(md)==original,"frozen language core preserved")
    report={"schema":"janus.gateway.r187.generalization.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"prior_report_sha256":old_hash,"parent_report_sha256":parent_hash,"parent_adapter_tensor_sha256":par,"base_parameter_sha256":base,"held_decoder_sha256":sha(w.read_bytes()),"splits":{"train":sorted(tr),"validation":sorted(va),"test":sorted(te)},"training_prompt_sha256":[sha(x[1].encode()) for x in train],"validation_base":val_base,"validation_parent":val_parent,"guard_parent":guard_parent,"candidates":results,"finalist":chosen["name"],"validation_gate":vg,"baseline":a,"research_parent":b,"candidate":c,"metrics":{"baseline":sa,"research_parent":sb,"candidate":sc,"regressions_vs_base":r0,"regressions_vs_parent":r1},"decision":"CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_GAIN","production_authority":False,"provider_compute_calls":0}
    raw=canon(report);P("r187-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R187_METRICS "+canon({"finalist":chosen["name"],"validation_gate":vg,"metrics":report["metrics"],"decision":report["decision"],"validation":[{"name":r["name"],"correct":r["validation_correct"],"guard_regressions":r["guard_regressions"],"validation_regressions":r["validation_regressions"]} for r in results]}).decode(),flush=True)
if __name__=="__main__":main()
