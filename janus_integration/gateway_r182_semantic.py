"""R1.8.2: contextual word-sense discrimination and paraphrase transfer.
Curated oracle, finite CPU experiment, no independent scientific or production admission."""
import json,math,os,resource,time,unicodedata
from pathlib import Path
import torch
from safetensors.torch import load_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,execute,load,adapter_hash
from gateway_r179_plasticity import base_digest,snapshot,example
P=Path
# Each sense has a diagnostic context, an alternative training context and a held-out paraphrase.
# Labels are explicit curated acceptable translations; no model-generated truth.
SENSES=[
("bank-money","bank","She deposited money at the bank.","The bank approved a loan.","He opened an account at the bank.",("банк",)),
("bank-river","bank","They sat on the bank of the river.","The boat reached the bank of the stream.","Grass grew on the bank beside the water.",("берег",)),
("mouse-animal","mouse","The mouse ate cheese.","A mouse hid from the cat.","The tiny mouse ran into its hole.",("мышь",)),
("mouse-device","mouse","Click the icon with the computer mouse.","The wireless mouse needs a battery.","Move the cursor using the mouse.",("мышь","мышка")),
("light-illumination","light","Turn on the light in the dark room.","The lamp gives bright light.","Sunlight filled the room with light.",("свет",)),
("light-weight","light","The empty bag is light, not heavy.","This feather is light in weight.","The light suitcase is easy to carry.",("лёгкий","легкий","лёгкая","легкая")),
("match-game","match","The football match ended in a draw.","The teams played a tennis match.","Fans watched the final match.",("матч","игра")),
("match-fire","match","She struck a match to light a candle.","He lit the stove with a match.","A burning match fell to the ground.",("спичка",)),
]
NOVEL=[
("spring-season","spring","Flowers bloom in spring.",("весна","весной")),
("spring-coil","spring","A metal spring inside the mechanism compressed.",("пружина",)),
("bark-tree","bark","The tree has thick bark.",("кора",)),
("bark-dog","bark","The loud bark of the dog woke us.",("лай",)),
]
PROTECT=[("snow","Translate the English word snow into Russian. Answer with only the translated word.","снег"),("door","Translate the English word door into Russian. Answer with only the translated word.","дверь"),("math","What is 4 times 3? Answer with only the number.","12"),("format","Return exactly the word BLUE. Do not add any other text.","blue"),("math2","What is 17 minus 8? Answer with only the number.","9"),("format2","Return exactly PURPLE. Nothing else.","purple")]
def item(ident,w,s,labels,variant):
    templates=("In the sentence '{}', translate the word '{}' into Russian. Answer with one Russian word.","Choose the Russian meaning of '{}' in this context: '{}'. Reply with one Russian word.")
    prompt=templates[variant].format(s,w) if variant==0 else templates[variant].format(w,s)
    return (ident,prompt,labels[0]),labels
def norm(s):return unicodedata.normalize("NFC",s.strip().casefold())
def script(s):
    letters=[c for c in s if c.isalpha()]
    return bool(letters) and all("CYRILLIC" in unicodedata.name(c,"") for c in letters) and all(c.isalpha() for c in s.strip())
def evaluate(tk,m,items):
    m.eval();out=[]
    for t,labels in items:
        r=execute(tk,m,t,16);r["accepted_labels"]=list(labels);r["exact_pass"]=norm(r["raw_text"]) in {norm(a) for a in labels};r["cyrillic_only"]=script(r["raw_text"]);out.append(r)
    return out
def read_gen(run,head):
    p=P("history/metabolism-history")/(run+"-candidate")
    raw=(p/"report.json").read_bytes();assert len(raw)<131072
    d=json.loads(raw);assert d["run"]==run and d["head"]==head and d["production_authority"] is False and d["provider_compute_calls"]==0
    assert sha((p/"adapter_model.safetensors").read_bytes())==d["candidate_weights_sha256"]
    assert sha((p/"adapter_config.json").read_bytes())==d["candidate_config_sha256"]
    return p,d,sha(raw)
def parent():
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47717327748 and meta["head_sha"]=="eac81d0643e77e1953194d7b49da6ccfa5566cbd" and meta["status"]=="completed"
    p,d,h=read_gen("47716142166","7adfc4a83c5004affdea9da4ca7ed78d211f47cd");assert d["decision"]=="CANDIDATE_REVIEW"
    lineage={"parent_run":d["run"],"parent_report_sha256":h,"r181_conclusion":meta["conclusion"],"r181_report_sha256":None}
    if meta["conclusion"]=="success":
        q,e,j=read_gen("47717327748",meta["head_sha"])
        assert e["parent_adapter_tensor_sha256"]==d["candidate_adapter_tensor_sha256"]
        assert e["base_parameter_sha256"]==d["base_parameter_sha256"]
        lineage["r181_report_sha256"]=j
        assert len(e["baseline"])==len(e["candidate"])==12
        reg=sum(a["exact_pass"] and not b["exact_pass"] for a,b in zip(e["baseline"],e["candidate"]))
        gain=sum(r["exact_pass"] for r in e["candidate"][:6])-sum(r["exact_pass"] for r in e["baseline"][:6])
        if e["decision"]=="CANDIDATE_REVIEW" and gain>0 and reg==0:
            p,d=q,e;lineage.update(parent_run=d["run"],parent_report_sha256=j)
    check(True,"prior terminal outcome and archived parent bytes verified")
    return p,d,lineage
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(420,425));torch.manual_seed(3101)
    p,prev,lineage=parent();md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert prev["original_adapter_tensor_sha256"]==orig and prev["base_parameter_sha256"]==base
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);check(par==prev["candidate_adapter_tensor_sha256"],"research parent tensor lineage verified")
    probes=[item("probe-"+i,w,a,l,0) for i,w,a,b,c,l in SENSES]
    train=[item("train-"+i,w,b,l,1) for i,w,a,b,c,l in SENSES]
    transfer=[item("transfer-"+i,w,c,l,1) for i,w,a,b,c,l in SENSES]
    novel=[item("novel-"+i,w,c,l,1) for i,w,c,l in NOVEL]
    protect=[(t,(t[2],)) for t in PROTECT];exam=transfer+novel+protect
    allitems=probes+train+exam
    check(len({sha(t[1].encode()) for t,l in allitems})==len(allitems),"probe training and exam exact prompts disjoint")
    obs=evaluate(tk,m,probes);before=evaluate(tk,m,exam)
    bad=[i for i,r in enumerate(obs) if not r["exact_pass"]][:4]
    # Preserve correctly answered senses using different training contexts.
    good=[i for i,r in enumerate(obs) if r["exact_pass"]][:2]
    selected=[train[i][0] for i in bad+good] if bad else []
    check(len(selected)<=6 and all(not obs[i]["exact_pass"] for i in bad),"actual failures select contextual curriculum")
    params=[]
    for n,v in m.named_parameters():
        allowed=".lora_A." in n or ".lora_B." in n;v.requires_grad_(allowed)
        if allowed:params.append(v)
    anchors=[v.detach().clone() for v in params];opt=torch.optim.AdamW(params,lr=.00005,weight_decay=0.)
    losses=[];t=time.process_time();m.train()
    for row in selected:
        ids,labels=example(tk,row);opt.zero_grad(set_to_none=True)
        ce=m(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False).loss
        prox=sum((v-a).square().sum() for v,a in zip(params,anchors))/sum(v.numel() for v in params)
        loss=ce+100.*prox;assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True);opt.step()
        losses.append(float(loss.detach()))
    cpu=time.process_time()-t;opt.zero_grad(set_to_none=True);m.eval()
    child=adapter_hash(m);check(len(losses)==len(selected) and (child!=par if selected else child==par),"bounded training or explicit no-change outcome")
    check(base_digest(m)==base and snapshot(md)==original,"frozen base and original adapter files preserved")
    after=evaluate(tk,m,exam)
    def metrics(rows):
        # Only distinct-sense pairs count toward contextual contrast; mouse has same Russian label.
        pairs=[(0,1),(4,5),(6,7),(8,9),(10,11)]
        return {"transfer_correct":sum(r["exact_pass"] for r in rows[:8]),"novel_correct":sum(r["exact_pass"] for r in rows[8:12]),"protected_correct":sum(r["exact_pass"] for r in rows[12:]),"cyrillic_only":sum(r["cyrillic_only"] for r in rows[:12]),"contrast_pairs_correct":sum(rows[i]["exact_pass"] and rows[j]["exact_pass"] for i,j in pairs),"cpu_s":sum(r["cpu_s"] for r in rows),"tokens":sum(r["generated_tokens"] for r in rows)}
    a,b=metrics(before),metrics(after)
    reg=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(before,after))
    gate=bool(selected) and b["transfer_correct"]>a["transfer_correct"] and b["novel_correct"]>=a["novel_correct"] and b["contrast_pairs_correct"]>=a["contrast_pairs_correct"] and reg==0
    check(len(before)==len(after)==18 and all(math.isfinite(x["cpu_s"]) for x in (a,b)),"paired transfer novel-sense script and retention outcomes measured")
    out=P("r182-candidate");m.save_pretrained(out,safe_serialization=True)
    w=out/"adapter_model.safetensors";c=out/"adapter_config.json";assert 0<w.stat().st_size<=5*1024*1024 and 0<c.stat().st_size<=65536
    tensors=load_file(str(w));assert tensors and all(torch.isfinite(v).all().item() for v in tensors.values())
    check(True,"candidate weights serialized and finite")
    report={"schema":"janus.gateway.r182.semantic.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"lineage":lineage,"original_adapter_tensor_sha256":orig,"parent_adapter_tensor_sha256":par,"candidate_adapter_tensor_sha256":child,"base_parameter_sha256":base,"candidate_weights_sha256":sha(w.read_bytes()),"candidate_config_sha256":sha(c.read_bytes()),"probes":obs,"selected_ids":[x[0] for x in selected],"losses":losses,"training_cpu_s":cpu,"baseline":before,"candidate":after,"metrics":{"baseline":a,"candidate":b,"regressions":reg},"decision":"CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_GAIN","provider_compute_calls":0,"production_authority":False}
    raw=canon(report);P("r182-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R182_METRICS "+canon({"lineage":lineage,"steps":len(losses),"metrics":report["metrics"],"decision":report["decision"]}).decode(),flush=True)
if __name__=="__main__":main()
