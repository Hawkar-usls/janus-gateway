"""R1.8.3: frozen G2 internal activations, learned contrast readout, lemma-held-out exam.
No language weight update, no native routing or production admission."""
import json,math,os,re,resource,statistics,time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash
from gateway_r179_plasticity import base_digest,snapshot
from gateway_r182_semantic import read_gen
P=Path
# Two distinct senses, three contexts each. Train/test split is by lemma.
DATA=[
("bat",["A bat flew out of the cave.","The bat hunted insects at dusk.","A nocturnal bat hung from a tree."],["He swung the bat at the ball.","The player held a wooden bat.","A cricket bat lay on the field."]),
("seal",["A seal swam in the ocean.","The seal rested on the ice.","A marine seal caught a fish."],["The wax seal closed the letter.","A rubber seal stopped the leak.","The official seal marked the document."]),
("crane",["The crane stood in shallow water.","A crane spread its wings.","The long-legged crane hunted insects."],["The crane lifted a steel beam.","A tower crane moved the cargo.","Workers operated the construction crane."]),
("rock",["A rock rolled down the hill.","The climber touched the rock.","A piece of rock lay in the sand."],["The band played rock music.","She listened to rock on the radio.","The guitar solo was classic rock."]),
("pupil",["The pupil studied for the exam.","A pupil raised her hand in class.","The teacher helped the pupil."],["The pupil narrowed in bright light.","The doctor examined the pupil.","The pupil enlarged in darkness."]),
("date",["The date is printed on the calendar.","Check the date of the meeting.","We agreed on a date for the event."],["She ate a sweet date.","The date grew on a palm tree.","He added a dried date to the dessert."]),
("jam",["Spread jam on the toast.","The strawberry jam tasted sweet.","She filled a jar with jam."],["A traffic jam blocked the highway.","The jam delayed the buses.","Cars crawled through the morning jam."]),
("mole",["A mole dug under the garden.","The mole lived in a tunnel.","A small mole emerged from the soil."],["The mole on her skin was dark.","A doctor examined the mole.","He noticed a new mole on his arm."]),
]
TRAIN=DATA[:4];TEST=DATA[4:]
def choose_parent():
    meta=json.loads(P("prior.json").read_text())
    assert meta["id"]==47717577027 and meta["head_sha"]=="093b4ae07f422c47d2dc3692d46f04e099927c7f" and meta["status"]=="completed"
    p,d,h=read_gen("47716142166","7adfc4a83c5004affdea9da4ca7ed78d211f47cd");assert d["decision"]=="CANDIDATE_REVIEW"
    lineage={"parent_run":d["run"],"parent_report_sha256":h,"r182_conclusion":meta["conclusion"],"r182_report_sha256":None}
    if meta["conclusion"]=="success":
        q,e,j=read_gen("47717577027",meta["head_sha"]);lineage["r182_report_sha256"]=j
        a,b=e["baseline"],e["candidate"];assert len(a)==len(b)==18
        reg=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(a,b))
        gain=sum(r["exact_pass"] for r in b[:8])-sum(r["exact_pass"] for r in a[:8])
        assert e["original_adapter_tensor_sha256"]==d["original_adapter_tensor_sha256"] and e["base_parameter_sha256"]==d["base_parameter_sha256"]
        if e["decision"]=="CANDIDATE_REVIEW" and gain>0 and reg==0:
            p,d=q,e;lineage.update(parent_run=d["run"],parent_report_sha256=j)
    check(True,"terminal prior outcome and selected archived parent verified")
    return p,d,lineage
def lexical(a,b):
    x=set(re.findall("[a-z]+",a.lower()));y=set(re.findall("[a-z]+",b.lower()))
    return len(x&y)/max(1,len(x|y))
def extract(tk,m):
    m.eval();results=[];layers=None
    with torch.inference_mode():
        for lemma,a,b in DATA:
            contexts=a+b;vectors=[];hashes=[]
            for sentence in contexts:
                prompt="Sentence: "+sentence+"\nWord: "+lemma+"\nMeaning:"
                ids=tk(prompt,return_tensors="pt",add_special_tokens=False)
                assert ids["input_ids"].shape[1]<=128
                out=m(**ids,output_hidden_states=True,use_cache=False,return_dict=True)
                hs=out.hidden_states;n=len(hs)-1;chosen=[n//3,2*n//3,n]
                assert len(set(chosen))==3 and min(chosen)>0
                if layers is None:layers=chosen
                assert chosen==layers
                v=torch.stack([hs[i][0,-1].float().cpu() for i in layers])
                assert torch.isfinite(v).all() and torch.all(v.norm(dim=1)>0)
                v=torch.nn.functional.normalize(v,dim=1)
                vectors.append(v.numpy());hashes.append(sha(v.numpy().tobytes()))
                del out,hs
            arr=np.stack(vectors,axis=1)
            grams=np.clip(arr@arr.transpose(0,2,1),-1.,1.)
            assert grams.shape==(3,6,6) and np.isfinite(grams).all()
            results.append({"lemma":lemma,"contexts_sha256":[sha(c.encode()) for c in contexts],"activation_sha256":hashes,"grams":grams.tolist(),"lexical":[[lexical(x,y) for y in contexts] for x in contexts]})
    return layers,results
def features(records):
    rows=[]
    for r in records:
        g=np.array(r["grams"]);l=np.array(r["lexical"])
        for a in range(6):
            same=[i for i in range(6) if i!=a and i//3==a//3]
            other=[i for i in range(6) if i//3!=a//3]
            for p in same:
                for n in other:
                    delta=g[:,a,p]-g[:,a,n]
                    rows.append((r["lemma"],delta,float(l[a,p]-l[a,n])))
    return rows
def fit(rows,shuffled=False):
    # Balanced pair order: signed difference and its negative; fixed ridge penalty.
    x=np.array([r[1] for r in rows]);y=np.ones(len(rows))
    if shuffled:
        rng=np.random.default_rng(183);y=np.array([1.]* (len(rows)//2)+[-1.]*(len(rows)-len(rows)//2));rng.shuffle(y)
    return np.linalg.solve(2*x.T@x+np.eye(3)*0.001,2*x.T@y)
def acc(v):return float(np.mean(np.where(v>1e-8,1.,np.where(v< -1e-8,0.,.5))))
def measure(records):
    train=features(records[:4]);test=features(records[4:]);w=fit(train);null=fit(train,True)
    # No layer selection using test. Record per-layer and per-lemma diagnostics.
    out=[]
    for lemma in [x[0] for x in TEST]:
        rows=[r for r in test if r[0]==lemma];x=np.array([r[1] for r in rows]);l=np.array([r[2] for r in rows])
        out.append({"lemma":lemma,"triplets":len(rows),"readout_accuracy":acc(x@w),"shuffled_accuracy":acc(x@null),"lexical_accuracy":acc(l),"layer_accuracy":[acc(x[:,i]) for i in range(3)],"layer_mean_margin":x.mean(axis=0).tolist()})
    return {"train_triplets":len(train),"test_triplets":len(test),"readout":w.tolist(),"shuffled_readout":null.tolist(),"per_lemma":out,"readout_accuracy":statistics.mean(r["readout_accuracy"] for r in out),"shuffled_accuracy":statistics.mean(r["shuffled_accuracy"] for r in out),"lexical_accuracy":statistics.mean(r["lexical_accuracy"] for r in out),"last_layer_accuracy":statistics.mean(r["layer_accuracy"][-1] for r in out)}
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(240,245));torch.manual_seed(3101)
    p,prev,lineage=choose_parent()
    check(not {x[0] for x in TRAIN}&{x[0] for x in TEST} and len({s for _,a,b in DATA for s in a+b})==48,"lemma-held-out split and unique contexts")
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert prev["original_adapter_tensor_sha256"]==orig and prev["base_parameter_sha256"]==base
    t=time.process_time();layers,raw=extract(tk,m);m0=measure(raw)
    check(len(raw)==8 and m0["train_triplets"]==m0["test_triplets"]==144,"original G2 activations and 288 contrast comparisons")
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);check(par==prev["candidate_adapter_tensor_sha256"],"archived research adapter loaded exactly")
    ll,rep=extract(tk,m);m1=measure(rep);assert ll==layers
    check(len(rep)==8 and m1["train_triplets"]==m1["test_triplets"]==144,"research parent activations measured at same layers and contexts")
    check(all(a["contexts_sha256"]==b["contexts_sha256"] for a,b in zip(raw,rep)),"paired representation evidence bound to identical inputs")
    check(all(math.isfinite(x) for z in (m0,m1) for x in z["readout"]+z["shuffled_readout"]),"learned readout and shuffled-label control finite")
    check(adapter_hash(m)==par and base_digest(m)==base and snapshot(md)==original,"no language parameter or original file changed")
    gate=m1["readout_accuracy"]>max(m1["lexical_accuracy"],m1["shuffled_accuracy"],.5) and m1["readout_accuracy"]>m0["readout_accuracy"]
    d={"schema":"janus.gateway.r183.representation.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"lineage":lineage,"original_adapter_tensor_sha256":orig,"parent_adapter_tensor_sha256":par,"base_parameter_sha256":base,"layers":layers,"pooling":"normalized final token hidden state at each fixed layer","train_lemmas":[x[0] for x in TRAIN],"test_lemmas":[x[0] for x in TEST],"original":{"grams":raw,"metrics":m0},"research_parent":{"grams":rep,"metrics":m1},"cpu_s":time.process_time()-t,"decision":"REPRESENTATION_CANDIDATE_REVIEW" if gate else "HOLD_NO_PROVEN_REPRESENTATION_GAIN","production_authority":False,"provider_compute_calls":0}
    check(True,"negative and positive outcomes recorded without weight promotion")
    raw=canon(d);P("r183-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R183_METRICS "+canon({"layers":layers,"original":m0,"research_parent":m1,"decision":d["decision"],"cpu_s":d["cpu_s"]}).decode(),flush=True)
if __name__=="__main__":main()
