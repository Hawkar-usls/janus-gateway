"""R1.8.5: conditional output-only residual decoder experiment.
Frozen G2, no native or production admission. Train only if matched diagnostic supports bottleneck."""
import json,math,os,resource,time,unicodedata
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file,save_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash,ids_for
from gateway_r179_plasticity import base_digest,snapshot,example
from gateway_r182_semantic import read_gen
from gateway_r183_representation import TRAIN
P=Path
LABELS={"bat":("летучая мышь","бита"),"seal":("тюлень","печать"),"crane":("журавль","кран"),"rock":("камень","рок")}
SYSTEM="Follow the user's instructions precisely. Answer briefly."
def norm(s):return unicodedata.normalize("NFC",s.strip().casefold())
def task(i,w,s,y):
    return (i,"In the sentence '"+s+"', translate the word '"+w+"' into Russian. Answer with a short Russian expression.",y)
REPLAY=[("replay-snow","Give the Russian translation of snow. Reply briefly.","снег"),("replay-door","Give the Russian translation of door. Reply briefly.","дверь"),("replay-math","What is 8 plus 9? Answer with only the number.","17"),("replay-format","Return exactly GREEN, nothing else.","green")]
PROTECT=[("protect-snow","Translate the English word snow into Russian. Answer with only the translated word.","снег"),("protect-door","Translate the English word door into Russian. Answer with only the translated word.","дверь"),("protect-math","What is 4 times 3? Answer with only the number.","12"),("protect-format","Return exactly the word BLUE. Do not add any other text.","blue"),("protect-math2","What is 17 minus 8? Answer with only the number.","9"),("protect-format2","Return exactly PURPLE. Nothing else.","purple")]
NOVEL=[task("novel-trunk-tree","trunk","The tree had a thick trunk.","ствол"),task("novel-trunk-elephant","trunk","The elephant raised its trunk.","хобот"),task("novel-bow-weapon","bow","The archer drew the bow.","лук"),task("novel-bow-gesture","bow","The actor took a bow after the performance.","поклон")]
def write(d):
    raw=canon(d);P("r185-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R185_METRICS "+canon({k:d.get(k) for k in ("diagnostic_gate","decision","metrics","training_cpu_s")}).decode(),flush=True)
def evaluate(tk,m,items):
    rows=[]
    for i,p,y in items:
        ids=ids_for(tk,p);t=time.process_time()
        with torch.inference_mode():
            seq=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=16,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
        tokens=seq[0,ids.shape[1]:].tolist()
        raw=tk.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        rows.append({"id":i,"prompt_sha256":sha(p.encode()),"expected":y,"raw":raw,"exact_pass":norm(raw)==norm(y),"tokens":len(tokens),"cpu_s":time.process_time()-t})
    return rows
class Residual(nn.Module):
    def __init__(self,d):
        super().__init__();self.a=nn.Linear(d,8,bias=False);self.b=nn.Linear(8,d,bias=False);nn.init.normal_(self.a.weight,std=.01);nn.init.zeros_(self.b.weight)
    def forward(self,x):return x+self.b(self.a(x.float())).to(x.dtype)
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(420,425));torch.manual_seed(3101)
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47719091126 and meta["head_sha"]=="3262a485f9d12b6e19933c9372e3b1e02d77795d" and meta["status"]=="completed" and meta["conclusion"]=="success"
    raw=P("history/metabolism-history/47719091126-decoding.json").read_bytes();d=json.loads(raw)
    assert d["schema"]=="janus.gateway.r184.decoding.v1" and d["run"]=="47719091126" and d["head"]==meta["head_sha"] and d["production_authority"] is False
    p,prev,h=read_gen("47717577027","093b4ae07f422c47d2dc3692d46f04e099927c7f")
    assert d["parent_report_sha256"]==h and d["parent_adapter_tensor_sha256"]==prev["candidate_adapter_tensor_sha256"]
    check(True,"completed matched diagnostic and research parent lineage verified")
    z=d["metrics"];assert z["contexts"]==16
    gate=z["similarity_correct"]>=24 and min(z["forced_mean_correct"],z["forced_sum_correct"])>=z["free_correct"]+3
    report={"schema":"janus.gateway.r185.expression.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"diagnostic_sha256":sha(raw),"parent_report_sha256":h,"parent_adapter_tensor_sha256":prev["candidate_adapter_tensor_sha256"],"diagnostic_metrics":z,"diagnostic_gate":gate,"gate_rule":"similarity >=24/32 and both forced scores >= free+3/16; predeclared research heuristic","production_authority":False,"provider_compute_calls":0}
    if not gate:
        report["decision"]="HOLD_DIAGNOSTIC_GATE";check(True,"insufficient diagnostic support prevents training");write(report);return
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert orig==prev["original_adapter_tensor_sha256"] and base==prev["base_parameter_sha256"]
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);assert par==prev["candidate_adapter_tensor_sha256"]
    for param in m.parameters():param.requires_grad_(False)
    m.eval();head=m.get_output_embeddings();dim=head.weight.shape[1];decoder=Residual(dim);assert all(not x.requires_grad for x in m.parameters())
    train=[];held=[]
    for lemma,a,b in TRAIN:
        for sense,ctx in enumerate((a,b)):
            label=LABELS[lemma][sense]
            train.append(task("train-"+lemma+str(sense),lemma,ctx[0],label))
            held.append(task("held-"+lemma+str(sense),lemma,ctx[2],label))
    train+=REPLAY;exam=held+NOVEL+PROTECT
    check(len(train)==12 and len(exam)==18 and len({sha(x[1].encode()) for x in train+exam})==30,"training and evaluation exact prompts disjoint")
    baseline=evaluate(tk,m,exam)
    # Capture actual unmodified output-head inputs at teacher-forced answer positions.
    cached=[]
    for item in train:
        ids,labels=example(tk,item);capture={}
        def get(module,args):capture["h"]=args[0].detach().clone()
        handle=head.register_forward_pre_hook(get)
        try:
            with torch.no_grad():m(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,return_dict=True)
        finally:handle.remove()
        mask=labels[0,1:]!=-100
        x=capture["h"][0,:-1][mask].detach().clone();y=labels[0,1:][mask].clone()
        assert 0<len(y)<=16 and x.shape==(len(y),dim)
        cached.append((x,y))
    check(len(cached)==12,"frozen head input tensors captured for teacher-forced targets")
    opt=torch.optim.AdamW(decoder.parameters(),lr=.0005,weight_decay=0.)
    losses=[];start=time.process_time()
    decoder.train()
    for epoch in range(2):
        for x,y in cached:
            opt.zero_grad(set_to_none=True);z=head(decoder(x)).float()
            loss=torch.nn.functional.cross_entropy(z,y);assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(decoder.parameters(),1.,error_if_nonfinite=True);opt.step()
            losses.append(float(loss.detach()))
    cpu=time.process_time()-start;decoder.eval()
    check(len(losses)==24 and any(torch.count_nonzero(v).item()>0 for v in decoder.b.parameters()),"24 actual output-only gradient updates")
    def patch(module,args):return (decoder(args[0]),)+args[1:]
    handle=head.register_forward_pre_hook(patch)
    try:after=evaluate(tk,m,exam)
    finally:handle.remove()
    check(len(baseline)==len(after)==18,"free generation with no supplied answer options measured")
    check(adapter_hash(m)==par and base_digest(m)==base and snapshot(md)==original,"original G2 base and adapter bytes unchanged")
    def metrics(rows):return {"transfer_correct":sum(r["exact_pass"] for r in rows[:8]),"novel_correct":sum(r["exact_pass"] for r in rows[8:12]),"protected_correct":sum(r["exact_pass"] for r in rows[12:]),"tokens":sum(r["tokens"] for r in rows),"cpu_s":sum(r["cpu_s"] for r in rows)}
    a,b=metrics(baseline),metrics(after);reg=sum(x["exact_pass"] and not y["exact_pass"] for x,y in zip(baseline,after))
    ok=b["transfer_correct"]>a["transfer_correct"] and b["novel_correct"]>=a["novel_correct"] and reg==0
    weights=P("r185-decoder.safetensors");save_file({k:v.detach().cpu().contiguous() for k,v in decoder.state_dict().items()},str(weights))
    assert weights.stat().st_size<=1024*1024 and all(torch.isfinite(v).all().item() for v in load_file(str(weights)).values())
    check(True,"isolated residual decoder bytes serialized")
    report.update({"decision":"CANDIDATE_REVIEW" if ok else "HOLD_NO_PROVEN_GAIN","metrics":{"baseline":a,"candidate":b,"regressions":reg},"baseline":baseline,"candidate":after,"training_cpu_s":cpu,"losses":losses,"rank":8,"hidden_size":dim,"trainable_parameters":sum(v.numel() for v in decoder.parameters()),"decoder_sha256":sha(weights.read_bytes()),"base_parameter_sha256":base})
    write(report)
if __name__=="__main__":main()
