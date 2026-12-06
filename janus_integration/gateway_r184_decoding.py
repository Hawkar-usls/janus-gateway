"""R1.8.4: matched-context decoding diagnostic and controlled activation intervention.
Frozen G2; externally supplied answer alternatives; no production admission."""
import json,math,os,resource,time,unicodedata
from pathlib import Path
import torch
from safetensors.torch import load_file
from peft.utils import set_peft_model_state_dict
from gateway_r176_calibration import canon,sha,check,load,adapter_hash,ids_for
from gateway_r179_plasticity import base_digest,snapshot
from gateway_r182_semantic import read_gen
from gateway_r183_representation import TEST
P=Path
LABELS={"pupil":("ученик","зрачок"),"date":("дата","финик"),"jam":("варенье","затор"),"mole":("крот","родинка")}
SYSTEM="Follow the user's instructions precisely. Answer briefly."
def norm(x):return unicodedata.normalize("NFC",x.strip().casefold())
def prompt(lemma,s):return "In the sentence '"+s+"', translate the word '"+lemma+"' into Russian. Answer with one Russian word."
def continuation(tk,p,label,ids):
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":p},{"role":"assistant","content":label}]
    full=tk.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
    pre=ids[0].tolist()
    assert full[:len(pre)]==pre
    # Score just the answer text; exclude end-of-message and trailing newline.
    tail=full[len(pre):]
    for i in range(1,len(tail)+1):
        if norm(tk.decode(tail[:i],skip_special_tokens=False,clean_up_tokenization_spaces=False))==norm(label):
            return tail[:i]
    raise ValueError("label tokenization")
def forward(m,ids,hook=None):
    with torch.inference_mode():
        out=m(input_ids=ids,attention_mask=torch.ones_like(ids),output_hidden_states=hook is None,use_cache=False,return_dict=True)
        logits=out.logits[0,-1].float().cpu()
        if hook is None:
            hidden=out.hidden_states[-1][0,-1].float().cpu().clone()
            return logits,torch.nn.functional.normalize(hidden,dim=0)
        return logits
def score(m,ids,tail):
    x=torch.cat([ids,torch.tensor([tail],dtype=torch.long)],dim=1)
    with torch.inference_mode():
        o=m(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,return_dict=True)
        z=o.logits[0,ids.shape[1]-1:ids.shape[1]-1+len(tail)].float().log_softmax(-1)
        v=z.gather(1,torch.tensor(tail).unsqueeze(1)).squeeze(1)
        return {"sum":float(v.sum()),"mean":float(v.mean()),"tokens":len(tail)}
def logmargin(z,first,sense):return float(z[first[sense]]-z[first[1-sense]])
def main():
    resource.setrlimit(resource.RLIMIT_CPU,(420,425));torch.manual_seed(3101)
    meta=json.loads(P("prior.json").read_text());assert meta["id"]==47717890634 and meta["head_sha"]=="0d92d716466753b14872ed5d2039f29babfe817e" and meta["conclusion"]=="success"
    hist=P("history/metabolism-history/47717890634-representation.json").read_bytes();rep=json.loads(hist)
    p,d,h=read_gen("47717577027","093b4ae07f422c47d2dc3692d46f04e099927c7f")
    assert rep["lineage"]["parent_run"]==d["run"] and rep["lineage"]["parent_report_sha256"]==h
    assert d["decision"]=="CANDIDATE_REVIEW" and rep["decision"]=="HOLD_NO_PROVEN_REPRESENTATION_GAIN"
    check(True,"prior semantic and representation receipts bound")
    md,tk,m=load();original=snapshot(md);orig=adapter_hash(m);base=base_digest(m)
    assert orig==d["original_adapter_tensor_sha256"] and base==d["base_parameter_sha256"]
    set_peft_model_state_dict(m,load_file(str(p/"adapter_model.safetensors")),adapter_name="default")
    par=adapter_hash(m);check(par==d["candidate_adapter_tensor_sha256"],"research parent adapter restored exactly")
    m.eval();blocks=m.get_base_model().model.layers;assert len(blocks)==24
    block=blocks[15];rows=[];start=time.process_time()
    for lemma,a,b in TEST:
        labels=LABELS[lemma];contexts=a[:2]+b[:2];local=[]
        for j,s in enumerate(contexts):
            sense=j//2;pr=prompt(lemma,s);ids=ids_for(tk,pr)
            tails=[continuation(tk,pr,l,ids) for l in labels];first=[t[0] for t in tails]
            assert first[0]!=first[1]
            cache={}
            def capture(module,inputs,output):
                x=output[0] if isinstance(output,tuple) else output
                cache["h"]=x[0,-1].detach().clone()
            handle=block.register_forward_hook(capture)
            try:z,v=forward(m,ids)
            finally:handle.remove()
            assert "h" in cache and torch.isfinite(cache["h"]).all()
            with torch.inference_mode():
                seq=m.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=16,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
            raw=tk.decode(seq[0,ids.shape[1]:],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            scores=[score(m,ids,t) for t in tails]
            local.append({"id":lemma+"-"+str(j),"sense":sense,"prompt_sha256":sha(pr.encode()),"activation_sha256":sha(cache["h"].cpu().contiguous().numpy().tobytes()),"raw":raw,"labels":list(labels),"free_correct":norm(raw)==norm(labels[sense]),"scores":scores,"forced_mean_correct":scores[sense]["mean"]>scores[1-sense]["mean"],"forced_sum_correct":scores[sense]["sum"]>scores[1-sense]["sum"],"base_margin":logmargin(z,first,sense),"ids":ids,"first":first,"h":cache["h"],"v":v})
        for j,r in enumerate(local):
            sense=r["sense"];same=j^1;opp=j^2
            # Donors use same lemma and prompt structure. Replace one position at block 16.
            margins={}
            for name,k in (("sham",j),("same",same),("opposite",opp)):
                donor=local[k]["h"]
                def patch(module,inputs,output):
                    x=output[0] if isinstance(output,tuple) else output
                    y=x.clone();y[0,-1]=donor.to(y)
                    return (y,)+output[1:] if isinstance(output,tuple) else y
                handle=block.register_forward_hook(patch)
                try:z=forward(m,r["ids"],hook=True)
                finally:handle.remove()
                margins[name]=logmargin(z,r["first"],sense)
            assert abs(margins["sham"]-r["base_margin"])<0.001
            sim_same=float(r["v"]@local[same]["v"])
            sim_other=[float(r["v"]@q["v"]) for q in local if q["sense"]!=sense]
            rows.append({k:v for k,v in r.items() if k not in ("ids","first","h","v")}|{"same_similarity":sim_same,"opposite_similarity":sim_other,"patch_margins":margins})
        print("R184_LEMMA "+lemma,flush=True)
    check(len(rows)==16 and len({r["prompt_sha256"] for r in rows})==16,"same 16 contexts used for free generation forced scores and activations")
    check(all(abs(r["patch_margins"]["sham"]-r["base_margin"])<.001 for r in rows),"sham activation substitution preserves first-token margin")
    check(all(math.isfinite(x) for r in rows for x in [r["base_margin"],r["same_similarity"],*r["opposite_similarity"],*r["patch_margins"].values(),*[s[k] for s in r["scores"] for k in ("sum","mean")]]),"all measured scores and intervention margins finite")
    per=[]
    for lemma in LABELS:
        rr=[r for r in rows if r["id"].startswith(lemma+"-")]
        per.append({"lemma":lemma,"contexts":len(rr),"free_correct":sum(r["free_correct"] for r in rr),"forced_mean_correct":sum(r["forced_mean_correct"] for r in rr),"forced_sum_correct":sum(r["forced_sum_correct"] for r in rr),"similarity_correct":sum(r["same_similarity"]>s for r in rr for s in r["opposite_similarity"]),"opposite_lower_than_same":sum(r["patch_margins"]["opposite"]<r["patch_margins"]["same"] for r in rr),"opposite_flip":sum(r["base_margin"]>0 and r["patch_margins"]["opposite"]<0 for r in rr)})
    metrics={k:sum(r[k] for r in per) for k in ("contexts","free_correct","forced_mean_correct","forced_sum_correct","similarity_correct","opposite_lower_than_same","opposite_flip")}
    check(adapter_hash(m)==par and base_digest(m)==base and snapshot(md)==original,"all model parameter bytes and original files unchanged")
    report={"schema":"janus.gateway.r184.decoding.v1","run":os.environ["GITHUB_RUN_ID"],"head":os.environ["GITHUB_SHA"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"parent_run":d["run"],"parent_report_sha256":h,"representation_sha256":sha(hist),"parent_adapter_tensor_sha256":par,"base_parameter_sha256":base,"layer_intervention":16,"scope":"four previously studied lemmas, sixteen contexts; exact curated labels, forced two-choice scoring, single-position activation substitution; no new trained decoder","rows":rows,"per_lemma":per,"metrics":metrics,"cpu_s":time.process_time()-start,"decision":"DIAGNOSTIC_ONLY","provider_compute_calls":0,"production_authority":False}
    raw=canon(report);P("r184-report.json").write_bytes(raw)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("report_sha="+sha(raw)+"\n")
    print("R184_METRICS "+canon({"metrics":metrics,"per_lemma":per,"cpu_s":report["cpu_s"]}).decode(),flush=True)
if __name__=="__main__":main()
