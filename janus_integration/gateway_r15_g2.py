"""Actual frozen ESSENCE G2 text through a localhost Janus DataChannel.
EchoTest is a transport loopback, not a second independent peer or production route.
"""
import asyncio, hashlib, json, os, subprocess, time, uuid
from pathlib import Path
import aiohttp
import torch
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription
from peft import PeftModel
from peft.utils import get_peft_model_state_dict
from tools import essence_v46_oracle_descendant as base
from tools import essence_v48_recurrent_state as lineage

CODE="f40ae61237e1f97d73bd664dee13547f3361e2e6"
STATE="890a69e7b9abd8fd0886515490b4f237ada05dcf"
CORE="http://127.0.0.1:8088/janus"
ADMIN="http://127.0.0.1:7088/admin"
ECHO="Janus EchoTest here! You wrote: "
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(x): return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()
def check(ok,label):
    if not ok: raise AssertionError(label)
    print("PASS "+label,flush=True)
def head(path):
    return subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
def adapter_hash(model):
    h=hashlib.sha256()
    for k,t in sorted(get_peft_model_state_dict(model).items()):
        h.update(k.encode());h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def load():
    check(head("brain")==CODE and head("original-model")==STATE,"pinned original G2 code and model")
    md=Path("original-model/models/gen0002")
    lineage.check_model(md,lineage.GEN2_SHA,lineage.GEN2_LINEAGE)
    tk,b=base.tokenizer_and_base({})
    model=PeftModel.from_pretrained(b,str(md),is_trainable=False).to("cpu").eval()
    torch.manual_seed(3101);torch.set_num_threads(4);model.config.use_cache=True
    return md,tk,model
def generate(tk,model,prompt):
    ids=tk.apply_chat_template([{"role":"system","content":"Reply briefly in the user's language. You are JANUS ESSENCE G2, a research language model. Do not claim unverified abilities."},{"role":"user","content":prompt}],tokenize=True,add_generation_prompt=True,return_tensors="pt")
    assert ids.shape[1]+48<=3072
    with torch.inference_mode():
        seq=model.generate(ids,attention_mask=torch.ones_like(ids),max_new_tokens=48,do_sample=False,pad_token_id=tk.eos_token_id,use_cache=True)
    tokens=seq[0,ids.shape[1]:].tolist()
    raw=tk.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else (eos or [])
    return {"raw_text":raw,"output_ids":tokens,"input_ids":ids[0].tolist(),"stop":"EOS" if tokens and tokens[-1] in eos else "LIMIT"}
async def main(md,tk,model):
    before=adapter_hash(model)
    token=os.environ["JANUS_TEST_TOKEN"];admin=os.environ["JANUS_TEST_ADMIN"]
    report={"schema":"janus.gateway.r15.g2.loopback.v1","origin":"JANUS_ESSENCE_G2_QWEN_DERIVED","base_model":base.MODEL,"base_revision":base.REVISION,"code_commit":CODE,"model_commit":STATE,"adapter_sha256":lineage.GEN2_SHA,"scope":"isolated local EchoTest loopback; no second peer, no production, no semantic quality claim","rows":[],"paid_provider_calls":0,"native_v1":False,"production_authority":False}
    out=Path("gateway-r15-report.json")
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=35)) as http:
        async def post(base_url,path,command,allow_error=False,**fields):
            tx=uuid.uuid4().hex
            async with http.post(base_url+path,json=dict(janus=command,transaction=tx,**fields)) as res:
                res.raise_for_status();data=await res.json()
            assert data.get("transaction")==tx
            if not allow_error and data.get("janus")=="error":raise RuntimeError("gateway rejected request")
            return data
        for _ in range(30):
            try:
                async with http.get(CORE+"/info") as res:
                    assert (await res.json())["janus"]=="server_info";break
            except (aiohttp.ClientError,asyncio.TimeoutError): await asyncio.sleep(1)
        else: raise RuntimeError("server startup")
        check((await post(ADMIN,"","add_token",admin_secret=admin,token=token,plugins=["janus.plugin.echotest"]))["janus"]=="success","scoped ephemeral token registered")
        session=None;poll=None
        pc=RTCPeerConnection(RTCConfiguration(iceServers=[]))
        channel=pc.createDataChannel("janus-g2")
        opened=asyncio.Event();inbox=asyncio.Queue()
        answer=asyncio.get_running_loop().create_future()
        @channel.on("open")
        def on_open(): opened.set()
        @channel.on("message")
        def on_message(message): inbox.put_nowait(message)
        try:
            session="/"+str((await post(CORE,"","create",token=token))["data"]["id"])
            handle=session+"/"+str((await post(CORE,session,"attach",token=token,plugin="janus.plugin.echotest"))["data"]["id"])
            async def polling():
                while True:
                    async with http.get(CORE+session,params={"rid":str(time.time_ns()),"maxev":"10","token":token}) as res:
                        res.raise_for_status();events=await res.json()
                    for event in events if isinstance(events,list) else [events]:
                        if event.get("janus")=="error":raise RuntimeError("poll error")
                        if event.get("jsep") and not answer.done():answer.set_result(event["jsep"])
            poll=asyncio.create_task(polling())
            await pc.setLocalDescription(await pc.createOffer())
            response=await post(CORE,handle,"message",token=token,body={"audio":False,"video":False},jsep={"type":"offer","sdp":pc.localDescription.sdp,"trickle":False})
            if response.get("jsep") and not answer.done():answer.set_result(response["jsep"])
            remote=await asyncio.wait_for(answer,30)
            await pc.setRemoteDescription(RTCSessionDescription(sdp=remote["sdp"],type=remote["type"]))
            await asyncio.wait_for(opened.wait(),30)
            check(channel.readyState=="open","real WebRTC data channel established")
            async def roundtrip(payload):
                raw=canonical(payload).decode()
                channel.send(raw)
                echo=await asyncio.wait_for(inbox.get(),15)
                if echo!=ECHO+raw:raise RuntimeError("message mismatch")
                return json.loads(echo[len(ECHO):])
            for lang,prompt in [("ru","Как можно использовать неожиданную возможность, не принимая совпадение за доказательство?"),("en","How can a researcher adapt when an expected tool becomes unavailable?")]:
                ident=uuid.uuid4().hex
                sent={"kind":"request","id":ident,"prompt":prompt}
                received=await roundtrip(sent)
                check(received==sent,lang+" request received without modification")
                generated=await asyncio.wait_for(asyncio.to_thread(generate,tk,model,received["prompt"]),90)
                check(bool(generated["output_ids"]),lang+" actual G2 generation executed")
                packet={"kind":"response","id":ident,"raw":generated["raw_text"],"raw_sha256":sha(generated["raw_text"].encode())}
                echoed=await roundtrip(packet)
                check(echoed==packet and sha(echoed["raw"].encode())==packet["raw_sha256"],lang+" raw G2 response returned exactly")
                report["rows"].append(dict(language=lang,request=received,generated=generated,response=echoed,semantic_quality="UNREVIEWED"))
                out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
                await post(CORE,session,"keepalive",token=token)
        finally:
            if poll:
                poll.cancel();await asyncio.gather(poll,return_exceptions=True)
            await pc.close()
            if session:check((await post(CORE,session,"destroy",token=token))["janus"]=="success","session destroyed")
            check((await post(ADMIN,"","remove_token",admin_secret=admin,token=token))["janus"]=="success","token revoked")
        check((await post(CORE,"","create",allow_error=True,token=token))["janus"]=="error","revoked credential denied")
    lineage.check_model(md,lineage.GEN2_SHA,lineage.GEN2_LINEAGE)
    check(adapter_hash(model)==before,"original model adapter unchanged")
    report["adapter_unchanged"]=True
    report["status"]="TRANSPORT_EXAM_PASS__SEMANTIC_AND_PRODUCTION_HOLD"
    out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
if __name__=="__main__":
    md,tk,model=load()
    asyncio.run(asyncio.wait_for(main(md,tk,model),300))
