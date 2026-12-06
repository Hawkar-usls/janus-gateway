"""Separate client processes over Janus TextRoom, fixed local two-turn exam."""
import asyncio, hashlib, json, os, sys, time, uuid
from pathlib import Path
import aiohttp
from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp
CORE="http://127.0.0.1:8088/janus"
ROOM=61526
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def canon(d):return json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(",",":"))
def check(ok,label):
    if not ok:raise AssertionError(label)
    print("PASS "+label,flush=True)
def write(path,d):
    Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n")
class Peer:
    def __init__(self,http,token):
        self.http,self.token=http,token
        self.pc=RTCPeerConnection(RTCConfiguration(iceServers=[]))
        self.channel=self.pc.createDataChannel("JanusDataChannel")
        self.open=asyncio.Event()
        self.events=asyncio.Queue()
        self.signal=asyncio.Queue()
        self.pending={}
        self.session=None
        self.poll=None
        @self.channel.on("open")
        def on_open():self.open.set()
        @self.channel.on("message")
        def on_message(raw):
            d=json.loads(raw)
            f=self.pending.get(d.get("transaction"))
            if f is not None and not f.done():f.set_result(d)
            else:self.events.put_nowait(d)
    async def post(self,path,command,**fields):
        tx=uuid.uuid4().hex
        async with self.http.post(CORE+path,json=dict(janus=command,transaction=tx,token=self.token,**fields)) as r:
            r.raise_for_status();d=await r.json()
        if d.get("transaction")!=tx or d.get("janus")=="error":raise RuntimeError("core request rejected")
        return d
    async def polling(self):
        while True:
            async with self.http.get(CORE+self.session,params={"rid":str(time.time_ns()),"maxev":"10","token":self.token}) as r:
                r.raise_for_status();data=await r.json()
            for d in data if isinstance(data,list) else [data]:
                if d.get("janus")=="error":raise RuntimeError("poll failed")
                if d.get("jsep") or d.get("janus")=="trickle":await self.signal.put(d)
    async def connect(self):
        self.session="/"+str((await self.post("","create"))["data"]["id"])
        self.handle=self.session+"/"+str((await self.post(self.session,"attach",plugin="janus.plugin.textroom"))["data"]["id"])
        self.poll=asyncio.create_task(self.polling())
        d=await self.post(self.handle,"message",body={"request":"setup"})
        if d.get("jsep"):await self.signal.put(d)
        candidates=[]
        while True:
            d=await asyncio.wait_for(self.signal.get(),30)
            if d.get("jsep"):break
            candidates.append(d)
        offer=d["jsep"]
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"],type=offer["type"]))
        async def apply(d):
            c=d.get("candidate",{})
            if c.get("completed"):
                await self.pc.addIceCandidate(None)
            elif c.get("candidate"):
                value=candidate_from_sdp(c["candidate"].removeprefix("candidate:"))
                value.sdpMid=c.get("sdpMid");value.sdpMLineIndex=c.get("sdpMLineIndex")
                await self.pc.addIceCandidate(value)
        for d in candidates:await apply(d)
        async def trickle():
            while True:
                d=await self.signal.get()
                if d.get("janus")=="trickle":await apply(d)
        self.trickle=asyncio.create_task(trickle())
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        await self.post(self.handle,"message",body={"request":"ack"},jsep={"type":"answer","sdp":self.pc.localDescription.sdp,"trickle":False})
        await asyncio.wait_for(self.open.wait(),30)
    async def command(self,kind,**fields):
        tx=uuid.uuid4().hex
        f=asyncio.get_running_loop().create_future()
        self.pending[tx]=f
        try:
            self.channel.send(canon(dict(textroom=kind,transaction=tx,room=ROOM,**fields)))
            return await asyncio.wait_for(f,15)
        finally:self.pending.pop(tx,None)
    async def join(self,name,pin):
        return await self.command("join",username=name,pin=pin,history=False)
    async def send(self,to,packet):
        d=await self.command("message",to=to,text=canon(packet),ack=True)
        assert d.get("textroom")=="success" and "error_code" not in d
    async def receive(self,sender):
        async def read():
            while True:
                d=await self.events.get()
                if d.get("textroom")=="message":
                    assert d.get("from")==sender and d.get("whisper") is True and d.get("room")==ROOM
                    return json.loads(d["text"])
        return await asyncio.wait_for(read(),100)
    async def close(self):
        for task in (self.poll,getattr(self,"trickle",None)):
            if task:task.cancel();await asyncio.gather(task,return_exceptions=True)
        await self.pc.close()
        if self.session:assert (await self.post(self.session,"destroy"))["janus"]=="success"
async def run(role):
    pin=os.environ["JANUS_ROOM_PIN"]
    if role=="model":
        from gateway_r15_g2 import load,generate,adapter_hash
        md,tk,model=load();before=adapter_hash(model)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=40)) as http:
        p=Peer(http,os.environ["JANUS_PEER_TOKEN"])
        try:
            await p.connect()
            check(p.channel.readyState=="open",role+" separate DataChannel established")
            if role=="client":
                wrong=await p.join("client","incorrect")
                check("error_code" in wrong,"wrong room PIN rejected")
            joined=await p.join(role,pin)
            check(joined.get("textroom")=="success" and "error_code" not in joined,role+" joined private room")
            rows=[]
            if role=="model":
                Path("r16-model-ready").touch(exist_ok=False)
                seen=set()
                for _ in range(2):
                    q=await p.receive("client")
                    assert set(q)=={"kind","id","prompt"} and q["kind"]=="request" and q["id"] not in seen and len(q["prompt"])<=512
                    seen.add(q["id"])
                    result=await asyncio.wait_for(asyncio.to_thread(generate,tk,model,q["prompt"]),90)
                    check(bool(result["output_ids"]),"actual model generated "+str(len(rows)+1))
                    reply={"kind":"response","id":q["id"],"raw":result["raw_text"],"sha256":sha(result["raw_text"])}
                    await p.send("client",reply)
                    ack=await p.receive("client")
                    check(ack=={"kind":"receipt","id":q["id"],"sha256":reply["sha256"]},"client delivery receipt "+str(len(rows)+1))
                    rows.append({"request":q,"generation":result,"response":reply,"ack":ack})
                    write("r16-model.json",{"rows":rows,"semantic_quality":"UNREVIEWED"})
                check(adapter_hash(model)==before,"frozen adapter unchanged")
            else:
                check(any(x["username"]=="model" for x in joined.get("participants",[])),"distinct model participant present")
                for prompt in ["Что делать, если инструмент перестал работать?","How should we distinguish evidence from a hypothesis?"]:
                    q={"kind":"request","id":uuid.uuid4().hex,"prompt":prompt}
                    await p.send("model",q)
                    r=await p.receive("model")
                    check(r.get("kind")=="response" and r.get("id")==q["id"] and sha(r["raw"])==r["sha256"],"correlated exact response "+str(len(rows)+1))
                    await p.send("model",{"kind":"receipt","id":q["id"],"sha256":r["sha256"]})
                    rows.append({"request":q,"response":r});write("r16-client.json",{"rows":rows})
        finally:await p.close()
        check(True,role+" session closed")
if __name__=="__main__":asyncio.run(asyncio.wait_for(run(sys.argv[1]),300))
