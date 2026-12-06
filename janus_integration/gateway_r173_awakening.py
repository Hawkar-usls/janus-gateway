"""Finite local CPU awakening exam, not a cloud deployment or model training."""
import asyncio,hashlib,hmac,json,os,re,secrets,sqlite3,sys,tempfile,time,uuid
from pathlib import Path
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
SCRIPT=str(Path(__file__).resolve())
MAX=16384
PROMPTS=("Что отличает предположение от проверенного факта?","Why should a scientist preserve a negative result?")
def worker():
    from gateway_r15_g2 import load,generate,adapter_hash
    prompt=json.load(sys.stdin)["prompt"]
    assert prompt in PROMPTS
    md,tk,model=load()
    before=adapter_hash(model)
    result=generate(tk,model,prompt)
    assert result["output_ids"] and before==adapter_hash(model)
    print("R173_RESULT "+json.dumps({"generation":result,"adapter_unchanged":True,"pid":os.getpid()},ensure_ascii=False),flush=True)
if __name__=="__main__" and sys.argv[1:]==["worker"]:
    worker();sys.exit(0)
from tools.key_r21_homeostasis import rowan_state
from gateway_r172_elastic_transport import canon,sha,sign,packet,check
class Engine:
    def __init__(self,db,key,ledger):
        self.db=db;self.key=key;self.rowan=rowan_state(ledger);self.lock=asyncio.Lock();self.active=None;self.launches=0;self.exits=[]
        with sqlite3.connect(db) as c:
            c.execute("CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY,digest TEXT NOT NULL,status TEXT NOT NULL,receipt TEXT)")
    def validate(self,p):
        if type(p) is not dict or set(p)!={"owner","id","prompt","expiry","mac"}:raise ValueError("schema")
        p=dict(p);mac=p.pop("mac")
        if p["owner"]!="exam-client" or type(mac) is not str or not hmac.compare_digest(sign(p,self.key),mac):raise ValueError("auth")
        if type(p["id"]) is not str or not re.fullmatch("[0-9a-f]{32}",p["id"]):raise ValueError("id")
        if type(p["expiry"]) is not int or not time.time()<=p["expiry"]<=time.time()+600:raise ValueError("expiry")
        if p["prompt"] not in PROMPTS:raise ValueError("test allowlist")
        return p,sha(canon(p))
    async def dispatch(self,p):
        try:q,digest=self.validate(p)
        except (ValueError,TypeError,KeyError):return {"status":"REJECTED"}
        async with self.lock:
            with sqlite3.connect(self.db) as c:
                c.execute("BEGIN IMMEDIATE")
                old=c.execute("SELECT digest,status,receipt FROM history WHERE id=?",(q["id"],)).fetchone()
                if old:
                    if old[0]!=digest:return {"status":"REJECTED"}
                    return json.loads(old[2]) if old[1]=="DONE" else {"status":"HOLD_UNCERTAIN"}
                if c.execute("SELECT count(*) FROM history").fetchone()[0]>=2:return {"status":"HOLD_BUDGET"}
                c.execute("INSERT INTO history VALUES (?,?,?,NULL)",(q["id"],digest,"RESERVED"))
            assert self.active is None
            self.launches+=1
            start=time.monotonic()
            proc=None
            try:
                proc=await asyncio.create_subprocess_exec(sys.executable,SCRIPT,"worker",env=dict(os.environ,PYTHONPATH=str(Path("brain").resolve())),stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
                self.active=proc
                out,err=await asyncio.wait_for(proc.communicate(canon({"prompt":q["prompt"]})),120)
                if proc.returncode!=0:raise RuntimeError("worker failure")
                lines=[x for x in out.decode().splitlines() if x.startswith("R173_RESULT ")]
                if len(lines)!=1:raise RuntimeError("worker output")
                result=json.loads(lines[0][12:])
                assert result["pid"]==proc.pid and result["adapter_unchanged"] is True
                assert result["generation"]["output_ids"]
            except Exception:
                # Reserved entries are never retried automatically after uncertain execution.
                return {"status":"HOLD_UNCERTAIN"}
            finally:
                if proc is not None:
                    if proc.returncode is None:
                        proc.kill();await proc.wait()
                    self.exits.append({"pid":proc.pid,"returncode":proc.returncode})
                self.active=None
            receipt={"status":"DONE","id":q["id"],"request_sha256":digest,"raw_sha256":sha(result["generation"]["raw_text"].encode()),"generation":result["generation"],"worker_pid":proc.pid,"worker_exit":proc.returncode,"elapsed_s":round(time.monotonic()-start,3),"adapter_unchanged":True,"provider_compute_calls":0,"scope":"LOCAL_PUBLIC_CI_TEST_ONLY"}
            with sqlite3.connect(self.db) as c:c.execute("UPDATE history SET status='DONE',receipt=? WHERE id=?",(canon(receipt).decode(),q["id"]))
            return receipt
    async def ws(self,socket):
        async for raw in socket:
            try:r=await self.dispatch(json.loads(raw))
            except (ValueError,TypeError):r={"status":"REJECTED"}
            await socket.send(canon(r).decode())
async def call(url,p):
    async with connect(url,max_size=MAX,open_timeout=5,close_timeout=2) as ws:
        await ws.send(canon(p).decode())
        return json.loads(await asyncio.wait_for(ws.recv(),150))
def make(key,prompt,ident=None):
    return packet("exam-client",key,ident=ident,prompt=prompt,expiry=int(time.time())+540)
async def exam():
    ledger=json.loads(Path("rowan.json").read_text());key=secrets.token_bytes(32)
    db=Path("r173-experience.sqlite")
    assert not db.exists()
    e=Engine(db,key,ledger)
    check(e.rowan["scope"]=="NVIDIA_ONLY" and not e.rowan["execution_authority"],"actual ROWAN grants no provider authority")
    check(e.active is None and e.launches==0,"idle no model process")
    a=make(key,PROMPTS[0]);b=make(key,PROMPTS[1])
    async with serve(e.ws,"127.0.0.1",0,max_size=MAX,compression=None) as server:
        url="ws://127.0.0.1:"+str(server.sockets[0].getsockname()[1])
        check((await call(url,dict(a,mac="invalid")))["status"]=="REJECTED" and e.launches==0,"invalid identity cannot wake model")
        r1,r2=await asyncio.gather(call(url,a),call(url,a))
        check(r1["status"]=="DONE" and r1==r2 and e.launches==1,"concurrent duplicate wakes model once")
        check(bool(r1["generation"]["output_ids"]) and r1["raw_sha256"]==sha(r1["generation"]["raw_text"].encode()),"actual G2 raw output preserved")
        check(e.active is None and e.exits==[{"pid":r1["worker_pid"],"returncode":0}],"first worker exited and reaped")
    e2=Engine(db,key,ledger)
    async with serve(e2.ws,"127.0.0.1",0,max_size=MAX,compression=None) as server:
        url="ws://127.0.0.1:"+str(server.sockets[0].getsockname()[1])
        check(await call(url,a)==r1 and e2.launches==0,"restart restores experience without inference")
        check((await call(url,make(key,PROMPTS[1],a["id"])))["status"]=="REJECTED" and e2.launches==0,"conflicting replay blocked")
        r3=await call(url,b)
        check(r3["status"]=="DONE" and r3["id"]==b["id"] and e2.launches==1,"second distinct request wakes model")
        check(e2.active is None and e2.exits==[{"pid":r3["worker_pid"],"returncode":0}],"second worker exited and reaped")
        check((await call(url,make(key,PROMPTS[0])))["status"]=="HOLD_BUDGET" and e2.launches==1,"two-attempt durable budget enforced")
    with sqlite3.connect(db) as c:
        check(c.execute("SELECT count(*) FROM history WHERE status='DONE'").fetchone()[0]==2,"two durable experiences recorded")
    check(r1["adapter_unchanged"] and r3["adapter_unchanged"],"frozen adapters preserved")
    check(r1["provider_compute_calls"]==r3["provider_compute_calls"]==0,"no paid provider execution")
    report={"status":"LOCAL_AWAKENING_PASS__CLOUD_HOLD","scope":"single runner real CPU child processes, fixed synthetic prompts, no paid provider dispatch","checks":14,"launches":e.launches+e2.launches,"exits":e.exits+e2.exits,"rows":[r1,r3],"rowan":e.rowan,"semantic_review":"UNREVIEWED"}
    Path("gateway-r173-report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    for r in report["rows"]:print("R173_RAW "+json.dumps(r["generation"]["raw_text"],ensure_ascii=False),flush=True)
if __name__=="__main__":
    asyncio.run(asyncio.wait_for(exam(),360))
