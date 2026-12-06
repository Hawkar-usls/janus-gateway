"""Local WebSocket preflight for elastic transport. No provider SDK, deployment or external dispatch."""
import asyncio,hashlib,hmac,json,os,re,secrets,sqlite3,tempfile,time,uuid
from pathlib import Path
from websockets.asyncio.server import serve
from websockets.asyncio.client import connect
from tools.key_r21_homeostasis import rowan_state
MAX=4096
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def sign(x,key):return hmac.new(key,canon(x),hashlib.sha256).hexdigest()
def check(ok,label):
    if not ok:raise AssertionError(label)
    print("PASS "+label,flush=True)
class Transport:
    def __init__(self,path,keys,ledger):
        self.path=path;self.keys=keys;self.rowan=rowan_state(ledger)
        with sqlite3.connect(path) as c:
            c.execute("CREATE TABLE IF NOT EXISTS requests (owner TEXT,id TEXT,digest TEXT,receipt TEXT, PRIMARY KEY(owner,id))")
    def handle(self,raw):
        if not isinstance(raw,str) or len(raw.encode())>MAX:raise ValueError("size")
        p=json.loads(raw)
        if type(p) is not dict or set(p)!={"owner","id","prompt","expiry","mac"}:raise ValueError("schema")
        owner=p["owner"];ident=p["id"];prompt=p["prompt"];expiry=p["expiry"];mac=p.pop("mac")
        if type(owner) is not str or owner not in self.keys:raise ValueError("identity")
        if type(ident) is not str or not re.fullmatch("[0-9a-f]{32}",ident):raise ValueError("id")
        if type(prompt) is not str or not 1<=len(prompt.encode())<=512:raise ValueError("prompt")
        if type(expiry) is not int or not time.time()-1<=expiry<=time.time()+120:raise ValueError("expiry")
        if type(mac) is not str or not hmac.compare_digest(sign(p,self.keys[owner]),mac):raise ValueError("auth")
        digest=sha(canon(p))
        # No external dispatch by design, even if current GPU budget is nonzero.
        with sqlite3.connect(self.path) as c:
            c.execute("BEGIN IMMEDIATE")
            prior=c.execute("SELECT digest,receipt FROM requests WHERE owner=? AND id=?",(owner,ident)).fetchone()
            if prior:
                if prior[0]!=digest:raise ValueError("conflicting replay")
                return json.loads(prior[1])
            count=c.execute("SELECT count(*) FROM requests").fetchone()[0]
            if count>=8:raise ValueError("local queue limit")
            receipt={"id":ident,"request_sha256":digest,"status":"HOLD_NO_VERIFIED_PROVIDER_CAP","provider_compute_calls":0,"rowan_scope":self.rowan["scope"],"execution_authority":False}
            c.execute("INSERT INTO requests VALUES (?,?,?,?)",(owner,ident,digest,canon(receipt).decode()))
            return receipt
    async def ws(self,websocket):
        async for raw in websocket:
            try:response=self.handle(raw)
            except (ValueError,TypeError,KeyError):response={"status":"REJECTED"}
            await websocket.send(canon(response).decode())
def packet(owner,key,ident=None,prompt="Synthetic local test",expiry=None):
    d={"owner":owner,"id":ident or uuid.uuid4().hex,"prompt":prompt,"expiry":expiry if expiry is not None else int(time.time())+90}
    return dict(d,mac=sign(d,key))
async def call(url,d):
    async with connect(url,max_size=MAX,open_timeout=5,close_timeout=2) as ws:
        await ws.send(canon(d).decode())
        return json.loads(await asyncio.wait_for(ws.recv(),5))
async def main():
    ledger=json.loads(Path("rowan.json").read_text())
    keys={"client-a":secrets.token_bytes(32),"client-b":secrets.token_bytes(32)}
    with tempfile.TemporaryDirectory() as temp:
        db=Path(temp)/"queue.sqlite"
        t=Transport(db,keys,ledger)
        a=packet("client-a",keys["client-a"])
        async with serve(t.ws,"127.0.0.1",0,max_size=MAX,compression=None) as server:
            url="ws://127.0.0.1:"+str(server.sockets[0].getsockname()[1])
            r=await call(url,a)
            check(r["status"]=="HOLD_NO_VERIFIED_PROVIDER_CAP","actual WebSocket returns fail-closed receipt")
            check(r["provider_compute_calls"]==0 and not r["execution_authority"],"no inference authority")
            check(r["rowan_scope"]=="NVIDIA_ONLY","actual ROWAN scope preserved")
            check(await call(url,a)==r,"duplicate across fresh connections returns same receipt")
            tamper=dict(a,prompt="changed")
            check((await call(url,tamper))["status"]=="REJECTED","tampered request rejected")
            check((await call(url,packet("client-a",keys["client-b"])))["status"]=="REJECTED","wrong credential rejected")
            check((await call(url,packet("client-a",keys["client-a"],expiry=int(time.time())-10)))["status"]=="REJECTED","expired request rejected")
            check((await call(url,packet("client-a",keys["client-a"],ident=a["id"],prompt="other")))["status"]=="REJECTED","conflicting replay rejected")
            b=packet("client-b",keys["client-b"],ident=a["id"])
            check((await call(url,b))["request_sha256"]!=r["request_sha256"],"separate client namespaces")
        t2=Transport(db,keys,ledger)
        async with serve(t2.ws,"127.0.0.1",0,max_size=MAX,compression=None) as server:
            url="ws://127.0.0.1:"+str(server.sockets[0].getsockname()[1])
            check(await call(url,a)==r,"receipt restored after server restart")
            for _ in range(6):
                assert (await call(url,packet("client-a",keys["client-a"])))["status"]=="HOLD_NO_VERIFIED_PROVIDER_CAP"
            check((await call(url,packet("client-a",keys["client-a"])))["status"]=="REJECTED","bounded local queue")
        with sqlite3.connect(db) as c:
            check(c.execute("SELECT count(*) FROM requests").fetchone()[0]==8,"durable unique receipt count exact")
    Path("gateway-r172-report.json").write_text(json.dumps({"status":"LOCAL_TRANSPORT_PASS__PROVIDER_EXECUTION_HOLD","scope":"local WebSocket test only","provider_compute_calls":0,"provider_deployment":False,"paid_operations_requested":0,"native_rowan":rowan_state(ledger),"checks":12},indent=2)+"\n")
if __name__=="__main__":asyncio.run(asyncio.wait_for(main(),60))
