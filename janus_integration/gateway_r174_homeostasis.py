"""R1.7.4: bounded real G2 interruption and cross-VM experience recovery.
A deterministic routing forecast, not learned TACHYON or native NIMB.
"""
import hashlib,json,os,select,signal,sqlite3,subprocess,sys,time,uuid
from pathlib import Path
P=Path
SCRIPT=str(P(__file__).resolve())
PROMPTS={"complete":"Why should a scientific claim be independently checked?","interrupted":"Почему важно сохранять отрицательные результаты?","fresh":"What makes an observation reproducible?"}
def canon(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def check(ok,label):
    if not ok:raise AssertionError(label)
    print("PASS "+label,flush=True)
def vm():return sha(P("/proc/sys/kernel/random/boot_id").read_bytes().strip())
def ctx():return {k:os.environ[k] for k in ("GITHUB_REPOSITORY","GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","GITHUB_SHA")}
def worker():
    from gateway_r15_g2 import load,generate,adapter_hash
    md,tk,model=load();before=adapter_hash(model)
    print("R174_READY",flush=True)
    q=json.loads(sys.stdin.readline())
    assert q["prompt"] in PROMPTS.values()
    r=generate(tk,model,q["prompt"])
    assert r["output_ids"] and before==adapter_hash(model)
    print("R174_RESULT "+canon({"generation":r,"adapter_unchanged":True}).decode(),flush=True)
def init(db):
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY, digest TEXT NOT NULL,status TEXT NOT NULL,receipt TEXT)")
def digest(kind):return sha(canon({"id":kind,"prompt":PROMPTS[kind]}))
def forecast(db,ident,d,limit=2):
    with sqlite3.connect(db) as c:
        old=c.execute("SELECT digest,status,receipt FROM history WHERE id=?",(ident,)).fetchone()
        count=c.execute("SELECT count(*) FROM history").fetchone()[0]
    if old:
        if old[0]!=d:return "REJECT_CONFLICT"
        return "REUSE" if old[1]=="DONE" else "HOLD_UNCERTAIN"
    return "WAKE_CANDIDATE" if count<limit else "HOLD_BUDGET"
def reserve(db,kind):
    with sqlite3.connect(db) as c:
        c.execute("BEGIN IMMEDIATE")
        assert c.execute("SELECT count(*) FROM history").fetchone()[0]<2
        c.execute("INSERT INTO history VALUES (?,?,?,NULL)",(kind,digest(kind),"RESERVED"))
def launch(kind,interrupt):
    # stdout to a file avoids buffered readline/select races. No model credentials.
    pth=P(kind+".worker.log")
    with pth.open("wb") as out:
        p=subprocess.Popen([sys.executable,SCRIPT,"worker"],stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONPATH=str(P("brain").resolve())))
        try:
            deadline=time.monotonic()+120
            while time.monotonic()<deadline:
                if "R174_READY" in pth.read_text(errors="replace").splitlines():break
                if p.poll() is not None:raise RuntimeError("worker exited before readiness")
                time.sleep(.2)
            else:raise TimeoutError("model readiness")
            check(p.poll() is None,"real loaded G2 worker alive "+kind)
            if interrupt:
                # Fault is injected at a known boundary: loaded, before generation.
                p.kill();p.wait(timeout=15)
                check(p.returncode==-signal.SIGKILL,"actual loaded worker killed and reaped")
                return {"exit":p.returncode,"phase":"READY_BEFORE_GENERATION","pid":p.pid}
            p.communicate(canon({"prompt":PROMPTS[kind]})+b"\n",timeout=90)
            assert p.returncode==0
            rows=[l.removeprefix("R174_RESULT ") for l in pth.read_text().splitlines() if l.startswith("R174_RESULT ")]
            assert len(rows)==1
            r=json.loads(rows[0]);assert r["adapter_unchanged"] is True and r["generation"]["output_ids"]
            check(p.returncode==0,"successful worker exited and reaped")
            return dict(r,exit=0,pid=p.pid,raw_sha=sha(r["generation"]["raw_text"].encode()))
        finally:
            if p.poll() is None:p.kill();p.wait(timeout=15)
def producer():
    db=P("history.sqlite");assert not db.exists();init(db)
    check(forecast(db,"complete",digest("complete"))=="WAKE_CANDIDATE","new request within local budget")
    reserve(db,"complete");r=launch("complete",False)
    with sqlite3.connect(db) as c:c.execute("UPDATE history SET status='DONE',receipt=? WHERE id='complete'",(canon(r).decode(),))
    check(forecast(db,"complete",digest("complete"))=="REUSE","completed experience avoids new inference")
    reserve(db,"interrupted");fault=launch("interrupted",True)
    # Preserve unresolved reservation, even though the injector knows the boundary.
    check(forecast(db,"interrupted",digest("interrupted"))=="HOLD_UNCERTAIN","interrupted reservation blocks automatic replay")
    check(forecast(db,"fresh",digest("fresh"))=="HOLD_BUDGET","two attempts consumed including interruption")
    manifest={"context":ctx(),"producer_vm":vm(),"db_sha256":sha(db.read_bytes()),"fault":fault,"scope":"finite public CI exam; artifact retention only"}
    P("manifest.json").write_bytes(canon(manifest))
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("manifest_sha="+sha(canon(manifest))+"\n")
def consumer():
    raw=P("manifest.json").read_bytes();assert sha(raw)==os.environ["MANIFEST_SHA"]
    m=json.loads(raw);assert m["context"]==ctx()
    db=P("history.sqlite");check(sha(db.read_bytes())==m["db_sha256"],"cross-host exact snapshot digest verified")
    check(m["producer_vm"]!=vm(),"consumer VM boot identity differs")
    with sqlite3.connect("file:"+str(db.resolve())+"?mode=ro",uri=True) as c:
        rows=c.execute("SELECT id,digest,status,receipt FROM history ORDER BY id").fetchall()
    assert len(rows)==2
    a,b=rows
    check(a[:3]==("complete",digest("complete"),"DONE") and b==("interrupted",digest("interrupted"),"RESERVED",None),"completed and unresolved states preserved")
    r=json.loads(a[3]);check(r["raw_sha"]==sha(r["generation"]["raw_text"].encode()) and r["adapter_unchanged"] is True,"raw experience and adapter receipt verified")
    check(forecast(db,"complete",digest("complete"))=="REUSE","cross-host cache route")
    check(forecast(db,"interrupted",digest("interrupted"))=="HOLD_UNCERTAIN","cross-host uncertain route")
    check(forecast(db,"complete","0"*64)=="REJECT_CONFLICT","conflicting request rejected")
    check(forecast(db,"fresh",digest("fresh"))=="HOLD_BUDGET","cross-host budget not reset")
    check(sha(db.read_bytes())==m["db_sha256"],"recovery did not mutate original snapshot")
    report={"status":"CROSS_VM_RECOVERY_PASS__CLOUD_HOLD","producer_vm":m["producer_vm"],"consumer_vm":vm(),"manifest_sha":sha(raw),"fault":m["fault"],"generation":r["generation"],"launches_on_consumer":0,"provider_compute_calls":0,"semantic_review":"UNREVIEWED","forecast":"deterministic state-based policy, not trained predictor"}
    P("gateway-r174-report.json").write_bytes(canon(report))
    print("R174_RAW "+json.dumps(r["generation"]["raw_text"],ensure_ascii=False),flush=True)
if __name__=="__main__":{"worker":worker,"producer":producer,"consumer":consumer}[sys.argv[1]]()
