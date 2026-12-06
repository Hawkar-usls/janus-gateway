"""Bounded cross-VM signed artifact exchange; not live WebRTC or user auth."""
import hashlib,json,os,pathlib,re,secrets,sqlite3,subprocess,sys,tempfile,time
P=pathlib.Path
PROMPT="Как отличить гипотезу от доказательства? Ответь кратко."
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def check(ok,label):
    if not ok:raise AssertionError(label)
    print("PASS "+label,flush=True)
def run(*a):return subprocess.check_output(a,stderr=subprocess.DEVNULL,timeout=15)
def context():return {"repo":os.environ["GITHUB_REPOSITORY"],"run":os.environ["GITHUB_RUN_ID"],"attempt":os.environ["GITHUB_RUN_ATTEMPT"],"head":os.environ["GITHUB_SHA"]}
def vm():return sha(P("/proc/sys/kernel/random/boot_id").read_bytes().strip())
def output(key,val):
    assert re.fullmatch("[0-9a-f]{64}",val)
    with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write(key+"="+val+"\n")
def read(path):
    p=P(path);assert p.is_file() and not p.is_symlink() and p.stat().st_size<=65536
    return p.read_bytes()
def pack(folder,body):
    d=P(folder);d.mkdir(exist_ok=False)
    (d/"body.json").write_bytes(canon(body))
    with tempfile.TemporaryDirectory() as temp:
        key=P(temp)/"private.pem"
        run("openssl","genpkey","-algorithm","ED25519","-out",str(key))
        run("openssl","pkey","-in",str(key),"-pubout","-out",str(d/"public.pem"))
        run("openssl","pkeyutl","-sign","-rawin","-inkey",str(key),"-in",str(d/"body.json"),"-out",str(d/"signature.bin"))
    output("pub_sha",sha(read(d/"public.pem")))
    output("body_sha",sha(read(d/"body.json")))
def verify(folder,pub_sha,body_sha):
    d=P(folder);raw=read(d/"body.json");pub=read(d/"public.pem");sig=read(d/"signature.bin")
    if sha(pub)!=pub_sha or sha(raw)!=body_sha or len(sig)!=64:raise ValueError("digest mismatch")
    p=subprocess.run(["openssl","pkeyutl","-verify","-pubin","-rawin","-inkey",str(d/"public.pem"),"-in",str(d/"body.json"),"-sigfile",str(d/"signature.bin")],capture_output=True,timeout=15)
    if p.returncode:raise ValueError("signature rejected")
    o=json.loads(raw)
    if canon(o)!=raw or o["context"]!=context():raise ValueError("context mismatch")
    return o
def request():
    pack("request",{"kind":"request","context":context(),"vm":vm(),"nonce":secrets.token_hex(32),"prompt":PROMPT})
    check(True,"request signed on sender VM")
def reject_tamper(folder,pub,digest):
    import shutil
    with tempfile.TemporaryDirectory() as temp:
        target=P(temp)/"packet";shutil.copytree(folder,target)
        p=target/"body.json";p.write_bytes(p.read_bytes()+b" ")
        try:verify(target,pub,sha(p.read_bytes()))
        except ValueError:pass
        else:raise AssertionError("tamper accepted")
    check(True,"tampered packet rejected by signature")
def respond():
    pub=os.environ["REQ_PUB"];digest=os.environ["REQ_BODY"]
    q=verify("request",pub,digest)
    assert q["kind"]=="request" and q["prompt"]==PROMPT and re.fullmatch("[0-9a-f]{64}",q["nonce"])
    check(q["vm"]!=vm(),"sender and model boot identities differ")
    reject_tamper("request",pub,digest)
    from gateway_r15_g2 import load,generate,adapter_hash
    md,tk,model=load();before=adapter_hash(model)
    r=generate(tk,model,q["prompt"])
    check(bool(r["output_ids"]),"actual G2 inference executed on model VM")
    check(before==adapter_hash(model),"G2 adapter unchanged")
    pack("response",{"kind":"response","context":context(),"vm":vm(),"nonce":q["nonce"],"request_sha":digest,"generation":r,"raw_sha":sha(r["raw_text"].encode()),"origin":"JANUS_ESSENCE_G2_QWEN_DERIVED"})
    check(True,"response signed on model VM")
def receive():
    q=verify("request",os.environ["REQ_PUB"],os.environ["REQ_BODY"])
    r=verify("response",os.environ["RES_PUB"],os.environ["RES_BODY"])
    check(len({q["vm"],r["vm"],vm()})==3,"three distinct VM boot identities")
    check(r["kind"]=="response" and r["nonce"]==q["nonce"] and r["request_sha"]==os.environ["REQ_BODY"],"response bound to original request")
    check(r["raw_sha"]==sha(r["generation"]["raw_text"].encode()),"raw answer digest verified")
    reject_tamper("response",os.environ["RES_PUB"],os.environ["RES_BODY"])
    # Durable local receipt state within this exam, not production persistence.
    db=P("receipt.sqlite")
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE receipt (nonce TEXT PRIMARY KEY, digest TEXT NOT NULL)")
        c.execute("INSERT INTO receipt VALUES (?,?)",(q["nonce"],os.environ["RES_BODY"]))
    with sqlite3.connect(db) as c:
        try:c.execute("INSERT INTO receipt VALUES (?,?)",(q["nonce"],os.environ["RES_BODY"]))
        except sqlite3.IntegrityError:pass
        else:raise AssertionError("duplicate delivery accepted")
        check(c.execute("SELECT count(*) FROM receipt").fetchone()[0]==1,"receipt survives reopen and duplicate suppressed")
    pack("receipt",{"kind":"receipt","context":context(),"vm":vm(),"nonce":q["nonce"],"request_sha":os.environ["REQ_BODY"],"response_sha":os.environ["RES_BODY"],"raw_sha":r["raw_sha"],"status":"RECEIVED","scope":"artifact-mediated test only"})
    check(True,"recipient signed delivery receipt")
    print("R17_RAW_ANSWER "+json.dumps(r["generation"]["raw_text"],ensure_ascii=False),flush=True)
if __name__=="__main__":
    {"request":request,"respond":respond,"receive":receive}[sys.argv[1]]()
