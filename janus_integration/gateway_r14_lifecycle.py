"""Bounded localhost Gateway lifecycle experiment, not production authority."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
import urllib.request
import uuid

CORE = "http://127.0.0.1:8088/janus"
ADMIN = "http://127.0.0.1:7088/admin"

def check(ok, label):
    if not ok:
        raise AssertionError(label)
    print("PASS " + label, flush=True)

def request(base, path, command, **fields):
    tx = uuid.uuid4().hex
    req = urllib.request.Request(base + path, json.dumps(
        {"janus": command, "transaction": tx, **fields}).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=4) as response:
        result = json.load(response)
    if result.get("transaction") != tx:
        raise RuntimeError("transaction mismatch")
    return result

def success(result):
    if result.get("janus") != "success":
        raise RuntimeError("gateway rejected operation")
    return result

class Controller:
    def __init__(self, prefix, admin, receipt, limit=3):
        self.prefix, self.admin, self.receipt = prefix, admin, receipt
        self.limit, self.used, self.generation = limit, 0, 0
        self.process, self.active = None, None
        self.stopped, self.uncertain = False, False
        self.tip = "0" * 64
        self.events = 0
        with receipt.open("x"):
            pass

    def record(self, event):
        obj = dict(seq=self.events+1, event=event, generation=self.generation,
                   consumed=self.used, previous=self.tip)
        digest = hashlib.sha256(json.dumps(obj, sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest()
        with self.receipt.open("a") as f:
            f.write(json.dumps(dict(obj, sha256=digest))+"\n")
            f.flush()
            os.fsync(f.fileno())
        self.tip, self.events = digest, self.events+1

    def start(self):
        if self.stopped or self.uncertain or self.used >= self.limit:
            raise PermissionError("no start authority")
        if self.process is not None:
            raise RuntimeError("previous process not reconciled")
        self.generation += 1
        log = self.receipt.parent / ("gateway-private-%d.log" % self.generation)
        with log.open("w") as f:
            self.process = subprocess.Popen(
                [str(self.prefix/"bin/janus"), "-F", str(self.prefix/"etc/janus"),
                 "-A", "-i", "127.0.0.1"], stdout=f, stderr=subprocess.STDOUT)
        for _ in range(30):
            if self.process.poll() is not None:
                raise RuntimeError("gateway exited")
            try:
                with urllib.request.urlopen(CORE+"/info",timeout=1) as res:
                    if json.load(res)["janus"] == "server_info":
                        self.record("PROCESS_READY")
                        return
            except OSError:
                time.sleep(1)
        raise RuntimeError("gateway startup timeout")

    def admit(self):
        if self.stopped or self.uncertain or self.active is not None or self.used >= self.limit:
            raise PermissionError("local session policy HOLD")
        if self.process is None or self.process.poll() is not None:
            raise PermissionError("gateway unavailable")
        # Debit before any remote side effect. No automatic refund or replay.
        self.used += 1
        self.record("ATTEMPT_RESERVED")
        token = secrets.token_hex(32)
        print("::add-mask::"+token, flush=True)
        self.uncertain = True
        success(request(ADMIN,"","add_token",admin_secret=self.admin,
                        token=token,plugins=["janus.plugin.echotest"]))
        result = success(request(CORE,"","create",token=token))
        session = "/" + str(result["data"]["id"])
        handle = success(request(CORE,session,"attach",token=token,
                                  plugin="janus.plugin.echotest"))
        self.active = (token, session, session+"/"+str(handle["data"]["id"]))
        self.uncertain = False
        self.record("SESSION_ADMITTED")
        return self.active

    def close(self):
        token, session, handle = self.active
        self.uncertain = True
        success(request(CORE,handle,"detach",token=token))
        success(request(CORE,session,"destroy",token=token))
        success(request(ADMIN,"","remove_token",admin_secret=self.admin,token=token))
        self.active = None
        self.uncertain = False
        self.record("SESSION_CLOSED_AND_REVOKED")

    def terminate(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait(timeout=8)
            if self.process.poll() is None:
                raise RuntimeError("process termination unconfirmed")
            self.process = None
            self.active = None
            self.uncertain = False
            self.record("PROCESS_EXIT_CONFIRMED")

    def stop(self):
        self.stopped = True
        self.record("STOP_REQUESTED")
        self.terminate()

def denied(fn):
    try:
        fn()
    except PermissionError:
        return True
    return False

def main():
    prefix = Path(os.environ["JANUS_TEST_PREFIX"])
    receipt = Path("gateway-r14-events.jsonl")
    c = Controller(prefix, os.environ["JANUS_TEST_ADMIN"], receipt)
    try:
        c.start()
        token1, _, _ = c.admit()
        check(c.used==1 and c.active is not None,"bounded real session admitted")
        check(denied(c.admit) and c.used==1,"concurrency cap enforced")
        c.close()
        check(request(CORE,"","create",token=token1)["janus"]=="error",
              "closed session credential revoked")
        old, _, old_handle = c.admit()
        c.process.kill()
        c.process.wait(timeout=8)
        try:
            request(CORE,old_handle,"keepalive",token=old)
        except OSError:
            c.uncertain=True
            c.record("TRANSPORT_LOST_UNKNOWN")
        else:
            raise AssertionError("expected real transport loss")
        check(c.uncertain,"real process failure observed")
        check(denied(c.admit) and denied(c.start) and c.used==2,
              "unknown outcome blocks replay")
        c.terminate()
        check(c.process is None and not c.uncertain and c.used==2,
              "process exit reconciled without refund")
        c.start()
        check(request(CORE,"","create",token=old)["janus"]=="error",
              "old token rejected after restart")
        new, _, _ = c.admit()
        check(new!=old and c.generation==2 and c.used==3,
              "fresh scoped session after restart")
        c.close()
        check(denied(c.admit) and c.used==3,"attempt budget exhausted")
        c.stop()
        check(c.stopped and denied(c.start) and denied(c.admit),"explicit stop enforced")
        tip="0"*64
        events=receipt.read_text().splitlines()
        for seq,line in enumerate(events,1):
            obj=json.loads(line)
            digest=obj.pop("sha256")
            assert obj["seq"]==seq and obj["previous"]==tip
            assert hashlib.sha256(json.dumps(obj,sort_keys=True,
                      separators=(",",":")).encode()).hexdigest()==digest
            tip=digest
        check(tip==c.tip and len(events)==c.events,"event chain replay verified")
        check(all(x not in receipt.read_text() for x in (token1,old,new,c.admin)),
              "receipt contains no raw credentials")
    finally:
        c.terminate()

if __name__=="__main__":
    main()
