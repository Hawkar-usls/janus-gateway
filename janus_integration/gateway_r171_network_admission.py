"""Read-only network admission preflight; deliberately has no provisioning authority."""
import json,sys,unittest
from pathlib import Path
from tools.key_r21_homeostasis import rowan_state
REQUIRED=("owner_account_authorized","provider_free_only_enforced","compute_quota_verified","network_quota_verified","storage_quota_verified","no_paid_fallback","public_tls_verified","udp_dtls_sctp_verified","peer_identity_verified","persistent_private_memory_verified","recovery_verified")
def evaluate(ledger, evidence):
    native=rowan_state(ledger)
    if not isinstance(evidence,dict) or set(evidence)-set(REQUIRED):
        raise ValueError("unexpected evidence")
    if any(type(v) is not bool for v in evidence.values()):
        raise ValueError("non-boolean evidence")
    missing=[k for k in REQUIRED if evidence.get(k) is not True]
    return {"schema":"janus.gateway.live_network.preflight.v1","rowan":native,
            "unverified_requirements":missing,
            "status":"HOLD" if missing else "REVIEW_REQUIRED",
            "provider_evidence_authenticated":False,"deployment_authority":False,
            "paid_operations_requested":0,"native_network_quota_authority":False}
class Test(unittest.TestCase):
    def setUp(self):self.ledger={"schema":"pantheon.rowan.global.v1","limit":0,"used":0}
    def test_empty(self):self.assertEqual(len(evaluate(self.ledger,{})["unverified_requirements"]),len(REQUIRED))
    def test_scope(self):self.assertEqual(evaluate(self.ledger,{})["rowan"]["scope"],"NVIDIA_ONLY")
    def test_nonzero_gpu_not_network(self):
        d=dict(self.ledger,limit=16,used=0);self.assertFalse(evaluate(d,{})["native_network_quota_authority"])
    def test_claimed_all_not_grant(self):
        x=evaluate(self.ledger,dict.fromkeys(REQUIRED,True));self.assertEqual(x["status"],"REVIEW_REQUIRED");self.assertFalse(x["deployment_authority"])
    def test_missing_one(self):
        for k in REQUIRED:
            x=dict.fromkeys(REQUIRED,True);del x[k];self.assertEqual(evaluate(self.ledger,x)["unverified_requirements"],[k])
    def test_truthy_not_bool(self):
        with self.assertRaises(ValueError):evaluate(self.ledger,{"owner_account_authorized":"true"})
    def test_unknown_field(self):
        with self.assertRaises(ValueError):evaluate(self.ledger,{"override":True})
    def test_invalid_ledger(self):
        with self.assertRaises(ValueError):evaluate(dict(self.ledger,used=1),{})
    def test_bool_ledger(self):
        with self.assertRaises(ValueError):evaluate(dict(self.ledger,limit=True),{})
    def test_no_billing_claim(self):
        self.assertFalse(evaluate(self.ledger,{})["rowan"]["billing_verified"])
if __name__=="__main__":
    if sys.argv[1]=="test":unittest.main(argv=[sys.argv[0]],verbosity=2)
    elif sys.argv[1]=="audit":
        report=evaluate(json.loads(Path(sys.argv[2]).read_text()),{})
        Path("gateway-r171-admission.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report))
        assert report["status"]=="HOLD" and not report["deployment_authority"]
    else:raise SystemExit("invalid mode")
