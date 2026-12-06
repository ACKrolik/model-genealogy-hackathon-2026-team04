"""Offline byte-exact reconstruction of retained edits, not shell-history claims."""
import argparse,copy,hashlib,json,pathlib,tempfile
ROOT=pathlib.Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--out-dir',type=pathlib.Path);a=ap.parse_args()
temporary=tempfile.TemporaryDirectory() if a.out_dir is None else None
out=a.out_dir or pathlib.Path(temporary.name);out.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads(path.read_text())
def row(body,s):return next(p for p in body if p.rsplit('/',1)[-1].startswith(s))
def save(body,name,indent):
 data=json.dumps(body,indent=indent).encode();expected=(ROOT/name).read_bytes()
 assert data==expected,('Byte parity failed',name)
 (out/name).write_bytes(data)
 print('BYTE_EXACT',name,hashlib.sha256(data).hexdigest())

# #2: exact private 4664657d recipe copied from its public GPT-OSS twin.
p=read(ROOT/'family_prior.json')
p[row(p,'4664657d')]={'reasoning':{},'math':{'beam':.9},'IF':{'ergo':.9},'agentic':{'large':.9}}
save(p,'family_prior_twin4664_only.json',1)
# #3: independent tensor-equality control rule.
p[row(p,'de732cc1')]={}
save(p,'twin4664_ctrl_de73.json',1)
# #5: original own-raw-z full fit; the validator requires two public controls empty.
p=read(ROOT.parent/'node_ops/retained_inputs/submission_ops_isolation_v1_rawz_all.json')
for s in ['1332faaf','f1321ca9']:p[row(p,s)]={}
save(p,'candidate_isolation_v1_rawz.json',1)
# #6: revert only the protected exact twin after pooled-presence inference.
p=read(ROOT.parent/'node_ops/retained_inputs/cand_h1_presence.json')
base=read(ROOT/'o4_liftcc_reffree.json');twin=row(base,'4664657d')
p[twin]=copy.deepcopy(base[twin])
save(p,'cand_h1_presence_twinprotect.json',None)
