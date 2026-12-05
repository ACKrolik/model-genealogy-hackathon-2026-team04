"""Shared sketch spec. Imports cohort_delta.py so gradient sketches are bucket-for-bucket identical to the delta sketches.
Spec (from cohort_delta.py VERSION v1):
  tensor name  norm = "layers.{L}.{rest}", where rest is the param/safetensors key after "layers.{L}." (e.g. "self_attn.o_proj.weight")
  group        f"{tensor_type(rest)}|d{dbin}",  tensor_type = rest minus ".weight" with ".<int>." -> ".E."
               dbin = min(B-1, L*B // n_layers),  B = depth_bins (default 4)
  hash         a,b,a2,b2 = np.random.default_rng((crc32(norm) ^ (seed*2654435761)) & 0xFFFFFFFF).integers(1, 2**31-1, 4)
               element i of x.reshape(-1): bucket = ((i*a+b) % P) % D,  sign = ((i*a2+b2) % P & 1)*2-1,  P = 2**31-1
  defaults     D = 2**15, seed = 1234, depth_bins = 4; sketches are summed in float64 and saved as float32.
Set COHORT_DELTA=/path/to/cohort_delta.py if it isn't next to this file or in ~/genealogy-hq/work/cohort/."""
import importlib.util, os, pathlib, sys

def _find():
    cands = [os.environ.get("COHORT_DELTA"), pathlib.Path(__file__).with_name("cohort_delta.py"),
             pathlib.Path(__file__).resolve().parents[1] / "cohort/cohort_delta.py",
             pathlib.Path.home() / "genealogy-hq/work/cohort/cohort_delta.py"]
    for c in cands:
        if c and pathlib.Path(c).is_file():
            return pathlib.Path(c)
    sys.exit("cohort_delta.py not found: set COHORT_DELTA=<path>; GDA sketches must match its CountSketch")

_p = _find()
_spec = importlib.util.spec_from_file_location("cohort_delta", _p)
cd = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(cd)
P_HASH, VERSION = cd.P_HASH, cd.VERSION
eligible_key, tensor_type, hash_params, countsketch_into = cd.eligible_key, cd.tensor_type, cd.hash_params, cd.countsketch_into

def params_tag(dim, seed, depth_bins):
    return cd.params_tag(type("A", (), dict(dim=dim, seed=seed, depth_bins=depth_bins))())

normalize_name = getattr(cd, "normalize_name", None)
group_of = getattr(cd, "group_of", None)
sketch_tensor = getattr(cd, "sketch_tensor", None)

def dbin(layer, n_layers, depth_bins):
    return min(depth_bins - 1, layer * depth_bins // max(n_layers, 1))

def group(norm, n_layers, depth_bins):
    """cohort_delta.group_of when available (identical formula otherwise)."""
    if group_of: return group_of(norm, n_layers, depth_bins)
    L, rest = eligible_key(norm); return f"{tensor_type(rest)}|d{dbin(L, n_layers, depth_bins)}"

def countsketch_device(sk, x, norm, seed, chunk=1 << 24):
    """Same arithmetic as cohort_delta.countsketch_into, but on x's device (GPU). sk: float64 [D] on the same device."""
    import torch
    D = sk.numel(); a, b, a2, b2 = hash_params(norm, seed)
    flat = x.reshape(-1); n = flat.numel()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx = torch.arange(s, e, dtype=torch.int64, device=flat.device)
        bucket = ((idx * a + b) % P_HASH) % D
        sign = (((idx * a2 + b2) % P_HASH) & 1).to(torch.float32) * 2 - 1
        sk.index_add_(0, bucket, (flat[s:e].float() * sign).to(torch.float64))
