import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit_forces import load, collection
import SFI
df = load(sys.argv[1]); use = df[~df.grounded]
coll = collection(use)
v = SFI.classify_dynamics(coll)
print("verdict:", v.verdict)
print({k: getattr(v, k) for k in dir(v) if not k.startswith("_") and not callable(getattr(v, k)) and k != "verdict"})
