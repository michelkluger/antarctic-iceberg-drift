"""Blind relabelling of the radar pairs by people. 'make' builds the kit folder to hand out and a key kept outside it; 'score a.csv b.csv' compares the finished files."""
import sys, json, os
from common import *
from PIL import Image
KIT, KEY = OUT + "radar_kit/", OUT + "radar_kit_key.json"; N = 400
HTML = """<!doctype html><meta charset=utf-8><title>Radar pairs</title><style>body{font:16px system-ui;max-width:860px;margin:1em auto;padding:0 1em}img{width:100%}button{font-size:16px;margin:4px;padding:8px}button.on{outline:3px solid #06c}</style>
<h1>Is the iceberg still there?</h1><p>Left: before. Right: after. The orange ring is 20 km around the place where the iceberg was resting. Please do not discuss cases with the other judge.</p><label>Your initials <input id=who></label><p id=pos></p><img id=im alt="Radar image before and after"><div id=bt></div><p><button id=pv>Back</button><button id=nx>Next</button><button id=dl>Save my answers</button></p>
<script>const n=NNN,B={S:"Still there",M:"Moved a little (still in the picture)",G:"Gone",N:"No iceberg in the ring before",U:"Cannot tell"},$=i=>document.getElementById(i);let k=0,L=JSON.parse(localStorage.radar||"{}");$("who").value=localStorage.radarWho||"";$("who").oninput=()=>localStorage.radarWho=$("who").value;
for(const c in B){const b=document.createElement("button");b.textContent=B[c];b.id="b"+c;b.onclick=()=>{L[k]=c;localStorage.radar=JSON.stringify(L);if(k<n-1)k++;show()};$("bt").append(b)}
function show(){$("im").src="img/"+String(k).padStart(3,"0")+".png";$("pos").textContent="Pair "+(k+1)+" of "+n+", answered "+Object.keys(L).length;for(const c in B)$("b"+c).className=L[k]===c?"on":""}
$("pv").onclick=()=>{if(k)k--;show()};$("nx").onclick=()=>{if(k<n-1)k++;show()};$("dl").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob(["pair,label\\n"+Object.entries(L).map(e=>e.join(",")).join("\\n")+"\\n"]));a.download="radar_"+($("who").value||"judge")+".csv";a.click()};show()</script>"""
if sys.argv[1] == "make":
    os.makedirs(KIT + "img", exist_ok=True); A = []
    for s in ("", "2"):
        L = json.load(open(R + f"scripts/stopgo/radar_labels{s}.json"))["labels"]
        for c in json.load(open(R + f"raw/radar_chips{s}/key.json")): A.append(dict(c, set=s or "1", ai=L[str(c["n"])]))
    o = np.random.default_rng().permutation(len(A)); key = []
    for i, j in enumerate(o):
        c = A[j]; n = c["n"]; S = Image.open(R + f"raw/radar_chips{'' if c['set'] == '1' else '2'}/sheet_{n // 8:02d}.png"); k = n % 8; x0, y0 = (k % 2) * (2 * N + 20), (k // 2) * (N + 22) + 20
        S.crop((x0, y0, x0 + 2 * N + 4, y0 + N)).save(KIT + f"img/{i:03d}.png"); key.append(dict(c, pair=i))
    json.dump(key, open(KEY, "w")); open(KIT + "index.html", "w", encoding="utf-8").write(HTML.replace("NNN", str(len(A))).replace("\\\\n", "\\n")); print("pairs", len(A), "in", KIT, "| key", KEY)
else:
    K = pd.DataFrame(json.load(open(KEY))).set_index("pair"); J = {f: pd.read_csv(f).set_index("pair").label for f in sys.argv[2:4]}; a, b = [K.index.map(v) for v in J.values()]; G = lambda v: np.where(np.isin(v, ["G", "M"]), 1.0, np.where(np.asarray(v) == "S", 0.0, np.nan)); ga, gb = G(a), G(b)
    both = np.isfinite(ga) & np.isfinite(gb); po = (ga == gb)[both].mean(); pe = ga[both].mean() * gb[both].mean() + (1 - ga[both].mean()) * (1 - gb[both].mean()); print("both clear", both.sum(), "of", len(K), "| agree", round(po, 3), "| Cohen's kappa", round((po - pe) / max(1 - pe, 1e-9), 3)); print("to settle together:", K.index[both & (ga != gb)].tolist())
    for lab, g in (("judge 1", ga), ("judge 2", gb), ("both agree", np.where(ga == gb, ga, np.nan)), ("AI", G(K.ai.values))):
        for s, t in (("1", "rested 90 days or more"), ("2", "rested less")):
            for lv in (True, False):
                k = (K.set == s).values & (K.leave == lv).values & np.isfinite(g); v = g[k]; c = boot(K.fam.values[k], lambda r: v[r].mean()); print(lab, "|", t, "|", "recorded departures" if lv else "recorded stays", "| gone", int(v.sum()), "of", len(v), np.round(100 * np.r_[v.mean(), c[0], c[1]]))
