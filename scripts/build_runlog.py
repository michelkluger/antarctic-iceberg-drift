"""Backfill out/forces/runs_backfill.tsv from what is on disk: xlogs (run name, window, training end, json summary),
run scripts (arguments, where the command line survives) and detail_x_*.npz (forecasts, medians, 90% coverage).
Usage: build_runlog.py OUT_DIR SCRIPTS_DIR..."""
import sys, os, re, glob, json, csv, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from runlog import COLS
O = sys.argv[1]; SD = sys.argv[2:]
args = {}
for d in SD:                                   # experiments.py command lines in run scripts; expand VAR="..." and window loops
    for f in glob.glob(os.path.join(d, "*.sh")):
        t = open(f, encoding="utf-8", errors="replace").read()
        var = dict(re.findall(r'^\s*([A-Z]{1,4})="([^"]*)"', t, re.M))
        hits = list(re.finditer(r'experiments\.py \.\./out/forces (\S+) ([^>\n]*)', t)) + list(re.finditer(r'^\s*run \S+ (\S+) ([^>\n&;]*)', t, re.M))
        for m in hits:
            name, a = m.group(1), m.group(2)
            for k, v in var.items(): a = a.replace("$" + k, v).replace("${" + k + "}", v)
            for w in "ABCF":
                n = re.sub(r'\\?\$\{?w\}?', w, name)
                if n != name or n.startswith(w + "_"): args.setdefault(n, (re.sub(r'\\?\$\{?w\}?', w, a).replace('"$@"', "").strip() + f"  [from {os.path.basename(f)}]"))
rows = []
for lg in sorted(glob.glob(os.path.join(O, "xlogs", "*.log"))):
    run = os.path.basename(lg)[:-4]; t = open(lg, encoding="utf-8", errors="replace").read()
    h = re.search(r"\[(\w+)\] (\S+): basis (\w+), (\d+) terms.*?training (\d+) positions to (\d+)", t)
    js = [json.loads(l) for l in t.splitlines() if l.startswith('{"win"')]
    win = h.group(1) if h else run.split("_")[0]
    row = dict(time=time_ if (time_ := "") else "", script="experiments.py", win=win, run=run, args=args.get(run, ""), data="fixes.parquet",
               train_to=h.group(6) if h else "", source="backfill", outputs="")
    if js: row.update(forecasts=js[-1].get("forecasts", ""), in90=js[-1].get("in90", ""))
    elif "Traceback" in t: row["args"] = (row["args"] + "  [CRASHED]").strip()
    else: row["args"] = (row["args"] + "  [no result]").strip()
    for suf in ("_gm", ""):                      # prefer the cloud-median version (the point SFI is scored with)
        p = os.path.join(O, f"detail_x_{win}_{run}{suf}.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=True); e = z["err"]; row["forecasts"] = len(e); row["median_all_km"] = round(float(np.median(e)), 1)
            if "gpast" in z.files: mv = ~z["gpast"].astype(bool); row["median_moving_km"] = round(float(np.median(e[mv])), 1) if mv.any() else ""
            row["outputs"] = ";".join(x for x in (f"exp_{win}_{run}.npz", f"detail_x_{win}_{run}.npz", f"detail_x_{win}_{run}_gm.npz") if os.path.exists(os.path.join(O, x))); break
    ep = os.path.join(O, f"exp_{win}_{run}.npz")
    if os.path.exists(ep):                       # model terms actually fitted: from the saved unit names
        u = [str(x) for x in np.load(ep, allow_pickle=True)["units"]]; tl = sorted(set(re.sub(r"\s*\d+$|\s*\(.*?\)", "", x) for x in u))
        row["data"] += ";terms:" + ",".join(tl)[:300]
    rows.append(row)
for p in sorted(glob.glob(os.path.join(O, "detail_x_*_mc_*.npz"))):   # ML runs: name encodes model, inputs, horizon
    b = os.path.basename(p)[9:-4]; win, run = b.split("_", 1); z = np.load(p, allow_pickle=True); e = z["err"]
    rows.append(dict(script="models_compare.py", win=win, run=run, data="fixes.parquet" + (";seaice" if "plus" in run else ""), forecasts=len(e),
                     median_all_km=round(float(np.median(e)), 1), in90=round(float(np.mean(z["d2"] <= 4.605)), 3) if np.isfinite(z["d2"]).any() else "",
                     outputs=os.path.basename(p), source="backfill"))
with open(os.path.join(O, "runs_backfill.tsv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, COLS, delimiter="\t"); w.writeheader(); [w.writerow({c: r.get(c, "") for c in COLS}) for r in rows]
n_args = sum(bool(r.get("args")) and not r["args"].startswith("[") for r in rows)
print(f"backfilled {len(rows)} runs ({sum(r['script'] == 'experiments.py' for r in rows)} SFI, {sum(r['script'] != 'experiments.py' for r in rows)} ML); command line recovered for {n_args}")
