"""Mine Claude Code transcripts for experiment runs: every experiments.py / models_compare.py command line, and every analysis script run.
Writes out/forces/runs_from_sessions.tsv (time, session, script, win, run, args) and prints a per-script summary.
Usage: mine_sessions.py OUT_DIR TRANSCRIPT.jsonl..."""
import sys, os, re, json, csv, collections
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
O = sys.argv[1]; rows = []; scripts = collections.defaultdict(lambda: [0, "", ""])
RX = re.compile(r"experiments\.py\s+\S*out/forces\S*\s+([A-Za-z0-9_\$\{\}]+)\s+([^\n>&|;\`]*)")
RM = re.compile(r"models_compare\.py\s+\S*out/forces\S*\s+([A-Z])\s+([^\n>&|;\`]*)")
RS = re.compile(r"(?:python|PY\}?|UV\w*\}?)[^\n]{0,80}?\b([a-z_0-9]+\.py)\b")
for f in sys.argv[2:]:
    sid = os.path.basename(f)[:8]
    for line in open(f, encoding="utf-8", errors="replace"):
        if '"tool_use"' not in line: continue
        try: d = json.loads(line)
        except Exception: continue
        ts = d.get("timestamp", "")[:16]
        for c in d.get("message", {}).get("content", []):
            if not isinstance(c, dict) or c.get("type") != "tool_use": continue
            inp = c.get("input", {}); txt = "\n".join(str(v) for v in inp.values() if isinstance(v, str))
            for m in RX.finditer(txt):
                name, a = m.group(1), m.group(2).strip()
                win = re.search(r"win=(\w+)", a); rows.append(dict(time=ts, session=sid, script="experiments.py", win=win.group(1) if win else "", run=name, args=a[:400]))
            for m in RM.finditer(txt):
                rows.append(dict(time=ts, session=sid, script="models_compare.py", win=m.group(1), run="", args=m.group(2).strip()[:400]))
            for m in RS.finditer(txt):
                s = scripts[m.group(1)]; s[0] += 1; s[1] = s[1] or ts; s[2] = ts
with open(os.path.join(O, "runs_from_sessions.tsv"), "w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, ["time", "session", "script", "win", "run", "args"], delimiter="\t"); w.writeheader(); w.writerows(rows)
lit = [r for r in rows if r["script"] == "experiments.py" and "$" not in r["run"] and "{" not in r["run"]]
print(f"{len(rows)} run commands ({len(lit)} experiments.py with a literal name, {len({r['run'] for r in lit})} distinct); per session:", collections.Counter(r["session"] for r in rows))
print("scripts run (count, first, last):")
for k, (n, a, b) in sorted(scripts.items(), key=lambda x: x[1][1]): print(f"  {k:28s} {n:4d}  {a}  {b}")
