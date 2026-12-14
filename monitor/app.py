"""Live run monitor (FastAPI). Open http://localhost:8790.

Reads the run logs in OUT_DIR (stage, chunk and search lines from SFI's opt-in progress logger, plus the
iceberg script's own lines), the machine's CPU, RAM and power (psutil), and where each running job is
(py-spy call stack, sampled every 15 s in a background thread so requests stay fast).
Usage: uv run --no-project --python 3.13 --with fastapi --with uvicorn --with psutil python -I app.py OUT_DIR PY_SPY
"""
import asyncio, glob, os, re, subprocess, sys, threading, time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import psutil
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse

OUT, SPY = sys.argv[1], sys.argv[2]
HERE = Path(__file__).parent
JOBS = ("underdamped.py", "pastis_bench.py", "score_pastis.py", "fit_forces.py", "pytest")
WHERE = [("compute_force_error", "fit: error step"), ("longrun", "fit: error step"), ("sparsify", "model selection (PASTIS)"),
         ("beam.py", "model selection (PASTIS)"), ("infer_force_linear", "fit: force"), ("infer_diffusion", "fit: noise"),
         ("score", "scoring forecasts"), ("simulate", "simulating")]
PROG = re.compile(r"^progress: (.+?) \| (.+)$")

history: deque = deque(maxlen=300)          # one sample every 2 s: the last 10 min
spy: dict = {}                              # pid -> {"stage", "frames", "at"}


def sample():
    vm = psutil.virtual_memory()
    history.append({"t": time.time(), "cpu": psutil.cpu_percent(), "ram": vm.percent})


def spy_loop():
    while True:
        for j in jobs(cpu=False):
            if j["job"] == "pytest":
                continue
            try:
                txt = subprocess.run([SPY, "dump", "--pid", str(j["pid"])], capture_output=True, text=True, timeout=30).stdout
            except Exception as e:
                txt = f"py-spy: {e}"
            low = txt.lower()
            frames = [l.strip().split(" (")[0] + "  " + l.strip().rsplit("\\", 1)[-1].rstrip(")")
                      for l in txt.splitlines() if ("\\SFI\\" in l or "/SFI/" in l or "scripts" in l) and "(" in l]
            spy[j["pid"]] = {"stage": next((s for k, s in WHERE if k.lower() in low), "other"), "frames": frames[:5], "at": time.time()}
        time.sleep(15)


def jobs(cpu=True):
    out = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
        cmd = " ".join(p.info["cmdline"] or [])
        job = next((j for j in JOBS if j in cmd), None)
        if not job or "python" not in (p.info["name"] or "").lower():
            continue
        try:
            mem = p.memory_info().rss / 2**30
            if mem < 0.1:               # the venv launcher that starts the real interpreter
                continue
            c = p.cpu_percent(interval=0.1) / psutil.cpu_count() if cpu else 0.0
            th = p.num_threads()
        except psutil.Error:
            continue
        out.append({"pid": p.info["pid"], "job": job, "args": cmd.split(job, 1)[1].strip(), "age": time.time() - p.info["create_time"],
                    "cpu": c, "mem": mem, "threads": th, **{k: v for k, v in spy.get(p.info["pid"], {}).items() if k != "at"}})
    return out


def parse_run(path, any_job):
    lines = [l.rstrip() for l in open(path, encoding="utf-8", errors="replace") if l.strip()]
    stages, order, cur, chunk, gen = {}, [], None, {}, None
    for l in lines:
        m = PROG.match(l)
        if not m:
            continue
        name, rest = m.groups()
        if rest == "start":
            if name not in stages:
                order.append(name); stages[name] = {"label": name, "state": "running", "secs": None, "runs": 0}
            stages[name]["state"] = "running"; stages[name]["runs"] += 1; cur = name; chunk.pop(name, None)
        elif rest.startswith("done"):
            s = stages.setdefault(name, {"label": name, "state": "done", "secs": None, "runs": 1})
            s["state"] = "done"; s["secs"] = (s["secs"] or 0) + float(rest.split("|")[1].strip()[:-1])
        elif rest.startswith("chunk"):
            parts = [x.strip() for x in rest.split("|")]
            i, n = map(int, parts[0].split()[1].split("/"))
            prev = chunk.get(name)
            passes = (prev["pass"] + (1 if i < prev["i"] or (prev["i"] == prev["n"] and i <= prev["i"]) else 0)) if prev else 1
            chunk[name] = {"i": i, "n": n, "secs": float(parts[1][:-1]), "pass": passes}
        elif rest.startswith("generation"):
            parts = [x.strip() for x in rest.split("|")]
            size, mx = map(int, parts[1].split()[1].split("/"))
            gen = {"generation": int(parts[0].split()[1]), "size": size, "max": mx, "info": float(parts[2].split()[-1])}
    text = "\n".join(lines)
    get = lambda pat, g=1: (lambda m: m.group(g) if m else None)(re.search(pat, text, re.M))
    res = re.search(r"^underdamped v0 4-day mean: err\s+([\d.]+)\s+in50 (\d+)%\s+in90 (\d+)%", text, re.M)
    crashed = "Traceback" in text
    running = bool(any_job) and not res and not crashed and time.time() - os.path.getmtime(path) < 3 * 3600
    for s in stages.values():
        if s["state"] == "running" and not running:
            s["state"] = "stopped"
    active = next((n for n in reversed(order) if stages[n]["state"] == "running"), None)
    prog = None
    if active and active in chunk:
        c = chunk[active]
        prog = {**c, "stage": active, "eta": c["secs"] / c["i"] * (c["n"] - c["i"]) if c["i"] else None}
    pastis_kept = re.search(r"^PASTIS (\d+)s: kept (\d+) of (\d+)", text, re.M)
    return {
        "name": Path(path).stem[4:], "mtime": os.path.getmtime(path), "running": running, "crashed": crashed,
        "terms": int(get(r"-> (\d+) terms") or 0) or None, "fit_secs": float(get(r"^fit (\d+)s") or 0) or None,
        "stages": [stages[n] for n in order], "active": active, "progress": prog, "search": gen,
        "pastis": {"secs": int(pastis_kept.group(1)), "kept": int(pastis_kept.group(2)), "of": int(pastis_kept.group(3))} if pastis_kept else None,
        "result": {"err": float(res.group(1)), "in50": int(res.group(2)), "in90": int(res.group(3))} if res else None,
        "note": (get(r"UserWarning: (force Gram: [^\n]{0,160})") or None),
        "tail": [l for l in lines if not l.startswith("progress:") and "Warning" not in l and "warnings.warn" not in l][-4:],
    }


@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=spy_loop, daemon=True).start()
    async def loop():
        while True:
            await asyncio.to_thread(sample); await asyncio.sleep(2)
    task = asyncio.create_task(loop())
    yield
    task.cancel()


app = FastAPI(title="Run monitor", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(HERE / "index.html")


@app.get("/api/status")
def status():
    J = jobs()
    vm, bat = psutil.virtual_memory(), psutil.sensors_battery()
    files = sorted(glob.glob(os.path.join(OUT, "run_*.log")), key=os.path.getmtime, reverse=True)
    runs = [parse_run(f, J if i == 0 else None) for i, f in enumerate(files)]
    return {
        "now": time.time(),
        "machine": {"cpu": psutil.cpu_percent(), "cores": psutil.cpu_percent(percpu=True), "ram_used": vm.used / 2**30,
                    "ram_total": vm.total / 2**30, "ram_free": vm.available / 2**30,
                    "power": None if bat is None else {"plugged": bat.power_plugged, "percent": bat.percent,
                                                        "secsleft": bat.secsleft if bat.secsleft > 0 else None}},
        "history": list(history), "jobs": J, "runs": runs,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8790, log_level="warning")
