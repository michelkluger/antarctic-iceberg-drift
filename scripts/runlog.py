"""One line per run in out/forces/runs.tsv: when, script, window, run name, all arguments, data used, sizes, headline scores, output files.
Called at the end of experiments.py and models_compare.py; never raises (a logging problem must not kill a finished run)."""
import csv, os, sys, time
COLS = ["time", "script", "win", "run", "args", "data", "train_to", "test_years", "forecasts", "median_all_km", "median_moving_km", "in90", "outputs", "source"]
def log_run(out_dir, **kw):
    try:
        p = os.path.join(out_dir, "runs.tsv"); new = not os.path.exists(p)
        row = {c: kw.get(c, "") for c in COLS}; row["time"] = row["time"] or time.strftime("%Y-%m-%d %H:%M"); row["source"] = row["source"] or "live"
        with open(p, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, COLS, delimiter="\t")
            if new: w.writeheader()
            w.writerow(row)
    except Exception as e:
        print("runlog: could not log this run:", e, file=sys.stderr)
