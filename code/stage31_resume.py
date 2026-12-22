# stage31_resume.py - log row 144. Finishes stage31 (log rows 133, 137) in its EXISTING run folder after the PC was
# turned off on 17 Nov. Same design, same leak calibration (leak_fit.json of that folder), same 18 death runs; a run is
# skipped if its row_<name>_seed0.json exists with status "ok". Runs that were cut off (no row file) are run again from
# the start (they are deterministic: same seeds and settings). Verdicts come from reanalyse_29_31.py (completeness
# flag, brain-only first SD), with the H26 / H27 reading rules fixed in row 133.
# Usage: python stage31_resume.py [runs\<folder>_v11_stage31]   (default: newest non-smoke *_v11_stage31)
# Env: STAGE31_WORKERS (default 5), STAGE31_DRY=1 (list the missing runs only).
import glob
import json
import os
import sys
import time

import pandas as pd

import runner
import stage31
import reanalyse_29_31


def log(*a):
    print(*a, flush=True)


def done(out, name):
    p = os.path.join(out, f"row_{name}_seed0.json")
    if not os.path.exists(p):
        return False
    try:
        with open(p) as f:
            return json.loads(f.read().replace("NaN", "null")).get("status") == "ok"
    except Exception:
        return False


def main():
    if len(sys.argv) > 1:
        out = sys.argv[1]
    else:
        c = [f for f in sorted(glob.glob(os.path.join(runner.OUT_DIR, "*_v11_stage31"))) if "smoke" not in f]
        out = c[-1]
    with open(os.path.join(out, "leak_fit.json")) as f:
        leak_fit = json.load(f)
    log(f"-> {out}\n   leak fit (from the original calibration): {leak_fit}")
    jobs = stage31.death_jobs(out, leak_fit)
    todo = [j for j in jobs if not done(out, j["name"])]
    log(f"   {len(jobs) - len(todo)} of {len(jobs)} runs already finished; running {len(todo)}:")
    for j in todo:
        log(f"     {j['name']}")
    if os.environ.get("STAGE31_DRY") == "1":
        return
    t0 = time.time()
    res = stage31.pool(todo, stage31.death_one) if todo else []
    if res:
        runner.save_summary(pd.DataFrame(res), os.path.join(out, f"summary_resume_{time.strftime('%Y%m%d_%H%M')}.csv"))
    log("\n=== official verdicts (reanalyse_29_31.py; reading rules of log row 133) ===")
    reanalyse_29_31.main(out)
    log(f"\nstage31 resume finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage31 resume started", time.strftime("%Y-%m-%d %H:%M"))
    main()
