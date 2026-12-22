# stage32_female.py - log rows 141, 144. Re-run of the FEMALE half of stage32 (Shiu signs, H28; design of row 138) with
# the calibration fix fixed in row 141, because the first female calibration interpolated across a jump in firing
# (0 Hz at drive -5.08, 14.1 Hz at -2.39) and the "matched" brain was silent.
# Calibration rule (row 141): 20-s healthy runs (late half) of the real brain with Shiu signs on a fine grid of drives
#   -4.8, -4.5, -4.2, -3.9, -3.6, -3.3, -3.0, -2.7 (plus the earlier points -5.077 and -2.392 for reference). The drive is
#   interpolated only between two NEIGHBOURING grid points that bracket 11.10 Hz and both fire (> 1 Hz, no block).
#   The chosen drive is then checked with one more healthy run: accepted if the rate is within 1 Hz of 11.10 Hz.
#   If not, up to 2 bisection steps inside the bracket, each checked the same way. If no checked drive gives
#   11.10 +- 1 Hz, NO death runs: female H28 is reported as "NOT VALID: no stable state near the healthy rate".
#   (A grid point already within 1 Hz of the target counts as checked.)
# Death runs (only after an accepted check): real (noise seed 0) + degree-preserving rewirings 1, 2 at that drive.
# H28 (row 138): in BOTH sexes the real brain dies after both rewired brains and the gap is >= 2 s. The male half is
# taken from the original stage32 folder (drive 1.431, check: 12.61 Hz at 1.418; gap 10.5 s; row 141).
# Usage: python stage32_female.py   Env: STAGE32_WORKERS (default 5), STAGE32_SCALE.
import glob
import json
import os
import time

import numpy as np
import pandas as pd

import runner
import stage16
import stage21
import stage32

TARGET = 11.10
GRID = [-4.8, -4.5, -4.2, -3.9, -3.6, -3.3, -3.0, -2.7]
PRIOR = [(-5.077, 1.4362e-05), (-2.392, 14.0772)]           # original stage32 calibration (reference only)


def log(*a):
    print(*a, flush=True)


def accept(r):
    return r["blocked_end"] == 0 and abs(r["rate_hz"] - TARGET) <= 1.0


def calibrate(out):
    rows = stage32.pool([dict(sex="female", drive=d) for d in GRID], stage32.calib_one)
    c = pd.DataFrame(rows).sort_values("drive")
    c.to_csv(os.path.join(out, "calibration_female.csv"), index=False)
    log(c.round(3).to_string(index=False))
    ok = c[c.apply(accept, axis=1)]
    if len(ok):
        best = ok.iloc[int(np.argmin(np.abs(ok.rate_hz.values - TARGET)))]
        log(f"  grid point {best.drive} already within 1 Hz ({best.rate_hz:.2f} Hz) -> accepted")
        return float(best.drive), c
    x, y, b = c.drive.values, c.rate_hz.values, c.blocked_end.values
    br = None
    for i in range(len(x) - 1):
        if b[i] == 0 and b[i + 1] == 0 and min(y[i], y[i + 1]) > 1.0 and min(y[i], y[i + 1]) <= TARGET <= max(y[i], y[i + 1]):
            br = (x[i], y[i], x[i + 1], y[i + 1])
            break
    if br is None:
        log("  no neighbouring firing grid points bracket 11.10 Hz -> no stable state near the healthy rate")
        return None, c
    lo, ylo, hi, yhi = br
    checks = []
    for step in range(3):
        d = float(lo + (TARGET - ylo) * (hi - lo) / (yhi - ylo)) if step == 0 else float((lo + hi) / 2)
        r = stage32.pool([dict(sex="female", drive=round(d, 4))], stage32.calib_one)
        if not r:
            break
        r = r[0]
        checks.append(r)
        log(f"  check {step + 1}: drive {d:.4f} -> {r['rate_hz']:.2f} Hz (blocked {r['blocked_end']:.3f})")
        if accept(r):
            pd.DataFrame(checks).to_csv(os.path.join(out, "calibration_female_checks.csv"), index=False)
            return d, c
        if r["blocked_end"] == 0 and r["rate_hz"] > 1.0:     # stay inside the firing bracket
            if (r["rate_hz"] < TARGET) == (ylo < TARGET):
                lo, ylo = d, r["rate_hz"]
            else:
                hi, yhi = d, r["rate_hz"]
        else:                                                # silent or blocked: move toward the firing side
            if ylo > yhi:
                hi = d
            else:
                lo = d
    pd.DataFrame(checks).to_csv(os.path.join(out, "calibration_female_checks.csv"), index=False)
    log("  no checked drive within 1 Hz of 11.10 Hz -> no stable state near the healthy rate")
    return None, c


def male_from_original():
    c = [f for f in sorted(glob.glob(os.path.join(runner.OUT_DIR, "*_v11_stage32"))) if "smoke" not in f]
    for f in reversed(c):
        p = os.path.join(f, "verdict.json")
        if os.path.exists(p):
            v = json.load(open(p))
            if isinstance(v.get("male"), dict) and "gap" in v["male"]:
                return f, v["male"]
    return None, None


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage32female")
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== female calibration on a fine grid (Shiu signs, real wiring; rule of log row 141) ===")
    drive, _ = calibrate(out)
    v = {}
    if drive is None:
        v["female"] = "NOT VALID: no stable state near the healthy rate (11.10 +- 1 Hz)"
    else:
        with open(os.path.join(out, "drive_female.json"), "w") as f:
            json.dump({"female": drive}, f)
        p = {**stage16.FROZEN, **stage16.SEX["female"], "TONIC_MEAN": drive}
        jobs = [dict(name="female_shiu_R", sex="female", kind="real", out=out, overrides=dict(p))]
        for k in (1, 2):
            jobs.append(dict(name=f"female_shiu_Wdeg{k}", sex="female", kind="rewired", out=out,
                             overrides=dict(p, SHUFFLE_CONN=True, SHUFFLE_MODE="degree", SHUFFLE_SEED=k)))
        log(f"\n=== female death runs at drive {drive:.4f} ===")
        res = stage32.pool(jobs, stage32.death_one)
        runner.save_summary(pd.DataFrame(res), os.path.join(out, "summary.csv"))
        meas = []
        for r in res:
            if r.get("status") == "ok":
                g40, slope = stage21.gain(out, r["tag"])
                meas.append(dict(kind=r["kind"], run=r["tag"], t50_s=r.get("t50_s"),
                                 rate_pre_hz=r.get("rate_pre_mean_hz"), rate_at_m40=g40, slope_hz_per_mV=slope))
        md = pd.DataFrame(meas)
        md.to_csv(os.path.join(out, "measures.csv"), index=False)
        log(md.round(3).to_string(index=False) if len(md) else "(none)")
        rl = md[md.kind == "real"]["t50_s"].astype(float).values if len(md) else np.array([])
        rw = md[md.kind == "rewired"]["t50_s"].astype(float).values if len(md) else np.array([])
        rl, rw = rl[np.isfinite(rl)], rw[np.isfinite(rw)]
        if len(rl) != 1 or len(rw) != 2:
            v["female"] = dict(incomplete=True, n_real=int(len(rl)), n_rewired=int(len(rw)))
        else:
            gap = float(rl.mean() - rw.mean())
            v["female"] = dict(drive=round(drive, 4), real=round(float(rl.mean()), 2),
                               rewired=[round(float(x), 2) for x in rw], gap=round(gap, 2),
                               real_after_all=bool(rl.min() > rw.max()), frozen_gap=6.73,
                               pass_=bool(rl.min() > rw.max() and gap >= 2.0))
    mf, vm = male_from_original()
    v["male"] = dict(vm, source=mf) if vm else "MISSING"
    fem, mal = v["female"], v["male"]
    if isinstance(fem, str):
        v["H28"] = "female NOT VALID (no stable state); male " + (
            "PASS" if isinstance(mal, dict) and mal.get("real_after_all") and mal.get("gap", 0) >= 2 else "see male")
    elif fem.get("incomplete") or not isinstance(mal, dict):
        v["H28"] = "INCOMPLETE"
    else:
        ok_m = bool(mal.get("real_after_all") and mal.get("gap", 0) >= 2.0)
        v["H28"] = "PASS" if (fem["pass_"] and ok_m) else "FAIL"
    log("\n=== verdict (H28, row 138; female calibration rule row 141) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage32 female re-run finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage32 female re-run started", time.strftime("%Y-%m-%d %H:%M"))
    main()
