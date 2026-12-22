# stage36.py - log row 149. Frozen model v11. PC is NOT shut down. Run AFTER stage35 has finished.
# =====================================================================================================================
# H31 - DOES THE PROTECTION NEED GABAergic INHIBITION? The paper proposes (Discussion 4.1, a hypothesis) that the real
# wiring holds firing down because inhibition is recruited in step with excitation. H10 already showed that making
# glutamate neutral, with the drive lowered to restore the healthy rate, left the gap (8.2 / 11.1 s). GABA was never
# touched. Here every synapse made by a GABAergic neuron is scaled to 0.5 of its frozen weight (halving, not
# silencing: a silenced network runs away, cf. break_loops). The drive is re-tuned (rule D, as stage23) so the REAL
# brain fires at its frozen steady healthy rate (female 11.10 Hz, male 12.64 Hz; 20-s healthy runs, mean of the late
# half, linear interpolation, up to 4 extra rounds, drive bounds -3 to 10 mV, no neuron blocked). Rewired brains use
# the same drive. Control: GABA weights intact at that same drive, so the drive change and the GABA change are
# separated (as the weight-only control of H10).
# Death runs per sex: GABA x0.5 real seed0 + Wdeg1, Wdeg2; control real seed0 + Wdeg1, Wdeg2 (12 runs in all).
# H31 (fixed BEFORE the run, log row 149): ratio = gap(GABA x0.5) / gap(control), gap = real t50 - mean rewired t50.
#   ratio <= 0.67 in BOTH sexes -> weakening GABAergic inhibition removes a third or more of the protection
#   (supports the inhibition-recruitment proposal). ratio >= 0.67 in both -> the protection does not need full-strength
#   GABAergic inhibition. Otherwise mixed, reported per sex. Not interpreted if gap(control) < 1 s.
#   NOT RUN for a sex whose calibration fails (target not bracketed). INCOMPLETE unless all 6 runs of a sex finished.
# Reported without threshold: calibrated drive, healthy rates, pre-anoxia rate, firing at -40 mV and slope per run.
# Small outputs only. Env: STAGE36_SCALE, STAGE36_WORKERS, STAGE36_SEXES.
import importlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import sparse

import runner
import stage16
import stage21
import stage22

MODEL = "death_v11"
SCALE = float(os.environ.get("STAGE36_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE36_WORKERS", "5"))
SEXES = os.environ.get("STAGE36_SEXES", "female,male").split(",")
GABA_FACTOR = 0.5
CAL_MS = 20000.0
TARGET = {"female": 11.10, "male": 12.64}
D_LO, D_HI = -3.0, 10.0


def log(*a):
    print(*a, flush=True)


def gaba_scale(m, factor):
    """Scale every synapse whose sender is GABAergic by `factor` (after any rewiring: weights follow the sender)."""
    orig = m.build_network

    def build(meta, conn):
        idx, W, sign, coords, N = orig(meta, conn)
        nt = meta["nt_type"].fillna("UNK").values
        s = np.ones(N, dtype=np.float32)
        s[nt == "GABA"] = factor
        W = (W @ sparse.diags(s)).tocsr().astype(np.float32)
        print(f"  GABA x{factor}: {int((nt == 'GABA').sum()):,} GABAergic neurons scaled", flush=True)
        return idx, W, sign, coords, N
    m.build_network = build
    return orig


def calib_one(job):
    time.sleep(job.pop("stagger", 0))
    m = stage22.fresh(job["sex"], {"TONIC_MEAN": job["value"]})
    orig = gaba_scale(m, GABA_FACTOR)
    try:
        meta, conn = runner._load(m)
        W, coords, N, vuln, L = runner._prepare(m, meta, conn, 0)
        m.RUN_MODE = "healthy"
        dur = CAL_MS * SCALE
        r = m.simulate(W, N, vuln, L, 1e12, dur)
    finally:
        m.build_network = orig
        m._GEOM_CACHE.clear()
    late = r["t"] >= dur / 2
    return dict(sex=job["sex"], value=job["value"], rate_hz=float(r["active"][late].mean() / (m.DT / 1000.0)),
                blocked_end=float(r["blocked"][-1]), K_max=float(r["K_max"].max()))


def death_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner.RUN_HEALTHY = False
    runner._DATA.clear()
    runner.T_ANOX_MS = 2000.0
    runner.DEATH_MS = 90000.0 * SCALE
    m = importlib.import_module(MODEL)
    m._GEOM_CACHE.clear()
    orig = gaba_scale(m, GABA_FACTOR) if job["gaba"] else None
    ov = dict(job["overrides"])
    ov["SAVE_PROBES_TO"] = os.path.join(job["out"], f"probes_{job['name']}_seed0.npz")
    try:
        r = runner.run_condition(dict(name=job["name"], seed=0, overrides=ov, out=job["out"]))
    finally:
        if orig is not None:
            m.build_network = orig
        m._GEOM_CACHE.clear()
    r.update(sex=job["sex"], group=job["group"], kind=job["kind"])
    return r


def pool(jobs, fn):
    res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(fn, dict(j, stagger=45 * (i % N_WORKERS) * min(SCALE * 10, 1))): j for i, j in enumerate(jobs)}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                r = fu.result()
            except Exception as e:
                log(f"  ERROR in {j.get('name', j)}: {e!r}")
                continue
            res.append(r)
            if "rate_hz" in r:
                log(f"  {r['sex']}: drive {r['value']:.4f} mV -> {r['rate_hz']:.2f} Hz "
                    f"(blocked {r['blocked_end']:.3f}, K max {r['K_max']:.2f})")
            else:
                log(f"  {r.get('tag')} ({r.get('status')}, t50 {r.get('t50_s')})")
    return res


def calibrate(out):
    d0 = {s: stage16.SEX[s]["TONIC_MEAN"] for s in SEXES}
    rows = pool([dict(sex=s, value=round(d0[s] + d, 4)) for s in SEXES for d in (-0.5, -1.5, -3.0)], calib_one)
    found = {}
    for rnd in range(4):
        c = pd.DataFrame(rows)
        todo = []
        for s in SEXES:
            if s in found:
                continue
            cs = c[(c.sex == s) & (c.blocked_end == 0)].sort_values("value")
            x, y = cs.value.values, cs.rate_hz.values
            if len(x) >= 2 and y.min() <= TARGET[s] <= y.max():
                o = np.argsort(y)
                found[s] = float(np.interp(TARGET[s], y[o], x[o]))
                continue
            if len(x) >= 2:
                k = np.argsort(np.abs(y - TARGET[s]))[:2]
                (x1, x2), (y1, y2) = x[k], y[k]
                g = x1 + (TARGET[s] - y1) * (x2 - x1) / (y2 - y1) if y2 != y1 else x1
            else:
                g = (float(x.min()) if len(x) else d0[s]) - 1.0
            todo += [dict(sex=s, value=float(np.clip(round(g + d, 4), D_LO, D_HI))) for d in (-0.3, 0.3)]
        if not todo:
            break
        log(f"  round {rnd + 2}: {todo}")
        rows += pool(todo, calib_one)
    pd.DataFrame(rows).to_csv(os.path.join(out, "calibration.csv"), index=False)
    log(f"  calibrated drives: { {s: round(v, 4) for s, v in found.items()} }")
    for s in SEXES:
        if s not in found:
            log(f"  NOT CALIBRATED: {s} (target not bracketed) -> no death runs")
    return found


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage36" + ("_smoke" if SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== calibration: GABA x{GABA_FACTOR}, real wiring, drive re-tuned to the frozen healthy rate ===")
    found = calibrate(out)
    with open(os.path.join(out, "calibrated.json"), "w") as f:
        json.dump(found, f, indent=1)
    jobs = []
    for s, drive in found.items():
        p = {**stage16.FROZEN, **stage16.SEX[s], "TONIC_MEAN": round(drive, 4)}
        for gaba, grp in ((True, "gaba05"), (False, "control")):
            jobs.append(dict(name=f"{s}_{grp}_R", sex=s, group=grp, kind="real", gaba=gaba, out=out, overrides=dict(p)))
            for k in (1, 2):
                jobs.append(dict(name=f"{s}_{grp}_Wdeg{k}", sex=s, group=grp, kind="rewired", gaba=gaba, out=out,
                                 overrides=dict(p, SHUFFLE_CONN=True, SHUFFLE_MODE="degree", SHUFFLE_SEED=k)))
    jobs.sort(key=lambda j: j["sex"] != "male")
    log(f"\n=== death runs: {len(jobs)} ===")
    res = pool(jobs, death_one)
    df = pd.DataFrame(res)
    runner.save_summary(df, os.path.join(out, "summary.csv"))
    rows = []
    for r in res:
        g40, slope = stage21.gain(out, r.get("tag")) if r.get("status") == "ok" else (np.nan, np.nan)
        rows.append(dict(sex=r["sex"], group=r["group"], kind=r["kind"], run=r.get("tag"), status=r.get("status"),
                         t50_s=r.get("t50_s"), rate_pre_hz=r.get("rate_pre_mean_hz"), rate_m40_hz=g40,
                         slope_hz_per_mV=slope))
    md = pd.DataFrame(rows)
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs ===")
    log(md.round(3).to_string(index=False) if len(md) else "(none)")

    v, calls = {"drive": {s: round(x, 4) for s, x in found.items()}}, []
    for s in SEXES:
        if s not in found:
            v[s] = "NOT RUN (calibration failed)"
            calls.append("NOT RUN")
            continue
        gaps, ok = {}, True
        for grp in ("gaba05", "control"):
            sd = md[(md.sex == s) & (md.group == grp) & (md.status == "ok")]
            rl = sd[sd.kind == "real"]["t50_s"].astype(float).values
            rw = sd[sd.kind == "rewired"]["t50_s"].astype(float).values
            rl, rw = rl[np.isfinite(rl)], rw[np.isfinite(rw)]
            if len(rl) != 1 or len(rw) != 2:
                ok = False
                continue
            gaps[grp] = dict(real=round(float(rl[0]), 2), rewired=[round(float(x), 2) for x in rw],
                             gap=round(float(rl[0] - rw.mean()), 2))
        if not ok:
            v[s] = dict(incomplete=True, **gaps)
            calls.append(None)
            continue
        gc = gaps["control"]["gap"]
        ratio = gaps["gaba05"]["gap"] / gc if gc != 0 else np.nan
        v[s] = dict(**gaps, ratio=round(float(ratio), 3), interpretable=bool(gc >= 1.0))
        calls.append("uninterpretable" if gc < 1.0 else ("low" if ratio <= 0.67 else "high"))
    v["H31"] = ("INCOMPLETE" if any(c is None for c in calls) else
                "NOT RUN for some sex" if "NOT RUN" in calls else
                "NOT INTERPRETED (control gap < 1 s)" if "uninterpretable" in calls else
                "SUPPORTED: ratio <= 0.67 in both sexes" if all(c == "low" for c in calls) else
                "NOT SUPPORTED: ratio >= 0.67 in both sexes" if all(c == "high" for c in calls) else
                "MIXED (see per-sex ratios)")
    log("\n=== verdict (H31 fixed before the run) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage36 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage36 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
