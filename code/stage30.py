# stage30.py - log row 129. Frozen model v11. PC is NOT shut down.
# =====================================================================================================================
# The most specific claim (E-I loop connections protect about twice as much as other E-I connections at matched rate,
# and the advantage stays when loop pairs are shuffled among the same neurons) rests on ONE rewiring per control and
# sex (seed 1; H15, H17-H19). This stage repeats all four rate-matched loop controls with two more rewirings each
# (seeds 2 and 3), giving three rewirings per control and sex:
#   keep     : keep_loops (death_v11 SHUFFLE_MODE keep_loops)                          - stage26, H15
#   keepEI   : non-loop E-I connections, same synapse total as the loops              - stage26, H17
#   keepEIs  : one non-loop E-I connection per loop connection, same direction/count  - stage27, H18
#   keepShuf : loop connections among their own neurons, pairs shuffled               - stage28, H19
# break_loops (H16) is not repeated: it failed because no stable state exists near the healthy rate, which a new
# rewiring does not change.
# Each variant and rewiring is driven to the real steady healthy rate (female 11.10, male 12.64 Hz; 20-s healthy
# runs, late half, interpolation), starting from the seed-1 matched drive +- 0.3 mV, then one death run.
# Recovery R = (t50 - t50 rate-matched rewired) / (t50 real - t50 rate-matched rewired), with the stage18 rate-matched
# rewired brains (WdegM1-3: female 15.36, male 15.60 s) and the stage16 real brains (20.51 / 22.71 s), as before.
# Seed-1 t50s (stages 26-28): keep 20.36 / 20.77, keepEI 18.01 / 18.69, keepEIs 17.71 / 18.25, keepShuf 20.07 / 20.88.
# Hypotheses fixed BEFORE the run (log row 129), per sex over the three rewirings:
#   H22 (replicates H15): mean keep_loops recovery >= 0.67 in BOTH sexes.
#   H23 (the loop advantage per rewiring): in BOTH sexes every keep_loops recovery exceeds every keepEI and every
#       keepEIs recovery (complete separation, 3 vs 3; one-sided Mann-Whitney p = 0.05 for each comparison).
#   H24 (replicates H19): g = (mean R_keepShuf - mean R_keepEIs) / (mean R_keep - mean R_keepEIs) >= 0.67 in BOTH
#       sexes, and every keepShuf recovery exceeds every keepEIs recovery.
#   The H17 / H18 reading rules are recomputed from the three-rewiring means and reported with their ranges.
# Governing rule (logged before the run, row 134): the original single-run outcomes of H15-H19 stand as recorded;
#   H22-H24 are new tests on three rewirings and are reported as such, even if a three-rewiring mean falls on the
#   other side of an H15-H19 threshold.
# Small outputs only. Env: STAGE30_SCALE, STAGE30_WORKERS, STAGE30_SEXES, STAGE30_SEEDS (default "2,3"), STAGE30_VARS.
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import runner
import stage16
import stage21
import stage26
import stage27
import stage28

MODEL = "death_v11"
SCALE = float(os.environ.get("STAGE30_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE30_WORKERS", "5"))
SEXES = os.environ.get("STAGE30_SEXES", "female,male").split(",")
SEEDS = [int(s) for s in os.environ.get("STAGE30_SEEDS", "2,3").split(",")]
VARS = os.environ.get("STAGE30_VARS", "keep,keepEI,keepEIs,keepShuf").split(",")
CAL_MS = 20000.0
TARGET = {"female": 11.10, "male": 12.64}
REAL16 = {"female": 20.51, "male": 22.71}
WDEGM18 = {"female": 15.36, "male": 15.60}
DRIVE1 = {("female", "keep"): 4.253, ("male", "keep"): 4.807, ("female", "keepEI"): 3.626, ("male", "keepEI"): 4.111,
          ("female", "keepEIs"): 3.583, ("male", "keepEIs"): 4.059, ("female", "keepShuf"): 4.182,
          ("male", "keepShuf"): 4.748}
T50_SEED1 = {("female", "keep"): 20.36, ("male", "keep"): 20.77, ("female", "keepEI"): 18.01, ("male", "keepEI"): 18.69,
             ("female", "keepEIs"): 17.71, ("male", "keepEIs"): 18.25, ("female", "keepShuf"): 20.065,
             ("male", "keepShuf"): 20.875}
CONN_FN = {"keepEI": stage26.keep_ei_conn, "keepEIs": stage27.keep_eis_conn, "keepShuf": stage28.keep_shuf_conn}


def log(*a):
    print(*a, flush=True)


def overrides(sex, var, drive, seed):
    p = {**stage16.FROZEN, **stage16.SEX[sex], "TONIC_MEAN": float(drive)}
    if var == "keep":
        p.update(SHUFFLE_CONN=True, SHUFFLE_MODE="keep_loops", SHUFFLE_SEED=seed)
    return p


def patch(m, job):
    orig = m.load_data
    if job["var"] not in CONN_FN:
        return orig
    fn, seed = CONN_FN[job["var"]], job["seed_rw"]

    def load():
        meta, conn = orig()
        return meta, fn(meta, conn, seed)
    m.load_data = load
    return orig


def calib_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner._DATA.clear()
    m = runner._fresh_module()
    for k, v in overrides(job["sex"], job["var"], job["drive"], job["seed_rw"]).items():
        setattr(m, k, v)
    m._GEOM_CACHE.clear()
    orig = patch(m, job)
    try:
        meta, conn = runner._load(m)
        W, coords, N, vuln, L = runner._prepare(m, meta, conn, 0)
        m.RUN_MODE = "healthy"
        dur = CAL_MS * SCALE
        r = m.simulate(W, N, vuln, L, 1e12, dur)
    finally:
        m.load_data = orig
        runner._DATA.clear()
    late = r["t"] >= dur / 2
    return dict(sex=job["sex"], var=job["var"], seed_rw=job["seed_rw"], drive=job["drive"],
                rate_hz=float(r["active"][late].mean() / (m.DT / 1000.0)),
                blocked_end=float(r["blocked"][-1]), K_max=float(r["K_max"].max()))


def death_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner.RUN_HEALTHY = False
    runner._DATA.clear()
    runner.T_ANOX_MS = 2000.0
    runner.DEATH_MS = 90000.0 * SCALE
    m = runner._fresh_module()
    m._GEOM_CACHE.clear()
    orig = patch(m, job)
    ov = dict(job["overrides"])
    ov["SAVE_PROBES_TO"] = os.path.join(job["out"], f"probes_{job['name']}_seed0.npz")
    try:
        r = runner.run_condition(dict(name=job["name"], seed=0, overrides=ov, out=job["out"]))
    finally:
        m.load_data = orig
        m._GEOM_CACHE.clear()
        runner._DATA.clear()
    r.update(sex=job["sex"], var=job["var"], seed_rw=job["seed_rw"])
    return r


def pool(jobs, fn):
    res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(fn, dict(j, stagger=45 * (i % N_WORKERS) * min(SCALE * 10, 1))): j
                for i, j in enumerate(jobs)}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                r = fu.result()
            except Exception as e:
                log(f"  ERROR in {j.get('name', j)}: {e!r}")
                continue
            res.append(r)
            if "rate_hz" in r:
                log(f"  {r['sex']} {r['var']} rewiring {r['seed_rw']}: drive {r['drive']:.3f} -> {r['rate_hz']:.2f} Hz "
                    f"(blocked {r['blocked_end']:.3f}, K max {r['K_max']:.2f})")
            else:
                log(f"  {r.get('tag')} ({r.get('status')}, t50 {r.get('t50_s')})")
    return res


def calibrate(out):
    keys = [(s, v, k) for s in SEXES for v in VARS for k in SEEDS]
    jobs = [dict(sex=s, var=v, seed_rw=k, drive=round(DRIVE1[(s, v)] + d, 3)) for s, v, k in keys for d in (-0.3, 0.3)]
    jobs.sort(key=lambda j: j["sex"] != "male")
    rows = pool(jobs, calib_one)
    found = {}
    for rnd in range(5):
        c = pd.DataFrame(rows)
        todo = []
        for key in keys:
            if key in found:
                continue
            s, v, k = key
            cs = c[(c.sex == s) & (c["var"] == v) & (c.seed_rw == k) & (c.blocked_end == 0)] if len(c) else c
            x, y = (cs.drive.values, cs.rate_hz.values) if len(cs) else (np.array([]), np.array([]))
            if len(x) >= 2 and y.min() <= TARGET[s] <= y.max():
                o = np.argsort(y)
                found[key] = float(np.interp(TARGET[s], y[o], x[o]))
                continue
            if rnd == 4:
                continue
            if len(x) < 2:
                base = x[0] if len(x) else DRIVE1[(s, v)]
                todo += [dict(sex=s, var=v, seed_rw=k, drive=round(base + d, 3)) for d in (-0.6, 0.6)]
                continue
            kk = np.argsort(np.abs(y - TARGET[s]))[:2]
            (x1, x2), (y1, y2) = x[kk], y[kk]
            gs = x1 + (TARGET[s] - y1) * (x2 - x1) / (y2 - y1) if y2 != y1 else x1 - 1.0
            todo += [dict(sex=s, var=v, seed_rw=k, drive=float(np.clip(round(gs + d, 3), -6, 12))) for d in (-0.2, 0.2)]
        if not todo:
            break
        log(f"  round {rnd + 2}: {[(t['sex'], t['var'], t['seed_rw'], t['drive']) for t in todo]}")
        rows += pool(todo, calib_one)
        pd.DataFrame(rows).to_csv(os.path.join(out, "calibration.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "calibration.csv"), index=False)
    log(f"  matched drives: { {f'{s}_{v}{k}': round(d, 3) for (s, v, k), d in found.items()} }")
    for key in keys:
        if key not in found:
            log(f"  NOT CALIBRATED: {key} -> no rate-matched death run")
    return found


def recovery(t50, sex):
    return (t50 - WDEGM18[sex]) / (REAL16[sex] - WDEGM18[sex])


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage30"
                       + ("_smoke" if SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== calibration ({len(SEXES)} sexes x {len(VARS)} variants x rewirings {SEEDS}) ===")
    found = calibrate(out)
    with open(os.path.join(out, "matched_drives.json"), "w") as f:
        json.dump({f"{s}_{v}{k}": d for (s, v, k), d in found.items()}, f, indent=1)
    jobs = [dict(name=f"{s}_{v}{k}M", sex=s, var=v, seed_rw=k, out=out, overrides=overrides(s, v, d, k))
            for (s, v, k), d in found.items()]
    jobs.sort(key=lambda j: j["sex"] != "male")
    log(f"\n=== death runs: {len(jobs)} ===")
    res = pool(jobs, death_one)
    runner.save_summary(pd.DataFrame(res), os.path.join(out, "summary.csv"))
    meas = []
    for r in res:
        if r.get("status") != "ok":
            continue
        g40, slope = stage21.gain(out, r["tag"])
        meas.append(dict(sex=r["sex"], var=r["var"], seed_rw=r["seed_rw"], run=r["tag"], t50_s=r.get("t50_s"),
                         recovery=recovery(float(r.get("t50_s") if r.get("t50_s") is not None else np.nan), r["sex"]), rate_pre_hz=r.get("rate_pre_mean_hz"),
                         rate_at_m40=g40, slope_hz_per_mV=slope))
    for (s, v), t in T50_SEED1.items():                     # seed-1 runs from stages 26-28
        if s in SEXES and v in VARS:
            meas.append(dict(sex=s, var=v, seed_rw=1, run=f"{s}_{v}1M (stage{26 if v in ('keep', 'keepEI') else 27 if v == 'keepEIs' else 28})",
                             t50_s=t, recovery=recovery(t, s)))
    md = pd.DataFrame(meas).sort_values(["sex", "var", "seed_rw"])
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs (seed 1 from stages 26-28) ===")
    log(md.round(2).to_string(index=False))

    v = {}
    R = {(s, var): np.array([]) for s in SEXES for var in ("keep", "keepEI", "keepEIs", "keepShuf")}
    for s in SEXES:
        for var in VARS:
            x = md[(md.sex == s) & (md["var"] == var)]["recovery"].astype(float).values
            R[(s, var)] = x
            v[f"{var}_{s}"] = dict(n=int(len(x)), recoveries=[round(float(y), 2) for y in x],
                                   mean=round(float(x.mean()), 2) if len(x) else None,
                                   sd=round(float(x.std(ddof=1)), 2) if len(x) > 1 else None)
    complete = all(len(R[(s, var)]) == 1 + len(SEEDS) for s in SEXES for var in ("keep", "keepEI", "keepEIs", "keepShuf"))

    def sep(a, b):
        return bool(len(a) and len(b) and a.min() > b.max())
    h22 = [bool(len(R[(s, "keep")]) and R[(s, "keep")].mean() >= 0.67) for s in SEXES]
    h23 = [sep(R[(s, "keep")], R[(s, "keepEI")]) and sep(R[(s, "keep")], R[(s, "keepEIs")]) for s in SEXES]
    h24 = []
    for s in SEXES:
        mn = lambda a: float(a.mean()) if len(a) else np.nan
        rl, rs, rh = mn(R[(s, "keep")]), mn(R[(s, "keepEIs")]), mn(R[(s, "keepShuf")])
        g = (rh - rs) / (rl - rs) if rl != rs else np.nan
        v[f"g_{s}"] = round(float(g), 2)
        h24.append(bool(np.isfinite(g) and g >= 0.67 and sep(R[(s, "keepShuf")], R[(s, "keepEIs")])))
        re_ = mn(R[(s, "keepEI")])
        f = (rs - re_) / (rl - re_) if rl != re_ else np.nan
        v[f"f_{s}"] = round(float(f), 2)
        v[f"H17_reading_{s}"] = ("general" if re_ >= 0.67 else "loop-specific" if re_ <= 0.33 else "partly general")
        v[f"H18_reading_{s}"] = ("strength explains most" if f >= 0.67 else "strength explains little" if f <= 0.33
                                 else "both")
    tag = "" if complete else " (INCOMPLETE: some runs missing)"
    v["H22"] = ("PASS" if all(h22) else "FAIL") + tag
    v["H23"] = ("PASS" if all(h23) else "FAIL") + tag
    v["H24"] = ("PASS" if all(h24) else "FAIL") + tag
    log("\n=== verdict (H22-H24 fixed before the run) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage30 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage30 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
