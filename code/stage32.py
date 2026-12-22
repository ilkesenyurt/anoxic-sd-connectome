# stage32.py - log row 138. Frozen model v11. PC is NOT shut down.
# =====================================================================================================================
# SHIU SIGNS. The frozen model signs acetylcholine +1 and GABA / glutamate -1 (as Shiu et al. 2024) but gives weight 0
# to every other neuron: dopamine, serotonin, octopamine (MOD_SIGN 0), histamine (male only) and neurons with no
# predicted transmitter (female 19,658, male 2,599). Shiu et al. sign all non-GABA/glutamate connections +1. Here every
# neuron whose predicted transmitter is not GABA or glutamate is made excitatory (+1), as in Shiu et al.: in the
# loaded neuron table, nt_type DA / SER / OCT / HIST / UNK (and any other non-ACH/GABA/GLUT label) is relabelled ACH.
# Female: 21,335 neurons change (UNK 19,658, SER 1,021, DA 584, OCT 72); male: 9,012 (HIST 5,911, UNK 2,599, DA 392,
# OCT 63, SER 47). Everything else frozen.
# The extra excitation would raise firing, so the drive is re-tuned so that the REAL brain fires at its frozen steady
# healthy rate (female 11.10 Hz, male 12.64 Hz; 20-s healthy runs, late half, linear interpolation, up to 4 extra
# rounds), as in the glutamate-neutral test (stage22, H10 drive rule); the rewired brains use the same drive, as in the
# main experiment. Death runs per sex: real (noise seed 0) and degree-preserving rewirings 1 and 2.
# H28 (fixed BEFORE the run, log row 138): in BOTH sexes the real brain dies after both rewired brains and the gap
#   (real t50 - mean rewired t50) is >= 2 s. INCOMPLETE unless the real run and both rewired runs of each sex finished.
# Waits for stage31 to finish first (stage31_log.txt contains "stage31 finished" or a Traceback; at most 14 h), so it
# can be started now and run after run_29_31 / go_29_31.
# Small outputs only. Env: STAGE32_SCALE, STAGE32_WORKERS, STAGE32_SEXES, STAGE32_NOWAIT=1.
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import runner
import stage16
import stage21

MODEL = "death_v11"
SCALE = float(os.environ.get("STAGE32_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE32_WORKERS", "5"))
SEXES = os.environ.get("STAGE32_SEXES", "female,male").split(",")
CAL_MS = 20000.0
TARGET = {"female": 11.10, "male": 12.64}
REAL16 = {"female": 20.51, "male": 22.71}
WDEG16 = {"female": 13.78, "male": 14.04}
START_OFFSETS = {"female": (0.0, 1.5, 3.0), "male": (0.0, 1.0, 2.0)}   # drive below the frozen value
KEEP = {"ACH", "GABA", "GLUT"}


def log(*a):
    print(*a, flush=True)


def shiu_signs(m):
    orig = m.load_data

    def load():
        meta, conn = orig()
        meta = meta.copy()
        nt = meta["nt_type"].fillna("UNK").astype(str)
        change = ~nt.isin(KEEP)
        counts = nt[change].value_counts().to_dict()
        meta.loc[change, "nt_type"] = "ACH"
        print(f"  Shiu signs: {int(change.sum()):,} neurons made excitatory {counts}", flush=True)
        return meta, conn
    m.load_data = load
    return orig


def calib_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner._DATA.clear()
    m = runner._fresh_module()
    for k, v in {**stage16.FROZEN, **stage16.SEX[job["sex"]], "TONIC_MEAN": job["drive"]}.items():
        setattr(m, k, v)
    m._GEOM_CACHE.clear()
    orig = shiu_signs(m)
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
    return dict(sex=job["sex"], drive=job["drive"], rate_hz=float(r["active"][late].mean() / (m.DT / 1000.0)),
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
    orig = shiu_signs(m)
    ov = dict(job["overrides"])
    ov["SAVE_PROBES_TO"] = os.path.join(job["out"], f"probes_{job['name']}_seed0.npz")
    try:
        r = runner.run_condition(dict(name=job["name"], seed=0, overrides=ov, out=job["out"]))
    finally:
        m.load_data = orig
        m._GEOM_CACHE.clear()
        runner._DATA.clear()
    r.update(sex=job["sex"], kind=job["kind"])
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
                log(f"  {r['sex']}: drive {r['drive']:.3f} -> {r['rate_hz']:.2f} Hz (blocked {r['blocked_end']:.3f}, "
                    f"K max {r['K_max']:.2f})")
            else:
                log(f"  {r.get('tag')} ({r.get('status')}, t50 {r.get('t50_s')})")
    return res


def calibrate(out):
    jobs = [dict(sex=s, drive=round(stage16.SEX[s]["TONIC_MEAN"] - d, 3)) for s in SEXES for d in START_OFFSETS[s]]
    rows = pool(jobs, calib_one)
    drives = {}
    for rnd in range(5):
        c = pd.DataFrame(rows)
        todo = []
        for s in SEXES:
            if s in drives:
                continue
            cs = c[(c.sex == s) & (c.blocked_end == 0)].sort_values("drive") if len(c) else c
            x, y = (cs.drive.values, cs.rate_hz.values) if len(cs) else (np.array([]), np.array([]))
            if len(x) >= 2 and y.min() <= TARGET[s] <= y.max():
                o = np.argsort(y)
                drives[s] = float(np.interp(TARGET[s], y[o], x[o]))
                continue
            if rnd == 4:
                continue
            if len(x) >= 2:
                k = np.argsort(np.abs(y - TARGET[s]))[:2]
                (x1, x2), (y1, y2) = x[k], y[k]
                g = x1 + (TARGET[s] - y1) * (x2 - x1) / (y2 - y1) if y2 != y1 else x1 - 1.0
                todo += [dict(sex=s, drive=float(np.clip(round(g + d, 3), -6, 12))) for d in (-0.3, 0.3)]
            else:                                    # runaway (blocked) or too few points: go lower
                lo = float(c[c.sex == s].drive.min()) if len(c) and (c.sex == s).any() else stage16.SEX[s]["TONIC_MEAN"]
                todo += [dict(sex=s, drive=round(max(lo - d, -6.0), 3)) for d in (1.5, 3.0)]
        if not todo:
            break
        log(f"  round {rnd + 2}: {[(t['sex'], t['drive']) for t in todo]}")
        rows += pool(todo, calib_one)
        pd.DataFrame(rows).to_csv(os.path.join(out, "calibration.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out, "calibration.csv"), index=False)
    log(f"  drives (Shiu signs, real brain at its frozen healthy rate): { {s: round(d, 3) for s, d in drives.items()} }")
    for s in SEXES:
        if s not in drives:
            log(f"  NOT CALIBRATED: {s} -> no death runs for this sex")
    return drives


def wait_for_stage31():
    if os.environ.get("STAGE32_NOWAIT") == "1":
        return
    t0 = time.time()
    log("waiting for stage31 to finish (stage31_log.txt) ...")
    while time.time() - t0 < 14 * 3600:
        if os.path.exists("stage31_log.txt"):
            txt = open("stage31_log.txt", encoding="utf-8", errors="ignore").read()
            if "stage31 finished" in txt or "Traceback (most recent call last)" in txt:
                log(f"stage31 done ({time.strftime('%Y-%m-%d %H:%M')}); starting stage32")
                time.sleep(60)
                return
        time.sleep(300)
    log("waited 14 h without stage31 finishing; starting anyway")


def main():
    wait_for_stage31()
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage32" + ("_smoke" if SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== calibration (Shiu signs, real wiring) ===")
    drives = calibrate(out)
    with open(os.path.join(out, "drives.json"), "w") as f:
        json.dump(drives, f, indent=1)
    jobs = []
    for s, d in drives.items():
        p = {**stage16.FROZEN, **stage16.SEX[s], "TONIC_MEAN": d}
        jobs.append(dict(name=f"{s}_shiu_R", sex=s, kind="real", out=out, overrides=dict(p)))
        for k in (1, 2):
            jobs.append(dict(name=f"{s}_shiu_Wdeg{k}", sex=s, kind="rewired", out=out,
                             overrides=dict(p, SHUFFLE_CONN=True, SHUFFLE_MODE="degree", SHUFFLE_SEED=k)))
    jobs.sort(key=lambda j: j["sex"] != "male")
    log(f"\n=== death runs: {len(jobs)} ===")
    res = pool(jobs, death_one)
    runner.save_summary(pd.DataFrame(res), os.path.join(out, "summary.csv"))
    meas = []
    for r in res:
        if r.get("status") != "ok":
            continue
        g40, slope = stage21.gain(out, r["tag"])
        meas.append(dict(sex=r["sex"], kind=r["kind"], run=r["tag"], t50_s=r.get("t50_s"),
                         rate_pre_hz=r.get("rate_pre_mean_hz"), rate_at_m40=g40, slope_hz_per_mV=slope))
    md = pd.DataFrame(meas)
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs ===")
    log(md.round(2).to_string(index=False) if len(md) else "(none)")
    v, ok = {}, []
    for s in SEXES:
        sd = md[md.sex == s] if len(md) else md
        rl = sd[sd.kind == "real"]["t50_s"].astype(float).values if len(sd) else np.array([])
        rw = sd[sd.kind == "rewired"]["t50_s"].astype(float).values if len(sd) else np.array([])
        rl, rw = rl[np.isfinite(rl)], rw[np.isfinite(rw)]
        if len(rl) != 1 or len(rw) != 2:
            v[s] = dict(incomplete=True, n_real=int(len(rl)), n_rewired=int(len(rw)))
            ok.append(None)
            continue
        gap = float(rl.mean() - rw.mean())
        v[s] = dict(drive=round(drives[s], 3), real=round(float(rl.mean()), 2), rewired=[round(float(x), 2) for x in rw],
                    gap=round(gap, 2), real_after_all=bool(rl.min() > rw.max()),
                    frozen_gap=round(REAL16[s] - WDEG16[s], 2))
        ok.append(bool(v[s]["real_after_all"] and gap >= 2.0))
    v["H28"] = "INCOMPLETE" if any(o is None for o in ok) else ("PASS" if all(ok) else "FAIL")
    log("\n=== verdict (H28 fixed before the run) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage32 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage32 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
