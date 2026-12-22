# stage31.py - log row 133. Frozen model v11. PC is NOT shut down.
# =====================================================================================================================
# DOES THE K+ LAYER ADD ANYTHING BEYOND FIRING RATES? The real brain fires less near threshold and dies later. Firing
# acts on death through two routes in the model: (1) each spike releases K+ into the cubes the neuron occupies
# (K_SPIKE_RELEASE), which depolarizes neighbours (the K+ layer); (2) each spike costs energy (E_SPIKE_COST), which
# makes pumps fail sooner. And the K+ route acts locally, through where each neuron sits. Three settings, each with
# the real brain (noise seed 0) and degree-preserving rewired brains (rewirings 1, 2), both sexes, frozen drive:
#   noKspike : spikes release no K+ (K_SPIKE_RELEASE 0). To keep the real brain's healthy K+ unchanged, the cell
#              leak K_LEAK_S is raised per sex so that the real brain's mean cube K+ in a 20-s healthy run (late half)
#              equals that of the frozen model (two healthy runs at K_LEAK_S 0.40 and 0.45, linear interpolation;
#              the relation is linear). Wiring can then act only through the energy cost of spikes.
#   noEspike : spikes cost no energy (E_SPIKE_COST 0); K+ release kept. Wiring can then act only through K+.
#   swap     : synapse-location profiles exchanged between neurons of the same main neuropil (COUPLING "swap",
#              SWAP_SEED 1): each region keeps its layout, but each neuron releases and feels K+ in another neuron's
#              place. Tests whether local placement matters beyond each neuron's firing.
# 18 death runs + 6 short healthy runs.
# Reading rules fixed BEFORE the run (log row 133), per sex, with r = gap of the setting / frozen gap (frozen:
# female 6.73 s, male 8.67 s; gap = real t50 - mean rewired t50):
#   H26: r_K = r(noKspike), r_E = r(noEspike).
#        r_K <= 0.33 and r_E >= 0.67 -> the wiring effect runs through K+ released by firing (the K+ layer is needed);
#        r_K >= 0.67 and r_E <= 0.33 -> it runs through the energy cost of spikes (the K+ layer is not needed for it);
#        otherwise -> both routes contribute (report r_K and r_E).
#   H27: r_S = r(swap). r_S >= 0.67 -> where each neuron sits adds little beyond its firing; r_S <= 0.33 -> local
#        placement carries most of the effect; otherwise -> partly.
# Verdicts are INCOMPLETE unless the real run and both rewired runs of a setting finished (added 16 Nov, log row 137);
# first SD over brain cubes only is recomputed by reanalyse_29_31.py.
# Small outputs only. Env: STAGE31_SCALE, STAGE31_WORKERS, STAGE31_SEXES, STAGE31_SMOKE=1 (code check).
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
SCALE = float(os.environ.get("STAGE31_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE31_WORKERS", "5"))
SEXES = os.environ.get("STAGE31_SEXES", "female,male").split(",")
SMOKE = os.environ.get("STAGE31_SMOKE") == "1"
CAL_MS = 20000.0
LEAKS = [0.40, 0.45]
REAL16 = {"female": 20.51, "male": 22.71}
WDEG16 = {"female": 13.78, "male": 14.04}
GAP16 = {s: REAL16[s] - WDEG16[s] for s in REAL16}
SETTINGS = ["noKspike", "noEspike", "swap"]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- healthy K+ calibration for noKspike
def healthy_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner._DATA.clear()
    m = runner._fresh_module()
    p = {**stage16.FROZEN, **stage16.SEX[job["sex"]], **job["extra"]}
    for k, v in p.items():
        setattr(m, k, v)
    m._GEOM_CACHE.clear()
    try:
        meta, conn = runner._load(m)
        W, coords, N, vuln, L = runner._prepare(m, meta, conn, 0)
        m.RUN_MODE = "healthy"
        dur = CAL_MS * SCALE
        r = m.simulate(W, N, vuln, L, 1e12, dur)
    finally:
        runner._DATA.clear()
    late = r["t"] >= dur / 2
    return dict(sex=job["sex"], leak=job["leak"], meanK=float(r["meanK"][late].mean()),
                rate_hz=float(r["active"][late].mean() / (m.DT / 1000.0)), blocked_end=float(r["blocked"][-1]))


def calibrate_leak(out):
    jobs = []
    for s in SEXES:
        jobs.append(dict(sex=s, leak=None, extra={}))                                   # frozen reference
        for lk in LEAKS:
            jobs.append(dict(sex=s, leak=lk, extra=dict(K_SPIKE_RELEASE=0.0, K_LEAK_S=lk)))
    rows = pool(jobs, healthy_one)
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(out, "leak_calibration.csv"), index=False)
    log("\n" + c.round(4).to_string(index=False))
    fit = {}
    for s in SEXES:
        ref = c[(c.sex == s) & c.leak.isna()]
        pts = c[(c.sex == s) & c.leak.notna()].sort_values("leak")
        if not len(ref) or len(pts) < 2:
            log(f"  {s}: leak calibration incomplete -> noKspike NOT RUN")
            continue
        x, y = pts.leak.values.astype(float), pts.meanK.values
        slope = (y[1] - y[0]) / (x[1] - x[0])
        if slope <= 0:
            log(f"  {s}: mean K does not rise with the leak -> noKspike NOT RUN")
            continue
        lk = float(x[0] + (ref.meanK.values[0] - y[0]) / slope)
        fit[s] = float(np.clip(lk, 0.30, 0.60))
        log(f"  {s}: frozen healthy mean K {ref.meanK.values[0]:.4f} mM -> K_LEAK_S {fit[s]:.4f} without spike K+ release"
            + (" (clipped)" if fit[s] != lk else ""))
    return fit


# ---------------------------------------------------------------- death runs
def death_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner.RUN_HEALTHY = False
    runner._DATA.clear()
    runner.T_ANOX_MS = 2000.0
    runner.DEATH_MS = 90000.0 * SCALE
    ov = dict(job["overrides"])
    ov["SAVE_PROBES_TO"] = os.path.join(job["out"], f"probes_{job['name']}_seed0.npz")
    try:
        r = runner.run_condition(dict(name=job["name"], seed=0, overrides=ov, out=job["out"]))
    finally:
        runner._DATA.clear()
    r.update(sex=job["sex"], setting=job["setting"], kind=job["kind"])
    return r


def death_jobs(out, leak_fit):
    jobs = []
    for sex in SEXES:
        base = {**stage16.FROZEN, **stage16.SEX[sex]}
        st = {"noEspike": dict(E_SPIKE_COST=0.0), "swap": dict(COUPLING="swap", SWAP_SEED=1)}
        if sex in leak_fit:
            st["noKspike"] = dict(K_SPIKE_RELEASE=0.0, K_LEAK_S=round(leak_fit[sex], 4))
        if SMOKE:
            st = {k: v for k, v in st.items() if k in ("noKspike", "swap")}
        for name, extra in st.items():
            jobs.append(dict(name=f"{sex}_{name}_R", sex=sex, setting=name, kind="real", out=out,
                             overrides=dict(base, **extra)))
            for k in ((1,) if SMOKE else (1, 2)):
                jobs.append(dict(name=f"{sex}_{name}_Wdeg{k}", sex=sex, setting=name, kind="rewired", out=out,
                                 overrides=dict(base, **extra, SHUFFLE_CONN=True, SHUFFLE_MODE="degree",
                                                SHUFFLE_SEED=k)))
    jobs.sort(key=lambda j: j["sex"] != "male")
    return jobs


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
            if "meanK" in r:
                log(f"  {r['sex']} healthy, leak {r['leak']}: mean K {r['meanK']:.4f} mM, {r['rate_hz']:.2f} Hz")
            else:
                log(f"  {r.get('tag')} ({r.get('status')}, t50 {r.get('t50_s')})")
    return res


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage31"
                       + ("_smoke" if SMOKE or SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== healthy K+ calibration for noKspike ===")
    leak_fit = calibrate_leak(out)
    with open(os.path.join(out, "leak_fit.json"), "w") as f:
        json.dump(leak_fit, f)
    jobs = death_jobs(out, leak_fit)
    log(f"\n=== death runs: {len(jobs)} ===")
    res = pool(jobs, death_one)
    runner.save_summary(pd.DataFrame(res), os.path.join(out, "summary.csv"))
    meas = []
    for r in res:
        if r.get("status") != "ok":
            continue
        g40, slope = stage21.gain(out, r["tag"])
        fct = os.path.join(out, f"cube_time_{r['tag']}.npy")
        first_sd = np.nan
        if os.path.exists(fct):
            ct = np.load(fct)
            if np.isfinite(ct).any():
                first_sd = float((np.nanmin(ct) - 2000.0) / 1000.0)
        meas.append(dict(sex=r["sex"], setting=r["setting"], kind=r["kind"], run=r["tag"], t50_s=r.get("t50_s"),
                         first_sd_s=first_sd, rate_pre_hz=r.get("rate_pre_mean_hz"), rate_at_m40=g40,
                         slope_hz_per_mV=slope))
    md = pd.DataFrame(meas)
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs ===")
    log(md.round(2).to_string(index=False) if len(md) else "(none)")

    v = {}
    for sex in SEXES:
        for st in SETTINGS:
            s = md[(md.sex == sex) & (md.setting == st)] if len(md) else md
            rl = s[s.kind == "real"]["t50_s"].astype(float).values if len(s) else np.array([])
            rw = s[s.kind == "rewired"]["t50_s"].astype(float).values if len(s) else np.array([])
            rl, rw = rl[np.isfinite(rl)], rw[np.isfinite(rw)]
            if len(rl) != 1 or len(rw) != (1 if SMOKE else 2):       # completeness flag (log row 137)
                v[f"{sex}_{st}"] = dict(incomplete=True, n_real=int(len(rl)), n_rewired=int(len(rw)))
                continue
            gap = float(rl.mean() - rw.mean())
            v[f"{sex}_{st}"] = dict(real=round(float(rl.mean()), 2), rewired=[round(float(x), 2) for x in rw],
                                    gap=round(gap, 2), r=round(gap / GAP16[sex], 2),
                                    real_shift_vs_frozen=round(float(rl.mean()) - REAL16[sex], 2))
        inc = {st for st in SETTINGS if v.get(f"{sex}_{st}", {}).get("incomplete")}
        rK = v.get(f"{sex}_noKspike", {}).get("r")
        rE = v.get(f"{sex}_noEspike", {}).get("r")
        rS = v.get(f"{sex}_swap", {}).get("r")
        if inc & {"noKspike", "noEspike"}:
            v[f"H26_{sex}"] = "INCOMPLETE: " + ", ".join(sorted(inc & {"noKspike", "noEspike"}))
        elif rK is not None and rE is not None and np.isfinite(rK) and np.isfinite(rE):
            v[f"H26_{sex}"] = ("through K+ released by firing (as built into the model; a mechanism check)" if rK <= 0.33 and rE >= 0.67 else
                               "through the energy cost of spikes" if rK >= 0.67 and rE <= 0.33
                               else "both routes contribute")
        else:
            v[f"H26_{sex}"] = "NOT RUN"
        if "swap" in inc:
            v[f"H27_{sex}"] = "INCOMPLETE: swap"
        elif rS is not None and np.isfinite(rS):
            v[f"H27_{sex}"] = ("placement adds little beyond firing" if rS >= 0.67 else
                               "local placement carries most" if rS <= 0.33 else "placement partly matters")
        else:
            v[f"H27_{sex}"] = "NOT RUN"
    log("\n=== verdict (H26, H27 reading rules fixed before the run; frozen gaps female 6.73, male 8.67 s) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage31 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage31 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
