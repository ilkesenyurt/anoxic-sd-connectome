# stage35.py - log row 148. Frozen model v11. PC is NOT shut down.
# =====================================================================================================================
# DEPOLARIZATION-BLOCK LEVEL. In the frozen model a neuron enters depolarization block when its resting potential rises
# above V_BLOCK = -25 mV and leaves it below V_UNBLOCK = -40 mV. Both are hand-set stand-ins (paper Table 2.2), never
# varied. Literature check (13 Dec 2026): mammalian neurons block at about -47 mV (rat CA3 pyramidal cells, anoxia) and
# -45 to -30 mV (midbrain dopamine neurons); insect (locust) neurons during SD depolarize only to about -35 mV
# (Spong et al. 2016a); no fly value. Here V_BLOCK is set to -30 and -35 mV; V_UNBLOCK stays -40 mV (below both).
# Runs: real (noise seed 0) + Wdeg rewirings 1, 2 per sex at each level, energy rate unchanged (12 runs). No refit.
# H30 (fixed BEFORE the run, log row 148): at V_BLOCK -30 and -35 mV, in BOTH sexes the real brain dies after both
#   rewired brains and the gap (real t50 - mean rewired t50) is >= 2 s. INCOMPLETE unless all runs of a setting
#   finished. Reported without threshold: gaps against the frozen gaps (6.73 / 8.67 s), first SD over brain cubes only
#   (male nerve-cord cubes excluded), pre-anoxia rate.
# Expectation (low confidence, no threshold): with failed pumps neurons cross -35 mV at about 7 mM K+, below the 11 mM
#   SD threshold, so at -35 mV t50 measures block before SD arrival and t50 and the gap may shrink.
# Small outputs only. Env: STAGE35_SCALE, STAGE35_WORKERS, STAGE35_SEXES.
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import runner
import stage16

MODEL = "death_v11"
SCALE = float(os.environ.get("STAGE35_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE35_WORKERS", "5"))
SEXES = os.environ.get("STAGE35_SEXES", "female,male").split(",")
LEVELS = [-30.0, -35.0]
E0 = 6.0
REAL16 = {"female": 20.51, "male": 22.71}
WDEG16 = {"female": 13.78, "male": 14.04}
GAP16 = {s: REAL16[s] - WDEG16[s] for s in REAL16}
NERVE = re.compile(r"^(ADMN|DMetaN|DProN|MesoAN|MesoLN|MetaLN|PDMN|ProAN|ProCN|ProLN|VProN|CV)")


def log(*a):
    print(*a, flush=True)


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
    r.update({k: job[k] for k in ("sex", "setting", "kind", "E")})
    return r


def pool(jobs):
    res = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(death_one, dict(j, stagger=45 * (i % N_WORKERS) * min(SCALE * 10, 1))): j
                for i, j in enumerate(jobs)}
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                r = fu.result()
            except Exception as e:
                log(f"  ERROR in {j.get('name')}: {e!r}")
                continue
            res.append(r)
            log(f"  {r.get('tag')} ({r.get('status')}, t50 {r.get('t50_s')})")
    jobs_sorted = res
    return jobs_sorted


def make(sex, vb, kinds, out, tag):
    base = {**stage16.FROZEN, **stage16.SEX[sex], "V_BLOCK": float(vb), "V_UNBLOCK": -40.0}
    jobs = []
    for kind in kinds:
        if kind == "R":
            jobs.append(dict(name=f"{sex}_{tag}_R", sex=sex, setting=tag, kind="real", E=E0, out=out, overrides=dict(base)))
        else:
            k = int(kind[-1])
            jobs.append(dict(name=f"{sex}_{tag}_Wdeg{k}", sex=sex, setting=tag, kind="rewired", E=E0, out=out,
                             overrides=dict(base, SHUFFLE_CONN=True, SHUFFLE_MODE="degree", SHUFFLE_SEED=k)))
    return jobs


def t50(res, name):
    for r in res:
        if r.get("tag") == f"{name}_seed0" and r.get("status") == "ok" and r.get("t50_s") is not None:
            x = float(r["t50_s"])
            return x if np.isfinite(x) else None
    return None


def first_sd_brain(out, tag, sex):
    p = os.path.join(out, f"cube_time_{tag}.npy")
    g = os.path.join(runner.OUT_DIR, f"geom_{sex}.npz")
    if not os.path.exists(p):
        return np.nan
    ct = np.load(p) / 1000.0
    if os.path.exists(g):
        reg = np.load(g)["cube_region"]
        if len(reg) == len(ct):
            ct = np.where([not NERVE.match(str(r)) for r in reg], ct, np.nan)
    return float(np.nanmin(ct) - 2.0) if np.isfinite(ct).any() else np.nan


def tag_of(vb):
    return f"vb{int(abs(vb))}"


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage35" + ("_smoke" if SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== V_BLOCK -30 and -35 mV (V_UNBLOCK -40), energy rate unchanged ===")
    jobs = []
    for s in SEXES:
        for vb in LEVELS:
            jobs += make(s, vb, ["R", "W1", "W2"], out, tag_of(vb))
    jobs.sort(key=lambda j: j["sex"] != "male")
    res = pool(jobs)

    runner.save_summary(pd.DataFrame(res), os.path.join(out, "summary.csv"))
    rows = [dict(sex=r["sex"], setting=r["setting"], kind=r["kind"], run=r.get("tag"), status=r.get("status"),
                 t50_s=r.get("t50_s"), rate_pre_hz=r.get("rate_pre_mean_hz"),
                 first_sd_brain_s=first_sd_brain(out, r.get("tag"), r["sex"])) for r in res]
    md = pd.DataFrame(rows)
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs ===")
    log(md.round(3).to_string(index=False) if len(md) else "(none)")

    v, verdicts = {}, []
    for s in SEXES:
        for vb in LEVELS:
            tag = tag_of(vb)
            key = f"{s}_{tag}"
            sd = md[(md.sex == s) & (md.setting == tag) & (md.status == "ok")] if len(md) else md
            rl = sd[sd.kind == "real"]["t50_s"].astype(float).values if len(sd) else np.array([])
            rw = sd[sd.kind == "rewired"]["t50_s"].astype(float).values if len(sd) else np.array([])
            rl, rw = rl[np.isfinite(rl)], rw[np.isfinite(rw)]
            if len(rl) != 1 or len(rw) != 2:
                v[key] = dict(incomplete=True, n_real=int(len(rl)), n_rewired=int(len(rw)))
                verdicts.append(None)
                continue
            gap = float(rl.mean() - rw.mean())
            f_rl = sd[sd.kind == "real"]["first_sd_brain_s"].astype(float).values
            f_rw = sd[sd.kind == "rewired"]["first_sd_brain_s"].astype(float).values
            v[key] = dict(real=round(float(rl.mean()), 2), rewired=[round(float(x), 2) for x in rw], gap=round(gap, 2),
                          real_after_all=bool(rl.min() > rw.max()), gap_vs_frozen=round(gap - GAP16[s], 2),
                          first_sd_gap=round(float(np.nanmean(f_rl) - np.nanmean(f_rw)), 2))
            verdicts.append(bool(v[key]["real_after_all"] and gap >= 2.0))
    v["H30"] = ("INCOMPLETE" if any(x is None for x in verdicts) else "PASS" if all(verdicts) else "FAIL")
    log("\n=== verdict (H30 fixed before the run) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage35 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage35 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
