# stage33.py - log row 139. Frozen model v11. PC is NOT shut down.
# =====================================================================================================================
# SD THRESHOLD. The frozen model starts SD in a cube when its K+ passes SD_ON = 11 mM, a mammalian value (K+ ceiling
# ~10-12 mM before anoxic depolarization; Hansen 1985). No onset threshold has been measured in insects (fly and locust
# papers report baselines and surge amplitudes, not the K+ at onset; literature check 16 Nov 2026). The model's own
# targets list "surge from ~10 mM" (log rows 70-72). Here SD_ON is set to 9 and 12 mM. Not above 12: with the Goldman
# resting potential and failed pumps, neurons reach the -25 mV block level at about 12 mM (-52 + 58.2 log10((K+3.5)/6.5)
# + 5 mV), so above it neurons would block from the slow K+ rise before SD and t50 would stop measuring SD arrival.
# The absolute onset time was a calibration target (through the energy rate E_BASE_USE_S, frozen 6.0 s), so each
# threshold is run both without and with refitting it:
#   phase 1 (no refit): real (noise seed 0) + Wdeg rewirings 1, 2 per sex at SD_ON 9 and 12 (12 runs);
#   phase 2 (refit calibration): per sex and threshold one more real run at E2 = 6.0 x t50_frozen / t50_phase1
#       (clipped 3-12 s); E_fit = linear interpolation of t50(E) through (6.0, t50_phase1) and (E2, t50_2) to the frozen
#       real t50 (female 20.51 s, male 22.71 s), clipped 3-12 s (4 runs);
#   phase 3 (refit): real + Wdeg 1, 2 per sex and threshold at E_fit (12 runs).
# H29 (fixed BEFORE the run, log row 139): at SD_ON 9 and 12 mM, without and with refit, in BOTH sexes the real brain
#   dies after both rewired brains and the gap (real t50 - mean rewired t50) is >= 2 s. INCOMPLETE unless all runs of a
#   setting finished; NOT RUN for a refit setting whose calibration failed. Reported without threshold: gaps against
#   the frozen gaps (6.73 / 8.67 s), first SD over brain cubes only (male nerve-cord cubes excluded).
# Small outputs only. Env: STAGE33_SCALE, STAGE33_WORKERS, STAGE33_SEXES.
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
SCALE = float(os.environ.get("STAGE33_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE33_WORKERS", "5"))
SEXES = os.environ.get("STAGE33_SEXES", "female,male").split(",")
THRESH = [9.0, 12.0]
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


def make(sex, th, E, kinds, out, tag):
    base = {**stage16.FROZEN, **stage16.SEX[sex], "SD_ON": th, "E_BASE_USE_S": round(float(E), 4)}
    jobs = []
    for kind in kinds:
        if kind == "R":
            jobs.append(dict(name=f"{sex}_{tag}_R", sex=sex, setting=tag, kind="real", E=E, out=out, overrides=dict(base)))
        else:
            k = int(kind[-1])
            jobs.append(dict(name=f"{sex}_{tag}_Wdeg{k}", sex=sex, setting=tag, kind="rewired", E=E, out=out,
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


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage33" + ("_smoke" if SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}\n=== phase 1: SD_ON 9 and 12 mM, energy rate unchanged ===")
    jobs = []
    for s in SEXES:
        for th in THRESH:
            jobs += make(s, th, E0, ["R", "W1", "W2"], out, f"on{int(th)}")
    jobs.sort(key=lambda j: j["sex"] != "male")
    res = pool(jobs)

    log("\n=== phase 2: refit calibration (one real run per sex and threshold) ===")
    cal, guess = [], {}
    for s in SEXES:
        for th in THRESH:
            t1 = t50(res, f"{s}_on{int(th)}_R")
            if t1 is None:
                log(f"  {s} SD_ON {th}: no phase-1 real t50 -> refit NOT RUN")
                continue
            e2 = float(np.clip(E0 * REAL16[s] / t1, 3.0, 12.0))
            if abs(e2 - E0) < 0.05:
                e2 = E0 * 1.1
            guess[(s, th)] = (t1, e2)
            cal += make(s, th, e2, ["R"], out, f"on{int(th)}cal")
    res2 = pool(cal) if cal else []
    efit = {}
    for (s, th), (t1, e2) in guess.items():
        t2 = t50(res2, f"{s}_on{int(th)}cal_R")
        if t2 is None or t2 == t1:
            log(f"  {s} SD_ON {th}: calibration failed -> refit NOT RUN")
            continue
        e = E0 + (REAL16[s] - t1) * (e2 - E0) / (t2 - t1)
        efit[(s, th)] = float(np.clip(e, 3.0, 12.0))
        log(f"  {s} SD_ON {th}: t50 {t1:.2f} s at E {E0}, {t2:.2f} s at E {e2:.2f} -> E_fit {efit[(s, th)]:.3f} s "
            f"(target {REAL16[s]} s)")
    with open(os.path.join(out, "energy_fit.json"), "w") as f:
        json.dump({f"{s}_on{int(th)}": e for (s, th), e in efit.items()}, f, indent=1)

    log("\n=== phase 3: refit runs ===")
    jobs3 = []
    for (s, th), e in efit.items():
        jobs3 += make(s, th, e, ["R", "W1", "W2"], out, f"on{int(th)}fit")
    jobs3.sort(key=lambda j: j["sex"] != "male")
    res3 = pool(jobs3) if jobs3 else []

    allres = res + res2 + res3
    runner.save_summary(pd.DataFrame(allres), os.path.join(out, "summary.csv"))
    rows = [dict(sex=r["sex"], setting=r["setting"], kind=r["kind"], E=r["E"], run=r.get("tag"), status=r.get("status"),
                 t50_s=r.get("t50_s"), rate_pre_hz=r.get("rate_pre_mean_hz"),
                 first_sd_brain_s=first_sd_brain(out, r.get("tag"), r["sex"])) for r in allres]
    md = pd.DataFrame(rows)
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs ===")
    log(md.round(3).to_string(index=False) if len(md) else "(none)")

    v, verdicts = {}, []
    for s in SEXES:
        for th in THRESH:
            for tag in (f"on{int(th)}", f"on{int(th)}fit"):
                key = f"{s}_{tag}"
                if tag.endswith("fit") and (s, th) not in efit:
                    v[key] = "NOT RUN"
                    verdicts.append("NOT RUN")
                    continue
                sd = md[(md.sex == s) & (md.setting == tag) & (md.status == "ok")] if len(md) else md
                rl = sd[sd.kind == "real"]["t50_s"].astype(float).values if len(sd) else np.array([])
                rw = sd[sd.kind == "rewired"]["t50_s"].astype(float).values if len(sd) else np.array([])
                rl, rw = rl[np.isfinite(rl)], rw[np.isfinite(rw)]
                if len(rl) != 1 or len(rw) != 2:
                    v[key] = dict(incomplete=True, n_real=int(len(rl)), n_rewired=int(len(rw)))
                    verdicts.append(None)
                    continue
                gap = float(rl.mean() - rw.mean())
                v[key] = dict(real=round(float(rl.mean()), 2), rewired=[round(float(x), 2) for x in rw], gap=round(gap, 2),
                              real_after_all=bool(rl.min() > rw.max()), gap_vs_frozen=round(gap - GAP16[s], 2),
                              E=round(float(sd["E"].iloc[0]), 3))
                verdicts.append(bool(v[key]["real_after_all"] and gap >= 2.0))
    v["H29"] = ("INCOMPLETE" if any(x is None for x in verdicts) else
                "NOT RUN (refit failed for some setting)" if any(x == "NOT RUN" for x in verdicts) else
                "PASS" if all(verdicts) else "FAIL")
    log("\n=== verdict (H29 fixed before the run) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage33 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage33 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
