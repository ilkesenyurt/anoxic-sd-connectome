# stage34.py - log row 142. Frozen model v11. Independent fly checks (validation), NOT a test of the main result.
# =====================================================================================================================
# Grading rules fixed in log row 142 (17 Nov 2026, before any stage34 analysis or run). No parameter is changed.
# PART A (re-analysis, no simulation): virtual K electrodes (41 cubes, K every 50 ms) of the frozen main runs
#   (stage16 *_v11_main: real seeds 0-2 per sex; rewired Wdeg1-5 reported without grade). Per electrode, then the
#   median over electrodes per run, then the mean over runs:
#   A1 baseline K   = median K over the 1 s before N2. Fly 4-5 mM (Armstrong 2011 Fig. 2B). PASS 4-5, CLOSE within
#                     1 mM outside, else FAIL. Independent.
#   A2 surge onset  = first time after N2 with dK/dt (0.5-s moving mean) > 2 mM/s. Fly K electrode 20-50 s. PASS inside.
#                     Partly fitted (E_BASE chosen from 6/14/28 s to match the Andersen 2025 onset).
#   A3 K at onset   . Fly ~10 mM. PASS 8-12. Built in (SD_ON 11 mM).
#   A4 pre-surge rise = slope of a linear fit of K over the 10 s before onset (from N2 if shorter). Fly ~0.2 mM/s.
#                     PASS 0.1-0.4. Not fitted.
#   A5 rise time    = onset to K >= 40 mM. Fly 40-55 mM in ~5-10 s. PASS 2.5-20 s. Partly fitted (SD_RATE).
#   Plateau ~54 mM is fitted (SD_KMAX): reported only.
# PART B (new runs): ouabain. RUN_MODE "ouabain", pumps blocked from 2 s with a 10-s wash-in, OUABAIN_BLOCK 0.8 and 1.0,
#   real brain seed 0, both sexes (4 runs, 62 s). Fly (Spong et al. 2016): repetitive SD, first surge 10-70 mM (median 24).
#   B1 repetitive SD = >= 50% of brain cubes with >= 2 SD events; PASS only if true in all 4 runs.
#   B2 first-surge peak = median over electrodes of max K within 15 s of onset (onset as A2, after the block starts);
#      PASS inside 10-70 mM; flagged "at the SD_KMAX plateau" if >= 50 mM (then not informative).
#   Prediction (row 142): B1 FAILS (SD ends only when K < SD_OFF 6 mM, which needs the pumps), as in v7 (row 80).
# Usage:  python stage34.py A [runs\<main folder>]      (seconds; default: the newest runs\*_v11_main)
#         python stage34.py B                           (4 ouabain runs, ~2 h on 4-5 workers)
# Env: STAGE34_SCALE (B only), STAGE34_WORKERS, STAGE34_SEXES. Small outputs only.
import glob
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

T_ANOX_S = 2.0
DT_S = 0.05
NERVE = re.compile(r"^(ADMN|DMetaN|DProN|MesoAN|MesoLN|MetaLN|PDMN|ProAN|ProCN|ProLN|VProN|CV)")
SEXES = os.environ.get("STAGE34_SEXES", "female,male").split(",")


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------------------------------- electrodes
def electrode_measures(t_s, K, t0_s):
    """t_s: sample times (s, absolute); K: (T, n) electrode K; t0_s: time of N2 (or ouabain start)."""
    dK = np.vstack([np.zeros((1, K.shape[1])), np.diff(K, axis=0) / DT_S])
    ker = np.ones(10) / 10.0                                            # 0.5-s moving mean
    dKs = np.column_stack([np.convolve(dK[:, j], ker, mode="same") for j in range(K.shape[1])])
    rows = []
    for j in range(K.shape[1]):
        k = K[:, j].astype(float)
        pre = (t_s >= t0_s - 1.0) & (t_s < t0_s)
        base = float(np.median(k[pre])) if pre.any() else np.nan
        after = np.flatnonzero((t_s > t0_s) & (dKs[:, j] > 2.0))
        r = dict(electrode=j, baseline_mM=base, onset_s=np.nan, K_onset_mM=np.nan, prerise_mM_s=np.nan,
                 rise_to40_s=np.nan, peak15_mM=np.nan, peak_mM=float(np.nanmax(k)))
        if after.size:
            i = int(after[0])
            r["onset_s"] = float(t_s[i] - t0_s)
            r["K_onset_mM"] = float(k[i])
            w = (t_s >= max(t_s[i] - 10.0, t0_s)) & (t_s <= t_s[i])
            if w.sum() >= 5:
                r["prerise_mM_s"] = float(np.polyfit(t_s[w], k[w], 1)[0])
            hit = np.flatnonzero((t_s >= t_s[i]) & (k >= 40.0))
            if hit.size:
                r["rise_to40_s"] = float(t_s[hit[0]] - t_s[i])
            w15 = (t_s >= t_s[i]) & (t_s <= t_s[i] + 15.0)
            r["peak15_mM"] = float(np.nanmax(k[w15]))
        rows.append(r)
    return pd.DataFrame(rows)


def grade(x, lo, hi, close=None):
    if not np.isfinite(x):
        return "NO DATA"
    if lo <= x <= hi:
        return "PASS"
    if close is not None and (lo - close) <= x <= (hi + close):
        return "CLOSE"
    return "FAIL"


RULES = [  # measure, fly text, lo, hi, close margin, label
    ("baseline_mM", "4-5 mM (Armstrong 2011)", 4.0, 5.0, 1.0, "independent"),
    ("onset_s", "20-50 s (fly K electrode)", 20.0, 50.0, None, "partly fitted (E_BASE)"),
    ("K_onset_mM", "~10 mM", 8.0, 12.0, None, "built in (SD_ON 11)"),
    ("prerise_mM_s", "~0.2 mM/s", 0.1, 0.4, None, "independent"),
    ("rise_to40_s", "~5-10 s to 40-55 mM", 2.5, 20.0, None, "partly fitted (SD_RATE)"),
]


def part_a(folder):
    log(f"=== PART A: electrode readout on {folder} ===")
    rows, per_e = [], []
    for f in sorted(glob.glob(os.path.join(folder, "probes_*_seed*.npz"))):
        tag = os.path.basename(f)[len("probes_"):-4]
        sex = tag.split("_")[0]
        kind = "real" if "_R_" in tag else "rewired" if "_Wdeg" in tag else None
        if kind is None or sex not in SEXES:
            continue
        p = np.load(f)
        e = electrode_measures(p["t"] / 1000.0, p["K"], T_ANOX_S)
        e.insert(0, "run", tag)
        per_e.append(e)
        rows.append(dict(sex=sex, kind=kind, run=tag, n_electrodes=len(e), n_with_onset=int(e.onset_s.notna().sum()),
                         run_end_s=float(p["t"][-1] / 1000.0 - T_ANOX_S),
                         **{c: float(e[c].median()) for c in ["baseline_mM", "onset_s", "K_onset_mM", "prerise_mM_s",
                                                              "rise_to40_s", "peak_mM"]}))
    runs = pd.DataFrame(rows)
    if per_e:
        pd.concat(per_e).to_csv(os.path.join(folder, "stage34_electrodes.csv"), index=False)
    runs.to_csv(os.path.join(folder, "stage34_runs.csv"), index=False)
    log(runs.round(3).to_string(index=False))
    out = {}
    for sex in SEXES:
        for kind in ("real", "rewired"):
            sub = runs[(runs.sex == sex) & (runs.kind == kind)]
            if not len(sub):
                continue
            d = {}
            for m, fly, lo, hi, cl, lab in RULES:
                x = float(sub[m].mean())
                d[m] = dict(model=round(x, 3), runs=[round(v, 3) for v in sub[m]], fly=fly, label=lab,
                            grade=grade(x, lo, hi, cl) if kind == "real" else "not graded")
            d["peak_mM"] = dict(model=round(float(sub.peak_mM.mean()), 2), label="fitted (SD_KMAX 54)", grade="report only")
            out[f"{sex}_{kind}"] = d
    with open(os.path.join(folder, "stage34_partA.json"), "w") as f:
        json.dump(out, f, indent=1)
    log("\n=== PART A grades (rules: log row 142) ===")
    for k, d in out.items():
        log(k)
        for m, x in d.items():
            log(f"  {m:14s} {x['model']:>8}  {x.get('fly', ''):28s} {x['label']:26s} {x['grade']}")
    return out


# ---------------------------------------------------------------------------------------------------- ouabain
def ouabain_one(job):
    import runner
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = "death_v11"
    runner.RUN_HEALTHY = False
    runner._DATA.clear()
    runner.T_ANOX_MS = 2000.0
    runner.DEATH_MS = 62000.0 * float(os.environ.get("STAGE34_SCALE", "1"))
    ov = dict(job["overrides"])
    ov["SAVE_PROBES_TO"] = os.path.join(job["out"], f"probes_{job['name']}_seed0.npz")
    try:
        r = runner.run_condition(dict(name=job["name"], seed=0, overrides=ov, out=job["out"]))
    finally:
        runner._DATA.clear()
    r.update(sex=job["sex"], block=job["block"])
    return r


def part_b():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import runner
    import stage16
    scale = float(os.environ.get("STAGE34_SCALE", "1"))
    workers = int(os.environ.get("STAGE34_WORKERS", "4"))
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage34B" + ("_smoke" if scale < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"=== PART B: ouabain -> {out} ===")
    jobs = []
    for sex in SEXES:
        for b in (0.8, 1.0):
            ov = {**stage16.FROZEN, **stage16.SEX[sex], "RUN_MODE": "ouabain", "OUABAIN_T_MS": 2000.0,
                  "OUABAIN_BLOCK": b, "OUABAIN_RAMP_S": 10.0}
            jobs.append(dict(name=f"{sex}_ouab{int(round(b * 100))}", sex=sex, block=b, out=out, overrides=ov))
    res = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(ouabain_one, dict(j, stagger=45 * i * min(scale * 10, 1))): j for i, j in enumerate(jobs)}
        for fu in as_completed(futs):
            try:
                r = fu.result()
                res.append(r)
                log(f"  {r.get('tag')} ({r.get('status')})")
            except Exception as e:
                log(f"  ERROR in {futs[fu]['name']}: {e!r}")
    runner.save_summary(pd.DataFrame(res), os.path.join(out, "summary.csv"))
    analyse_b(out)


def analyse_b(out):
    runs_dir = os.path.dirname(os.path.normpath(out))
    rows, b1 = [], []
    for sex in SEXES:
        reg = np.load(os.path.join(runs_dir, f"geom_{sex}.npz"))["cube_region"]
        brain = np.array([not NERVE.match(str(r)) for r in reg])
        for b in (80, 100):
            f = os.path.join(out, f"probes_{sex}_ouab{b}_seed0.npz")
            if not os.path.exists(f):
                rows.append(dict(sex=sex, block=b / 100, status="MISSING"))
                b1.append(None)
                continue
            p = np.load(f)
            sc = p["sd_count"].astype(int)
            sc = sc[brain] if len(brain) == len(sc) else sc
            e = electrode_measures(p["t"] / 1000.0, p["K"], 2.0)
            frac2 = float((sc >= 2).mean())
            pk = float(e.peak15_mM.median())
            rows.append(dict(sex=sex, block=b / 100, status="ok", run_end_s=float(p["t"][-1] / 1000.0),
                             frac_cubes_2plus_SD=round(frac2, 4), frac_cubes_any_SD=round(float((sc >= 1).mean()), 4),
                             max_SD_events=int(sc.max()), onset_s=float(e.onset_s.median()), first_surge_peak_mM=pk,
                             B1=frac2 >= 0.5, B2=grade(pk, 10.0, 70.0), B2_at_plateau=pk >= 50.0))
            b1.append(frac2 >= 0.5)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "stage34_partB.csv"), index=False)
    log(df.to_string(index=False))
    v = dict(B1="INCOMPLETE" if any(x is None for x in b1) else ("PASS" if all(b1) else "FAIL"),
             prediction_row142="B1 FAILS")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"B1 (repetitive SD in all 4 runs): {v['B1']}   (predicted in row 142: FAIL)")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "A"
    log("stage34", what, "started", time.strftime("%Y-%m-%d %H:%M"))
    if what == "A":
        if len(sys.argv) > 2:
            folder = sys.argv[2]
        else:
            here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
            folder = sorted(glob.glob(os.path.join(here, "*_v11_main")))[-1]
        part_a(folder)
    elif what == "B":
        part_b()
    elif what == "Banalyse":
        analyse_b(sys.argv[2])
    log("stage34 finished", time.strftime("%Y-%m-%d %H:%M"))
