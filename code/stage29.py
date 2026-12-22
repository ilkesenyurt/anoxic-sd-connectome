# stage29.py - log row 128. Frozen model v11. PC is NOT shut down.
# =====================================================================================================================
# DIFFUSION / TORTUOSITY. The frozen model uses D = 770 um^2/s = free K+ (~1,960 um^2/s) / tortuosity^2 with the
# rat-cortex tortuosity 1.6 (Nicholson & Sykova 1998). No tortuosity has been measured in insect neuropil (literature
# search, 16 Nov 2026). Anchors used for an insect estimate:
#   - tortuosity is similar across vertebrate grey matter: rat spinal cord 1.62 (Sykova et al. 1994), turtle cerebellum
#     1.70 (Krizaj et al. 1996), rat cortex 1.5-1.7;
#   - insect CNS: glia pack around neurons with clefts of only 10-20 nm and the extracellular space holds a
#     hyaluronate-rich anion matrix (cockroach; Treherne & Schofield 1981), both of which hinder diffusion more;
#   - tortuosity rises in ischaemia/anoxia (rat spinal cord 2.00 in severe ischaemia, 2.20 after anoxic death;
#     Sykova et al. 1994), and the question here is about anoxic tissue.
#   Insect estimate (assumption): tortuosity 2.0 -> D = 1960 / 2.0^2 = 490 um^2/s. Range tested: 1.13-2.26
#   (D x2 = 1540, D x0.5 = 385).
# A. Tissue only (female geometry, cube layer, pumps working; KCl pinprick at the centre as in stage15): wave speed
#    at D = 770 (reference, same method), 385, 490, 1540 with SD_RATE 55; at D = 490 also SD_RATE 70-150.
#    Refit rule (fixed before the run): SD_RATE_fit = SD_RATE at which the D = 490 speed equals the D = 770 reference
#    speed (linear interpolation over the sweep). The KCl speed was a calibration target, so a slower D would have
#    been compensated by the stand-in SD release rate. If the reference speed is not bracketed, D490fit is NOT RUN.
# B. Death runs at the frozen drive, both sexes, per setting: real brain (noise seed 0) + degree-preserving rewired
#    brains (rewirings 1 and 2), settings D385, D490, D490fit (D 490 + SD_RATE_fit), D1540. 24 runs.
# C. BLOOD-BRAIN BARRIER (added 16 Nov, before any run; log row 130). The frozen model seals the brain surface. The
#    insect barrier (glial sheath) actively exports K+ (locust ganglion 91 pmol/cm2/s, about 0.5 mM/s per 10 um outer
#    face with 20% extracellular space, halved during SD; Robertson et al. 2025 - a NET efflux from isolated locust
#    ganglia), and adult Drosophila haemolymph holds about 17 mM K+ (MacMillan et al. 2015). Both settings at D 770, same design as B (12 runs):
#    edgeActive   : EDGE_EXPORT 0.5 mM/s per outward face, scaled by local pump state (fails as energy runs out),
#                   halved in SD; surface otherwise sealed.
#    edgeBalanced : as edgeActive plus a slow passive leak from 17 mM haemolymph K+ (EDGE_G_S 0.036 /s per face,
#                   K_OUT 17), which the export balances at rest (0.036 x 14 = 0.5 mM/s) and which wins once the
#                   export fails in anoxia. (Changed from 28 mM / 0.02 on 16 Nov 03:40, before any run: 28 mM had no
#                   fly source; log row 132.)
#    edgeFloor    : added 16 Nov 04:05, before any run (log row 134). Robertson et al. measured efflux still at about
#                   half (45 pmol/cm2/s) after azide-induced SD, so export that fails completely with energy goes
#                   beyond the data, and in the model the "halved in SD" rule never acts because the pumps fail first.
#                   Here export = EDGE_EXPORT x (0.5 + 0.5 x pump state), or x 0.5 in SD: energy failure or SD each
#                   bring it to 50%, not to 0. Implemented in a copy of fast_sim_v11.py made at run time with that one
#                   line changed (fast_sim_v11_floor.py); the frozen files are untouched.
#    (Similar settings were run on the older model v6 in stage8, with 28 mM outside: gaps 15.1 and 10.7 s against
#    12.7 s sealed.)
# Hypotheses fixed BEFORE the run (log row 128):
#   H20 (insect value): at D = 490 (tortuosity 2.0), both with SD_RATE unchanged and refitted, in BOTH sexes, the real
#       brain dies after both rewired brains and the gap (real - mean rewired t50) is >= 2 s.
#   H21 (range): the gap is >= 2 s in both sexes at D = 385 and D = 1540 as well.
#   H25 (barrier): in both sexes and all three barrier settings (edgeFloor added before any run, row 134) the real
#       brain dies after both rewired brains and the gap is >= 2 s.
#   Expectation (reported, not a test): lower D smooths local K+ less, so the gap is larger at lower D.
#   Reported without thresholds: KCl speeds, real t50 shifts against the frozen model (20.51 / 22.71 s), gaps against
#   the frozen gaps (6.73 / 8.67 s), first SD, rate at -40 mV.
# Small outputs only. Env: STAGE29_SCALE (shortens runs for a smoke test), STAGE29_WORKERS, STAGE29_SEXES,
#   STAGE29_SMOKE=1 (code check), STAGE29_SKIP_TISSUE=1 with STAGE29_SDRATE_FIT=<value> to reuse a previous part A.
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
SCALE = float(os.environ.get("STAGE29_SCALE", "1"))
N_WORKERS = int(os.environ.get("STAGE29_WORKERS", "5"))
SEXES = os.environ.get("STAGE29_SEXES", "female,male").split(",")
FREE_D = 1960.0
D_REF = 770.0
D_INSECT = 490.0                       # tortuosity 2.0
D_SETTINGS = {"D385": 385.0, "D490": 490.0, "D1540": 1540.0}
EDGE_SETTINGS = {"edgeActive": dict(EDGE_EXPORT=0.5),
                 "edgeBalanced": dict(EDGE_EXPORT=0.5, EDGE_G_S=0.036, K_OUT=17.0),
                 "edgeFloor": dict(EDGE_EXPORT=0.5)}
FLOOR_SETTINGS = {"edgeFloor"}
FLOOR_OLD = "        out = ej[q] * pump_frac[c] * (0.5 if sd[c] else 1.0) * slow_dt\n"
FLOOR_NEW = "        out = ej[q] * (0.5 if sd[c] else 0.5 + 0.5 * pump_frac[c]) * slow_dt   # stage29 edgeFloor\n"
TISSUE_D = [770.0, 385.0, 490.0, 1540.0]
SDRATE_SWEEP = [55.0, 70.0, 85.0, 100.0, 120.0, 150.0]
SMOKE = os.environ.get("STAGE29_SMOKE") == "1"      # quick code check: 2 tissue runs, D490 real + 1 rewired
if SMOKE:
    D_SETTINGS = {"D490": 490.0}
    EDGE_SETTINGS = {k: EDGE_SETTINGS[k] for k in ("edgeBalanced", "edgeFloor")}
    TISSUE_D = [770.0, 490.0]
    SDRATE_SWEEP = [55.0]
REAL16 = {"female": 20.51, "male": 22.71}
WDEG16 = {"female": 13.78, "male": 14.04}
GAP16 = {s: REAL16[s] - WDEG16[s] for s in REAL16}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- A. tissue only
def tissue_one(job):
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    m = runner._fresh_module()
    p = {**stage16.FROZEN, **stage16.SEX["female"]}
    p.update(RUN_MODE="trigger", TRIGGER_HOLD_MS=3000.0, STOP_EARLY=False, D_UM2_S=job["D"], SD_RATE=job["rate"])
    for k, v in p.items():
        assert hasattr(m, k), k
        setattr(m, k, v)
    m._GEOM_CACHE.clear()
    meta, conn = m.load_data()
    idx, W, sign, coords, N = m.build_network(meta, conn)
    geom = m.build_geometry(meta, idx, coords)
    del W, conn
    r = m.simulate_tissue(geom, 150000.0 * min(SCALE * 4, 1))
    ct = r["cube_time"]
    sp = m.cube_speed_mm_min(ct, geom) if np.isfinite(ct).sum() > 10 else np.nan
    return dict(D=job["D"], tortuosity=round(float(np.sqrt(FREE_D / job["D"])), 2), SD_RATE=job["rate"],
                reached=float(np.isfinite(ct).mean()), speed_mm_min=float(sp))


def tissue_part(out):
    jobs = [dict(D=d, rate=55.0) for d in TISSUE_D] + [dict(D=D_INSECT, rate=r) for r in SDRATE_SWEEP if r != 55.0]
    rows = []
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = [ex.submit(tissue_one, dict(j, stagger=20 * (i % N_WORKERS) * min(SCALE * 10, 1)))
                for i, j in enumerate(jobs)]
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:
                log(f"  ERROR in tissue run: {e!r}")
                continue
            rows.append(r)
            log(f"  tissue D {r['D']:.0f} (tortuosity {r['tortuosity']}), SD_RATE {r['SD_RATE']:.0f}: "
                f"{r['speed_mm_min']:.2f} mm/min, reached {r['reached']:.2f}")
    tab = pd.DataFrame(rows).sort_values(["D", "SD_RATE"])
    tab.to_csv(os.path.join(out, "tissue_speed.csv"), index=False)
    log("\n" + tab.round(3).to_string(index=False))
    ref = tab[(tab.D == D_REF) & (tab.SD_RATE == 55.0)]
    if not len(ref) or not np.isfinite(ref.speed_mm_min.values[0]) or ref.reached.values[0] < 0.9:
        log("  reference wave (D 770) did not spread: no refit")
        return None, tab
    target = float(ref.speed_mm_min.values[0])
    s = tab[(tab.D == D_INSECT) & (tab.reached > 0.9)].dropna(subset=["speed_mm_min"]).sort_values("SD_RATE")
    x, y = s.SD_RATE.values, s.speed_mm_min.values
    if len(x) < 2 or not (y.min() <= target <= y.max()):
        log(f"  reference speed {target:.2f} mm/min not bracketed at D 490 (speeds {np.round(y, 2)}): D490fit NOT RUN")
        return None, tab
    k = int(np.searchsorted(y, target)) if np.all(np.diff(y) > 0) else None
    if k is None:                                           # not monotonic: nearest bracketing pair
        o = np.argsort(np.abs(y - target))[:2]; x1, x2 = x[o]; y1, y2 = y[o]
    else:
        x1, x2, y1, y2 = x[k - 1], x[k], y[k - 1], y[k]
    fit = float(x1 + (target - y1) * (x2 - x1) / (y2 - y1))
    log(f"  refit: SD_RATE {fit:.1f} mM/s gives the reference speed {target:.2f} mm/min at D 490")
    return fit, tab


# ---------------------------------------------------------------- B. death runs
def make_floor_module():
    """Write fast_sim_v11_floor.py: fast_sim_v11.py with only the barrier-export line changed (edgeFloor)."""
    src = open("fast_sim_v11.py", encoding="utf-8").read()
    if src.count(FLOOR_OLD) != 1:
        raise RuntimeError("edgeFloor: export line not found exactly once in fast_sim_v11.py")
    new = src.replace(FLOOR_OLD, FLOOR_NEW)
    if not os.path.exists("fast_sim_v11_floor.py") or open("fast_sim_v11_floor.py", encoding="utf-8").read() != new:
        with open("fast_sim_v11_floor.py", "w", encoding="utf-8") as f:
            f.write(new)


def death_one(job):
    import importlib
    import sys
    time.sleep(job.pop("stagger", 0))
    runner.MODEL_MODULE = MODEL
    runner.RUN_HEALTHY = False
    runner._DATA.clear()
    runner.T_ANOX_MS = 2000.0
    runner.DEATH_MS = 90000.0 * SCALE
    ov = dict(job["overrides"])
    ov["SAVE_PROBES_TO"] = os.path.join(job["out"], f"probes_{job['name']}_seed0.npz")
    orig_fs = sys.modules.get("fast_sim_v11")
    if job["setting"] in FLOOR_SETTINGS:              # death_v11 imports fast_sim_v11 inside simulate(): swap it
        sys.modules["fast_sim_v11"] = importlib.import_module("fast_sim_v11_floor")
    try:
        r = runner.run_condition(dict(name=job["name"], seed=0, overrides=ov, out=job["out"]))
    finally:
        if orig_fs is not None:
            sys.modules["fast_sim_v11"] = orig_fs
        else:
            sys.modules.pop("fast_sim_v11", None)
    r.update(sex=job["sex"], setting=job["setting"], kind=job["kind"])
    return r


def death_jobs(out, fit):
    settings = dict((k, dict(D_UM2_S=v)) for k, v in D_SETTINGS.items())
    settings.update({k: dict(v) for k, v in EDGE_SETTINGS.items()})
    if fit is not None:
        settings["D490fit"] = dict(D_UM2_S=D_INSECT, SD_RATE=round(fit, 2))
    jobs = []
    for sex in SEXES:
        base = {**stage16.FROZEN, **stage16.SEX[sex]}
        for st, extra in settings.items():
            jobs.append(dict(name=f"{sex}_{st}_R", sex=sex, setting=st, kind="real", out=out,
                             overrides=dict(base, **extra)))
            for k in ((1,) if SMOKE else (1, 2)):
                jobs.append(dict(name=f"{sex}_{st}_Wdeg{k}", sex=sex, setting=st, kind="rewired", out=out,
                                 overrides=dict(base, **extra, SHUFFLE_CONN=True, SHUFFLE_MODE="degree", SHUFFLE_SEED=k)))
    # male runs are slower: start them first so the pool finishes together
    jobs.sort(key=lambda j: (j["sex"] != "male", j["setting"]))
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
            log(f"  {r.get('tag')} ({r.get('status')}, t50 {r.get('t50_s')})")
    return res


def main():
    t0 = time.time()
    out = os.path.join(runner.OUT_DIR, time.strftime("%Y%m%d_%H%M%S") + "_v11_stage29"
                       + ("_smoke" if SMOKE or SCALE < 1 else ""))
    os.makedirs(out, exist_ok=True)
    log(f"-> {out}")
    if os.environ.get("STAGE29_SKIP_TISSUE") == "1":
        fit = float(os.environ["STAGE29_SDRATE_FIT"]) if os.environ.get("STAGE29_SDRATE_FIT") else None
        log(f"=== A. tissue part skipped; SD_RATE_fit = {fit} ===")
    else:
        log("=== A. tissue only: KCl wave speed against D (female geometry) ===")
        fit, _ = tissue_part(out)
    with open(os.path.join(out, "sdrate_fit.json"), "w") as f:
        json.dump(dict(SD_RATE_fit=fit), f)
    if any(st in FLOOR_SETTINGS for st in EDGE_SETTINGS):
        import hashlib
        make_floor_module()
        h = {f: hashlib.sha256(open(f, "rb").read()).hexdigest() for f in ("fast_sim_v11.py", "fast_sim_v11_floor.py")}
        with open(os.path.join(out, "edgeFloor_core.txt"), "w", encoding="utf-8") as f:
            f.write("fast_sim_v11_floor.py = fast_sim_v11.py with one line changed (stage29 edgeFloor)\n")
            f.write("- " + FLOOR_OLD + "+ " + FLOOR_NEW)
            for k, x in h.items():
                f.write(f"sha256 {k}: {x}\n")
        log("  edgeFloor: fast_sim_v11_floor.py written (one line changed: " + FLOOR_NEW.strip() + ")")
        for k, x in h.items():
            log(f"  sha256 {k}: {x}")
    jobs = death_jobs(out, fit)
    log(f"\n=== B. death runs: {len(jobs)} ===")
    res = pool(jobs, death_one)
    df = pd.DataFrame(res)
    runner.save_summary(df, os.path.join(out, "summary.csv"))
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
                         first_sd_s=first_sd, rate_pre_hz=r.get("rate_pre_mean_hz"),
                         rate_at_m40=g40, slope_hz_per_mV=slope))
    md = pd.DataFrame(meas)
    md.to_csv(os.path.join(out, "measures.csv"), index=False)
    log("\n=== runs ===")
    log(md.round(2).to_string(index=False) if len(md) else "(none)")

    v = {}
    for sex in SEXES:
        for st in list(D_SETTINGS) + ["D490fit"] + list(EDGE_SETTINGS):
            s = md[(md.sex == sex) & (md.setting == st)] if len(md) else md
            if not len(s):
                continue
            rl = s[s.kind == "real"]["t50_s"].astype(float).values
            rw = s[s.kind == "rewired"]["t50_s"].astype(float).values
            if not (len(rl) and len(rw)):
                v[f"{sex}_{st}"] = "incomplete"
                continue
            gap = float(rl.mean() - rw.mean())
            v[f"{sex}_{st}"] = dict(real=round(float(rl.mean()), 2), rewired=[round(float(x), 2) for x in rw],
                                    gap=round(gap, 2), real_after_all=bool(rl.min() > rw.max()),
                                    real_shift_vs_frozen=round(float(rl.mean()) - REAL16[sex], 2),
                                    gap_vs_frozen=round(gap - GAP16[sex], 2))

    def ok(sex, st):
        x = v.get(f"{sex}_{st}")
        return None if not isinstance(x, dict) else (x["real_after_all"] and x["gap"] >= 2.0)

    def verdict(sts):
        res_ = [ok(s, st) for s in SEXES for st in sts]
        return "NOT RUN" if any(r is None for r in res_) else ("PASS" if all(res_) else "FAIL")
    v["H20"] = verdict(["D490", "D490fit"])
    v["H21"] = verdict(["D385", "D1540"])
    v["H25"] = verdict(list(EDGE_SETTINGS))
    gaps = {s: [v[f"{s}_{st}"]["gap"] if isinstance(v.get(f"{s}_{st}"), dict) else None
                for st in ("D385", "D490", "D1540")] for s in SEXES}
    v["expectation_gap_larger_at_lower_D"] = {
        s: (None if None in g else bool(g[0] >= g[1] >= g[2])) for s, g in gaps.items()}
    log("\n=== verdict (H20, H21, H25 fixed before the run; frozen D 770 gaps: female 6.73, male 8.67 s) ===")
    for k, x in v.items():
        log(f"  {k}: {json.dumps(x)}")
    with open(os.path.join(out, "verdict.json"), "w") as f:
        json.dump(v, f, indent=1)
    log(f"\nstage29 finished {time.strftime('%Y-%m-%d %H:%M')} ({(time.time() - t0) / 60:.0f} min)")


if __name__ == "__main__":
    log("stage29 started", time.strftime("%Y-%m-%d %H:%M"))
    main()
