# reanalyse_29_31.py - log row 137. Re-reads the saved per-run files of a stage29 or stage31 run folder and
# recomputes the verdicts with two fixes decided on 16 Nov 2026 (before the female stage29 runs and before stage31):
#   1. Completeness: a setting counts only if its real run AND both rewired runs exist with status "ok" and a finite
#      t50. A hypothesis whose settings are not all complete is reported as INCOMPLETE (with the missing runs), never
#      as PASS or FAIL. (stage29/31 as run compute verdicts from whatever runs finished.)
#   2. First SD is taken over brain cubes only: male cubes whose main neuropil is a nerve-cord / nerve neuropil
#      (ADMN, DMetaN, DProN, MesoAN, MesoLN, MetaLN, PDMN, ProAN, ProCN, ProLN, VProN, CV-unspecified; 1,232 cubes)
#      are excluded. The female grid has none. t50 (fraction of neurons blocked) is unchanged.
# The hypotheses, thresholds and run designs are exactly those of stage29.py (H20, H21, H25) and stage31.py (H26, H27).
# Usage:  python reanalyse_29_31.py runs\<folder>_v11_stage29    (or ..._v11_stage31)
# Writes reanalysis.csv and verdict_complete.json into that folder. numpy and pandas only.
import json
import os
import re
import sys

import numpy as np
import pandas as pd

T_ANOX_S = 2.0
NERVE = re.compile(r"^(ADMN|DMetaN|DProN|MesoAN|MesoLN|MetaLN|PDMN|ProAN|ProCN|ProLN|VProN|CV)")
REAL16 = {"female": 20.51, "male": 22.71}
WDEG16 = {"female": 13.78, "male": 14.04}
GAP16 = {s: REAL16[s] - WDEG16[s] for s in REAL16}
SEXES = ["female", "male"]


def brain_mask(runs_dir, sex):
    reg = np.load(os.path.join(runs_dir, f"geom_{sex}.npz"))["cube_region"]
    return np.array([not NERVE.match(str(r)) for r in reg]), reg


def read_run(folder, tag, mask, reg):
    p = os.path.join(folder, f"row_{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        row = json.loads(f.read().replace("NaN", "null"))
    t50 = row.get("t50_s")
    out = dict(tag=tag, status=row.get("status"), t50_s=t50 if t50 is not None else np.nan,
               rate_pre_hz=row.get("rate_pre_mean_hz"), first_sd_all_s=np.nan, first_sd_brain_s=np.nan,
               first_sd_region=None)
    pc = os.path.join(folder, f"cube_time_{tag}.npy")
    if os.path.exists(pc):
        ct = np.load(pc) / 1000.0
        if np.isfinite(ct).any():
            out["first_sd_all_s"] = float(np.nanmin(ct) - T_ANOX_S)
        cb = np.where(mask[:len(ct)], ct, np.nan) if len(mask) == len(ct) else ct
        if np.isfinite(cb).any():
            out["first_sd_brain_s"] = float(np.nanmin(cb) - T_ANOX_S)
            out["first_sd_region"] = str(reg[int(np.nanargmin(cb))]) if len(reg) == len(cb) else None
    return out


def design(folder):
    name = os.path.basename(os.path.normpath(folder))
    if "stage29" in name:
        sts = ["D385", "D490", "D1540", "edgeActive", "edgeBalanced", "edgeFloor"]
        fit = None
        if os.path.exists(os.path.join(folder, "sdrate_fit.json")):
            fit = json.load(open(os.path.join(folder, "sdrate_fit.json"))).get("SD_RATE_fit")
        if fit is not None:
            sts.append("D490fit")
        return "stage29", {s: list(sts) for s in SEXES}, dict(fit=fit)
    if "stage31" in name:
        lf = {}
        if os.path.exists(os.path.join(folder, "leak_fit.json")):
            lf = json.load(open(os.path.join(folder, "leak_fit.json")))
        return "stage31", {s: ["noEspike", "swap"] + (["noKspike"] if s in lf else []) for s in SEXES}, dict(leak=lf)
    raise SystemExit("folder name must contain stage29 or stage31")


def main(folder):
    runs_dir = os.path.dirname(os.path.normpath(folder))
    stage, sts, extra = design(folder)
    rows, settings = [], {}
    for sex in SEXES:
        mask, reg = brain_mask(runs_dir, sex)
        for st in sts[sex]:
            tags = {"real": [f"{sex}_{st}_R_seed0"], "rewired": [f"{sex}_{st}_Wdeg{k}_seed0" for k in (1, 2)]}
            got, missing = {"real": [], "rewired": []}, []
            for kind, tl in tags.items():
                for t in tl:
                    r = read_run(folder, t, mask, reg)
                    if r is None or r["status"] != "ok" or not np.isfinite(r["t50_s"]):
                        missing.append(t)
                    if r is not None:
                        rows.append(dict(sex=sex, setting=st, kind=kind, **r))
                        if r["status"] == "ok" and np.isfinite(r["t50_s"]):
                            got[kind].append(r)
            entry = dict(complete=not missing, missing=missing)
            if got["real"] and got["rewired"]:
                rl = np.array([x["t50_s"] for x in got["real"]])
                rw = np.array([x["t50_s"] for x in got["rewired"]])
                gap = float(rl.mean() - rw.mean())
                entry.update(real=round(float(rl.mean()), 3), rewired=[round(float(x), 3) for x in rw],
                             gap=round(gap, 2), real_after_all=bool(rl.min() > rw.max()),
                             r=round(gap / GAP16[sex], 2), gap_vs_frozen=round(gap - GAP16[sex], 2),
                             first_sd_brain_real=[round(x["first_sd_brain_s"], 3) for x in got["real"]],
                             first_sd_brain_rewired=[round(x["first_sd_brain_s"], 3) for x in got["rewired"]])
            settings[f"{sex}_{st}"] = entry
    v = {"settings": settings}

    def need(keys):
        miss = [k for k in keys if not settings.get(k, {}).get("complete", False)]
        return miss

    if stage == "stage29":
        def h(sts_):
            keys = [f"{s}_{st}" for s in SEXES for st in sts_]
            if "D490fit" in sts_ and extra["fit"] is None:
                return "NOT RUN (no refit)"
            miss = need(keys)
            if miss:
                return "INCOMPLETE: " + ", ".join(miss)
            ok = all(settings[k]["real_after_all"] and settings[k]["gap"] >= 2.0 for k in keys)
            return "PASS" if ok else "FAIL"
        v["H20"] = h(["D490", "D490fit"])
        v["H21"] = h(["D385", "D1540"])
        v["H25"] = h(["edgeActive", "edgeBalanced", "edgeFloor"])
        v["expectation_gap_larger_at_lower_D"] = {}
        for s in SEXES:
            ks = [f"{s}_{st}" for st in ("D385", "D490", "D1540")]
            if need(ks):
                v["expectation_gap_larger_at_lower_D"][s] = "INCOMPLETE"
            else:
                g = [settings[k]["gap"] for k in ks]
                v["expectation_gap_larger_at_lower_D"][s] = bool(g[0] >= g[1] >= g[2])
    else:
        for s in SEXES:
            kK, kE, kS = f"{s}_noKspike", f"{s}_noEspike", f"{s}_swap"
            if s not in extra["leak"]:
                v[f"H26_{s}"] = "NOT RUN (no leak calibration)"
            elif need([kK, kE]):
                v[f"H26_{s}"] = "INCOMPLETE: " + ", ".join(need([kK, kE]))
            else:
                rK, rE = settings[kK]["r"], settings[kE]["r"]
                v[f"H26_{s}"] = ("through K+ released by firing (as built into the model; a mechanism check)" if rK <= 0.33 and rE >= 0.67 else
                                 "through the energy cost of spikes" if rK >= 0.67 and rE <= 0.33 else
                                 "both routes contribute") + f" (r_K {rK}, r_E {rE})"
            if need([kS]):
                v[f"H27_{s}"] = "INCOMPLETE: " + ", ".join(need([kS]))
            else:
                rS = settings[kS]["r"]
                v[f"H27_{s}"] = ("placement adds little beyond firing" if rS >= 0.67 else
                                 "local placement carries most" if rS <= 0.33 else "placement partly matters") + \
                                f" (r_S {rS})"
    pd.DataFrame(rows).to_csv(os.path.join(folder, "reanalysis.csv"), index=False)
    with open(os.path.join(folder, "verdict_complete.json"), "w") as f:
        json.dump(v, f, indent=1)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for k, x in v.items():
        if k != "settings":
            print(f"{k}: {x}")
    for k, x in settings.items():
        print(f"  {k}: {json.dumps(x)}")


if __name__ == "__main__":
    main(sys.argv[1])
