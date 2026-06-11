import json
import numpy as np
import pandas as pd
import joblib

VAL_PATH = "data/val_noleak.csv"

TEAM_MODEL_PATH = "artifacts/team_logreg_noleak.joblib"
PRIORITY_MODEL_PATH = "artifacts/priority_logreg_noleak.joblib"

OUT_PATH = "artifacts/threshold_sweep_noleak_multi.json"

TEAM_THRESHOLDS = [0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25, 0.28, 0.30, 0.35, 0.40, 0.45, 0.50]
PRI_THRESHOLDS  = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

def score_subset(mask, pred_team, y_team, pred_pri, y_pri):
    k = int(mask.sum())
    if k == 0:
        return {"n_auto": 0}

    return {
        "n_auto": k,
        "auto_team_acc": float((pred_team[mask] == y_team[mask]).mean()),
        "auto_priority_acc": float((pred_pri[mask] == y_pri[mask]).mean()),
        "auto_both_acc": float(((pred_team[mask] == y_team[mask]) & (pred_pri[mask] == y_pri[mask])).mean()),
    }

def main():
    df = pd.read_csv(VAL_PATH)
    X = df["text"].astype(str).values

    team = joblib.load(TEAM_MODEL_PATH)
    pri = joblib.load(PRIORITY_MODEL_PATH)

    proba_team = team.predict_proba(X)
    proba_pri = pri.predict_proba(X)

    conf_team = np.max(proba_team, axis=1)
    conf_pri = np.max(proba_pri, axis=1)

    y_team = df["queue_label"].astype(str).values
    y_pri = df["priority_label"].astype(str).values

    pred_team = team.predict(X)
    pred_pri = pri.predict(X)

    n = len(df)
    results = []

    # MODE A: TEAM_ONLY
    for tt in TEAM_THRESHOLDS:
        mask = conf_team >= tt
        row = {"mode": "TEAM_ONLY", "team_t": float(tt), "pri_t": None, "auto_route_pct": float(mask.mean())}
        row.update(score_subset(mask, pred_team, y_team, pred_pri, y_pri))
        results.append(row)

    # MODE B: PRIORITY_ONLY
    for pt in PRI_THRESHOLDS:
        mask = conf_pri >= pt
        row = {"mode": "PRIORITY_ONLY", "team_t": None, "pri_t": float(pt), "auto_route_pct": float(mask.mean())}
        row.update(score_subset(mask, pred_team, y_team, pred_pri, y_pri))
        results.append(row)

    # MODE C: BOTH
    for tt in TEAM_THRESHOLDS:
        for pt in PRI_THRESHOLDS:
            mask = (conf_team >= tt) & (conf_pri >= pt)
            row = {"mode": "BOTH", "team_t": float(tt), "pri_t": float(pt), "auto_route_pct": float(mask.mean())}
            row.update(score_subset(mask, pred_team, y_team, pred_pri, y_pri))
            results.append(row)

    # Save
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"n_val": int(n), "results": results}, f, indent=2)

    def topk(mode, k=10):
        r = [x for x in results if x["mode"] == mode and x.get("n_auto", 0) > 0]
        # Prefer high both_acc, but also require some coverage (>=2% by default)
        r = sorted(
            r,
            key=lambda x: (x.get("auto_both_acc", -1.0), x["auto_route_pct"]),
            reverse=True
        )
        return r[:k]

    print("Saved:", OUT_PATH)

    print("\n=== TOP TEAM_ONLY (best both_acc then coverage) ===")
    for r in topk("TEAM_ONLY", 12):
        print(f"team_t={r['team_t']:.2f} | auto%={r['auto_route_pct']*100:5.1f} | both_acc={r.get('auto_both_acc')} | n_auto={r['n_auto']}")

    print("\n=== TOP BOTH (best both_acc then coverage) ===")
    for r in topk("BOTH", 12):
        print(f"team_t={r['team_t']:.2f} pri_t={r['pri_t']:.2f} | auto%={r['auto_route_pct']*100:5.1f} | both_acc={r.get('auto_both_acc')} | n_auto={r['n_auto']}")

if __name__ == "__main__":
    main()
