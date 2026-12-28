"""استخراج خودکار نمونه‌های خطا و موارد مرزی پروژه City Router (گام ۸ — تسک کدنویسی: سپهر صابری).

این اسکریپت:
1. خروجی پیش‌بینی خارج‌ازنمونه (out-of-fold) مدل Random Forest را روی ۲۰۰ نقشه می‌سازد
   و تمام خطاهای FN (بن‌بست از دست رفته) و FP (هشدار اشتباه) را استخراج می‌کند.
2. موارد مرزی لایه مسیریابی را پیدا می‌کند:
   - نقشه‌هایی که A* هیچ صرفه‌جویی نسبت به BFS نداشته (cost_diff == 0)
   - نقشه‌هایی که A* تعداد گام بیشتری از BFS برداشته است
   - نقشه‌هایی که Weighted A* (w=1.5) پاسخ غیراپتیمال (گران‌تر از A* بهینه) برگردانده است
3. جداول خطا را در پوشه data/ ذخیره می‌کند تا توسط اعضای داده و مستندسازی بررسی شوند.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# امکان ایمپورت ماژول مقایسه گام ۷ یا استفاده از مسیر هم‌جوار
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from city_router_comparison import (
    DEAD_END_FEATURES,
    build_dead_end_features,
    compare_routing_algorithms,
    load_city_maps,
)


def extract_all_errors(csv_path=os.path.join("data", "city_router_dataset.csv"), out_dir="data"):
    """تمام خطاهای طبقه‌بندی بن‌بست و موارد مرزی مسیریابی را استخراج و ذخیره می‌کند."""
    city_df, grids, traffics = load_city_maps(csv_path)
    feat_df, X, y = build_dead_end_features(city_df, grids)

    # پیش‌بینی خارج‌ازنمونه (OOF) با ۵-Fold Stratified CV و random_state=42
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(y), dtype=int)
    oof_prob = np.zeros(len(y), dtype=float)
    for tr_idx, te_idx in cv.split(X, y):
        pipe = make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        )
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        oof_pred[te_idx] = pipe.predict(X.iloc[te_idx])
        oof_prob[te_idx] = pipe.predict_proba(X.iloc[te_idx])[:, 1]

    feat_df["rf_oof_pred"] = oof_pred
    feat_df["rf_oof_prob"] = np.round(oof_prob, 3)
    feat_df["error_type"] = np.where(
        (y == 1) & (oof_pred == 0), "FN (Missed Dead-End)",
        np.where((y == 0) & (oof_pred == 1), "FP (False Alarm)", "Correct"),
    )

    ml_errors = feat_df[feat_df["error_type"] != "Correct"][[
        "map_id", "error_type", "is_dead_end", "rf_oof_pred", "rf_oof_prob",
        "wall_density", "min_end_deg", "min_local_reach3", "min_local_reach5", "min_local_reach8", "mid_open_ratio",
    ]].sort_values(["error_type", "wall_density"])

    # استخراج موارد مرزی مسیریابی
    rdf = compare_routing_algorithms(grids, traffics)
    ok = rdf[rdf["success"]].copy()
    ok["astar_saving_cost"] = ok["bfs_cost"] - ok["astar_cost"]
    ok["astar_extra_steps"] = ok["astar_steps"] - ok["bfs_steps"]
    ok["wastar_suboptimal_cost"] = ok["wastar_cost"] - ok["astar_cost"]

    no_saving = ok[ok["astar_saving_cost"] == 0]
    wastar_subopt = ok[ok["wastar_suboptimal_cost"] > 0]
    more_steps = ok[ok["astar_extra_steps"] > 0]

    os.makedirs(out_dir, exist_ok=True)
    ml_errors.to_csv(os.path.join(out_dir, "rf_error_cases.csv"), index=False)
    ok[[
        "map_id", "bfs_cost", "astar_cost", "wastar_cost",
        "bfs_steps", "astar_steps", "astar_saving_cost", "astar_extra_steps", "wastar_suboptimal_cost",
    ]].to_csv(os.path.join(out_dir, "routing_edge_cases.csv"), index=False)

    summary = {
        "n_fn": int((ml_errors["error_type"] == "FN (Missed Dead-End)").sum()),
        "n_fp": int((ml_errors["error_type"] == "FP (False Alarm)").sum()),
        "n_no_saving": int(len(no_saving)),
        "n_wastar_subopt": int(len(wastar_subopt)),
        "n_more_steps": int(len(more_steps)),
        "fn_map_ids": ml_errors[ml_errors["error_type"] == "FN (Missed Dead-End)"]["map_id"].tolist(),
        "fp_map_ids": ml_errors[ml_errors["error_type"] == "FP (False Alarm)"]["map_id"].tolist(),
        "no_saving_ids": no_saving["map_id"].tolist(),
        "wastar_subopt_ids": wastar_subopt["map_id"].tolist(),
    }
    return summary, ml_errors, ok


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    summary, ml_err, ok_df = extract_all_errors(
        os.path.join(base, "data", "city_router_dataset.csv"),
        os.path.join(base, "data"),
    )
    print("=== Dead-End RF Out-of-Fold Errors (200 maps) ===")
    print(f"FN (Missed Dead-End): {summary['n_fn']} | map_ids: {summary['fn_map_ids']}")
    print(f"FP (False Alarm):     {summary['n_fp']} | map_ids: {summary['fp_map_ids']}")
    print("\n=== Routing Edge Cases (129 solvable maps) ===")
    print(f"A* zero saving vs BFS: {summary['n_no_saving']} | map_ids: {summary['no_saving_ids']}")
    print(f"Weighted A* suboptimal: {summary['n_wastar_subopt']} | map_ids: {summary['wastar_subopt_ids']}")
    print(f"A* longer steps than BFS: {summary['n_more_steps']} / {len(ok_df)}")
