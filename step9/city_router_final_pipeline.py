"""پایپ‌لاین نهایی و تمیز پروژه مسیریاب هوشمند شهری (گام ۹ — تسک کدنویسی: سپهر صابری).

این فایل تمام مراحل پروژه را به‌صورت خودکار، بدون خطا و قابل‌بازتولید اجرا می‌کند:
1. بازسازی و راستی‌آزمایی ۲۰۰ نقشه شهری (seed=42)
2. مقایسه منصفانه BFS، Dijkstra، A* (w=1.0) و Weighted A* (w=1.5)
3. ارزیابی ۱۰ بار Stratified 5-Fold CV برای پیش‌بینی بن‌بست
4. تولید ۴ نمودار نهایی استاندارد (دارای عنوان، برچسب محور و راهنما) در پوشه figures/
5. اجرای تست‌های صحت‌سنجی (assert) روی تمام نتایج کلیدی
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from city_router_comparison import (
    bootstrap_ci_pct_saving,
    build_dead_end_features,
    compare_routing_algorithms,
    evaluate_dead_end_repeated_cv,
    load_city_maps,
    run_astar,
    run_bfs,
)


def generate_final_figures(rdf, ok, cv_summary, agg_cm, grids, traffics, fig_dir="figures"):
    """چهار نمودار نهایی پروژه را با عنوان، محور و قالب خوانا تولید و ذخیره می‌کند."""
    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.grid": True, "grid.alpha": 0.3})

    # نمودار ۱: مقایسه هزینه ترافیک و گره‌های بازشده الگوریتم‌های مسیریابی
    labels = ["BFS\n(Baseline)", "Dijkstra\n(w=0.0)", "A*\n(w=1.0)", "Weighted A*\n(w=1.5)"]
    costs = [ok["bfs_cost"].mean(), ok["dijk_cost"].mean(), ok["astar_cost"].mean(), ok["wastar_cost"].mean()]
    exps = [ok["bfs_exp"].mean(), ok["dijk_exp"].mean(), ok["astar_exp"].mean(), ok["wastar_exp"].mean()]
    colors = ["#94a3b8", "#6366f1", "#0f766e", "#f59e0b"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    b1 = axes[0].bar(labels, costs, color=colors, edgecolor="#1e293b", linewidth=0.7)
    axes[0].set_title("Mean Traffic Cost (129 Solvable Maps)")
    axes[0].set_ylabel("Total Traffic Cost (lower is better)")
    axes[0].set_ylim(0, 84)
    for bar, v in zip(b1, costs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.2f}", ha="center", fontweight="bold")

    b2 = axes[1].bar(labels, exps, color=colors, edgecolor="#1e293b", linewidth=0.7)
    axes[1].set_title("Mean Expanded Nodes (129 Solvable Maps)")
    axes[1].set_ylabel("Expanded Nodes (lower is better)")
    axes[1].set_ylim(0, 145)
    for bar, v in zip(b2, exps):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.2f}", ha="center", fontweight="bold")

    fig.suptitle("City Router — Routing Algorithm Comparison (Step 7 & 9)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig1_routing_comparison.png"), dpi=160)
    plt.close(fig)

    # نمودار ۲: مقایسه مدل‌های پیش‌بینی بن‌بست (10x Stratified 5-Fold CV)
    m_names = list(cv_summary.index)
    f1_m = cv_summary[("f1", "mean")].to_numpy()
    f1_s = cv_summary[("f1", "std")].to_numpy()
    rec_m = cv_summary[("recall", "mean")].to_numpy()
    x = np.arange(len(m_names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(x - w / 2, f1_m, w, yerr=f1_s, capsize=4, label="F1-Score (mean ± std)", color="#0f766e")
    ax.bar(x + w / 2, rec_m, w, label="Dead-End Recall (mean)", color="#3b82f6")
    ax.set_xticks(x)
    ax.set_xticklabels(m_names, rotation=12)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Dead-End Prediction — 10x Stratified 5-Fold CV (200 Maps)")
    ax.legend(loc="upper left", frameon=True)
    for xi, fm, rm in zip(x, f1_m, rec_m):
        ax.text(xi - w / 2, fm + 0.03, f"{fm:.3f}", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, rm + 0.02, f"{rm:.3f}", ha="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig2_dead_end_cv.png"), dpi=160)
    plt.close(fig)

    # نمودار ۳: ماتریس درهم‌ریختگی تجمعی Random Forest (میانگین هر تکرار از ۲۰۰ نقشه)
    avg_cm = agg_cm["Random Forest"] / 10.0
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(avg_cm, cmap="Greens")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Solvable", "Pred: Dead-End"])
    ax.set_yticklabels(["True: Solvable", "True: Dead-End"])
    ax.set_title("Random Forest Mean Confusion Matrix\n(Averaged across 10x 5-Fold CV)")
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            val = avg_cm[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    color="white" if val > avg_cm.max() / 2 else "#0f172a", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig3_rf_confusion_matrix.png"), dpi=160)
    plt.close(fig)

    # نمودار ۴: مقایسه مسیر BFS و A* روی یک نقشه نمونه با صرفه‌جویی بالا
    best_id = int(ok.assign(sav=ok["bfs_cost"] - ok["astar_cost"]).sort_values("sav", ascending=False).iloc[0]["map_id"])
    g_m, t_m = grids[best_id], traffics[best_id]
    rb, _, cb, eb, _ = run_bfs(g_m, t_m)
    ra, _, ca, ea, _ = run_astar(g_m, t_m, 1.0)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    display = t_m.astype(float).copy()
    display[g_m == 1] = np.nan
    cmap = plt.cm.YlOrRd.copy()
    cmap.set_bad(color="#1e293b")
    im = ax.imshow(display, cmap=cmap, vmin=1, vmax=5)
    by, bx = zip(*rb)
    ay, ax_p = zip(*ra)
    ax.plot(bx, by, color="#2563eb", linewidth=2.6, linestyle="--", label=f"BFS (cost={cb}, exp={eb})")
    ax.plot(ax_p, ay, color="#059669", linewidth=2.8, label=f"A* w=1.0 (cost={ca}, exp={ea})")
    ax.scatter([0], [0], s=140, color="#22c55e", edgecolor="black", zorder=5, label="Start (0,0)")
    ax.scatter([14], [9], s=140, color="#ef4444", edgecolor="black", marker="s", zorder=5, label="Goal (9,14)")
    ax.set_title(f"Showcase Map #{best_id}: BFS vs Traffic-Aware A* (Saving {cb - ca} cost)", pad=12)
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")
    ax.grid(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=9, frameon=True)
    fig.colorbar(im, ax=ax, label="Traffic Cost (1=low, 5=high)", shrink=0.82)
    plt.savefig(os.path.join(fig_dir, "fig4_showcase_route.png"), dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def run_final_pipeline(csv_path=None, fig_dir=None):
    """اجرای کامل پایپ‌لاین نهایی همراه با assertهای راستی‌آزمایی."""
    base = os.path.dirname(os.path.abspath(__file__))
    if csv_path is None:
        csv_path = os.path.join(base, "data", "city_router_dataset.csv")
    if fig_dir is None:
        fig_dir = os.path.join(base, "figures")

    city_df, grids, traffics = load_city_maps(csv_path)
    rdf = compare_routing_algorithms(grids, traffics)
    ok = rdf[rdf["success"]].copy()

    # تست‌های صحت‌سنجی قطعی
    assert len(rdf) == 200, "تعداد نقشه‌ها باید ۲۰۰ باشد."
    assert len(ok) == 129, "تعداد نقشه‌های حل‌پذیر باید ۱۲۹ باشد."
    assert np.allclose(ok["dijk_cost"], ok["astar_cost"]), "A* بهینه (w=1.0) باید دقیقاً هم‌هزینه Dijkstra باشد!"
    assert (ok["astar_cost"] <= ok["bfs_cost"]).all(), "هزینه A* بهینه نباید از BFS بیشتر شود!"
    assert (ok["wastar_cost"] >= ok["astar_cost"]).all(), "هزینه Weighted A* نباید کمتر از بهینه واقعی باشد!"

    _, X, y = build_dead_end_features(city_df, grids)
    _, cv_summary, agg_cm = evaluate_dead_end_repeated_cv(X, y, n_repeats=10, n_splits=5)
    generate_final_figures(rdf, ok, cv_summary, agg_cm, grids, traffics, fig_dir=fig_dir)

    pt, lo, hi = bootstrap_ci_pct_saving(ok["bfs_cost"], ok["astar_cost"])
    print("ALL ASSERTIONS PASSED!")
    print(f"Maps: {len(rdf)} | Solvable: {len(ok)} ({100*len(ok)/len(rdf):.1f}%)")
    print(f"A* vs BFS saving: {pt:.2f}% (95% CI: [{lo:.2f}, {hi:.2f}])")
    print(f"Figures saved to: {fig_dir}")
    return rdf, ok, cv_summary, agg_cm


if __name__ == "__main__":
    run_final_pipeline()
