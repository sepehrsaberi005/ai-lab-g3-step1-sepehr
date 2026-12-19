"""کد محاسبه معیارهای ارزیابی پروژه City Router (گام ۶، تسک کدنویسی: سپهر صابری).

این فایل سه کار می‌کند:
1. ۲۰۰ نقشه شهری را همانند گام ۵ بازسازی می‌کند و با فایل داده تطبیق می‌دهد.
2. معیارهای مسیریابی (هزینه ترافیک، طول مسیر، گره بازشده، درصد موفقیت، درصد برتری A* بر BFS) را حساب می‌کند.
3. معیارهای طبقه‌بندی بن‌بست (accuracy، precision، recall، F1، ماتریس درهم‌ریختگی) را حساب می‌کند.
"""
import heapq
import os
import time
from collections import deque

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

GRID_H, GRID_W = 10, 15
ORIGIN = (0, 0)
TARGET = (GRID_H - 1, GRID_W - 1)
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def load_city_maps(csv_path=os.path.join("data", "city_router_dataset.csv")):
    """۲۰۰ نقشه را با همان seed گام ۵ بازسازی می‌کند و مجموع موانع را با فایل داده تطبیق می‌دهد."""
    city_df = pd.read_csv(csv_path)
    gen = np.random.default_rng(42)
    grids, traffics = [], []
    for _ in range(len(city_df)):
        wall_prob = round(float(gen.uniform(0.18, 0.32)), 3)
        g = (gen.random((GRID_H, GRID_W)) < wall_prob).astype(int)
        g[ORIGIN] = 0
        g[TARGET] = 0
        t = gen.integers(1, 6, size=(GRID_H, GRID_W))
        grids.append(g)
        traffics.append(t)
    assert np.array_equal([int(g.sum()) for g in grids], city_df["obstacle_count"].to_numpy()), "Grid checksum mismatch"
    return city_df, grids, traffics


def _trace(parent, end):
    route, node = [], end
    while node is not None:
        route.append(node)
        node = parent[node]
    return route[::-1]


def run_bfs(grid, traffic):
    """خط پایه گام ۴: کوتاه‌ترین مسیر از نظر تعداد گام. خروجی: (مسیر، گام، هزینه ترافیک، گره بازشده، زمان ms)."""
    t0 = time.perf_counter()
    queue, parent, expanded = deque([ORIGIN]), {ORIGIN: None}, 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == TARGET:
            route = _trace(parent, TARGET)
            return route, len(route) - 1, sum(int(traffic[p]) for p in route[1:]), expanded, (time.perf_counter() - t0) * 1000
        for dr, dc in DIRECTIONS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < GRID_H and 0 <= nxt[1] < GRID_W and grid[nxt] == 0 and nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    return None, np.nan, np.nan, expanded, (time.perf_counter() - t0) * 1000


def run_astar(grid, traffic, weight=1.0):
    """A* آگاه به ترافیک با هیوریستیک منهتن (w=1 بهینه، w>1 سریع‌تر ولی بدون تضمین بهینگی)."""
    t0 = time.perf_counter()

    def h(p):
        return abs(p[0] - TARGET[0]) + abs(p[1] - TARGET[1])

    heap, best, parent, expanded = [(weight * h(ORIGIN), 0, ORIGIN)], {ORIGIN: 0}, {ORIGIN: None}, 0
    while heap:
        _, g, cell = heapq.heappop(heap)
        if g > best.get(cell, float("inf")):
            continue
        expanded += 1
        if cell == TARGET:
            route = _trace(parent, TARGET)
            return route, len(route) - 1, g, expanded, (time.perf_counter() - t0) * 1000
        for dr, dc in DIRECTIONS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < GRID_H and 0 <= nxt[1] < GRID_W and grid[nxt] == 0:
                cand = g + int(traffic[nxt])
                if cand < best.get(nxt, float("inf")):
                    best[nxt], parent[nxt] = cand, cell
                    heapq.heappush(heap, (cand + weight * h(nxt), cand, nxt))
    return None, np.nan, np.nan, expanded, (time.perf_counter() - t0) * 1000


def routing_metrics(grids, traffics):
    """یک ردیف برای هر نقشه با هزینه، گام و گره بازشده هر سه الگوریتم؛ نقشه‌های بن‌بست ردیف success=False می‌گیرند."""
    rows = []
    for i, (g, t) in enumerate(zip(grids, traffics)):
        rb, sb, cb, eb, tb = run_bfs(g, t)
        ra, sa, ca, ea, ta = run_astar(g, t, 1.0)
        rw, sw, cw, ew, tw = run_astar(g, t, 1.5)
        rows.append({"map_id": i, "success": rb is not None,
                     "bfs_steps": sb, "bfs_cost": cb, "bfs_exp": eb, "bfs_ms": tb,
                     "astar_steps": sa, "astar_cost": ca, "astar_exp": ea, "astar_ms": ta,
                     "wastar_steps": sw, "wastar_cost": cw, "wastar_exp": ew, "wastar_ms": tw})
    return pd.DataFrame(rows)


def routing_summary(df):
    """خلاصه معیارها روی نقشه‌های حل‌پذیر: میانگین‌ها، درصد صرفه‌جویی و درصد نقشه‌هایی که A* از BFS بهتر بود."""
    ok = df[df["success"]]
    return {
        "success_rate_pct": 100.0 * df["success"].mean(),
        "n_solvable": int(len(ok)),
        "bfs_cost": ok["bfs_cost"].mean(), "astar_cost": ok["astar_cost"].mean(), "wastar_cost": ok["wastar_cost"].mean(),
        "bfs_steps": ok["bfs_steps"].mean(), "astar_steps": ok["astar_steps"].mean(),
        "bfs_exp": ok["bfs_exp"].mean(), "astar_exp": ok["astar_exp"].mean(), "wastar_exp": ok["wastar_exp"].mean(),
        "cost_saving_pct": 100.0 * (ok["bfs_cost"].mean() - ok["astar_cost"].mean()) / ok["bfs_cost"].mean(),
        "node_saving_pct": 100.0 * (ok["bfs_exp"].mean() - ok["wastar_exp"].mean()) / ok["bfs_exp"].mean(),
        "astar_strictly_better_pct": 100.0 * (ok["astar_cost"] < ok["bfs_cost"]).mean(),
    }


def classification_metrics(y_true, y_pred):
    """معیارهای کلاس مثبت (بن‌بست = ۱): accuracy، precision، recall، F1 و ماتریس درهم‌ریختگی [[TN, FP], [FN, TP]]."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


if __name__ == "__main__":
    city_df, grids, traffics = load_city_maps()
    summary = routing_summary(routing_metrics(grids, traffics))
    for k, v in summary.items():
        print(f"{k}: {v:.2f}" if isinstance(v, float) else f"{k}: {v}")
