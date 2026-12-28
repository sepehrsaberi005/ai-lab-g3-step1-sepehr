"""ماژول مقایسه منصفانه الگوریتم‌های پروژه City Router (گام ۷ — تسک کدنویسی: سپهر صابری).

این ماژول روی همان ۲۰۰ نقشه شهری گام ۵ و ۶ (بازسازی‌شده با seed=42 و تطبیق‌شده با city_router_dataset.csv)
دو لایه مقایسه منصفانه را پیاده‌سازی می‌کند:
1. لایه مسیریابی: مقایسه BFS (خط پایه گام ۴)، Dijkstra (بهینه بدون هیوریستیک)، A* (w=1.0)،
   Weighted A* (w=1.5) و نمایش یادگیری تقویتی جدولی (Q-learning) روی یک نقشه نمونه.
2. لایه پیش‌بینی بن‌بست: مقایسه Dummy، k-NN، Logistic Regression، Decision Tree و Random Forest
   با همان تقسیم‌های Stratified 5-Fold CV و مقیاس‌گذاری درون Pipeline (بدون نشت داده).
"""
import heapq
import os
import time
from collections import deque

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

GRID_H, GRID_W = 10, 15
ORIGIN = (0, 0)
TARGET = (GRID_H - 1, GRID_W - 1)
DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]

DEAD_END_FEATURES = [
    "wall_density", "obstacle_count", "free_cells", "avg_traffic_cost", "traffic_std",
    "min_end_deg", "min_local_reach3", "min_local_reach5", "min_local_reach8", "mid_open_ratio",
]


def load_city_maps(csv_path=os.path.join("data", "city_router_dataset.csv")):
    """۲۰۰ نقشه را با seed=42 بازسازی و با تعداد موانع فایل داده راستی‌آزمایی می‌کند."""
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
    assert np.array_equal([int(g.sum()) for g in grids], city_df["obstacle_count"].to_numpy()), (
        "خطا: تعداد موانع نقشه‌های بازسازی‌شده با فایل CSV هم‌خوان نیست!"
    )
    return city_df, grids, traffics


def _trace(parent, end):
    """بازسازی مسیر از مبدأ تا مقصد با استفاده از دیکشنری والد."""
    route, node = [], end
    while node is not None:
        route.append(node)
        node = parent[node]
    return route[::-1]


def _manhattan(pt, goal=TARGET):
    """فاصله منهتن (هیوریستیک قابل‌قبول وقتی حداقل وزن ترافیک >= ۱ باشد)."""
    return abs(pt[0] - goal[0]) + abs(pt[1] - goal[1])


def run_bfs(grid, traffic):
    """خط پایه گام ۴: کمینه کردن تعداد گام بدون در نظر گرفتن وزن ترافیک."""
    t0 = time.perf_counter()
    queue, parent, expanded = deque([ORIGIN]), {ORIGIN: None}, 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == TARGET:
            route = _trace(parent, TARGET)
            cost = sum(int(traffic[p]) for p in route[1:])
            return route, len(route) - 1, cost, expanded, (time.perf_counter() - t0) * 1000.0
        for dr, dc in DIRECTIONS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < GRID_H and 0 <= nxt[1] < GRID_W and grid[nxt] == 0 and nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    return None, np.nan, np.nan, expanded, (time.perf_counter() - t0) * 1000.0


def run_dijkstra(grid, traffic):
    """روش دوم مقایسه‌ای: جستجوی یکنواخت هزینه (بهینه از نظر ترافیک، بدون هیوریستیک)."""
    return run_astar(grid, traffic, weight=0.0)


def run_astar(grid, traffic, weight=1.0):
    """A* آگاه به ترافیک. weight=0.0 معادل Dijkstra، weight=1.0 بهینه، weight>1.0 سریع‌تر ولی بدون تضمین بهینگی."""
    t0 = time.perf_counter()
    h0 = weight * _manhattan(ORIGIN)
    heap, best, parent, expanded = [(h0, 0, ORIGIN)], {ORIGIN: 0}, {ORIGIN: None}, 0
    while heap:
        _, g, cell = heapq.heappop(heap)
        if g > best.get(cell, float("inf")):
            continue
        expanded += 1
        if cell == TARGET:
            route = _trace(parent, TARGET)
            return route, len(route) - 1, g, expanded, (time.perf_counter() - t0) * 1000.0
        for dr, dc in DIRECTIONS:
            nxt = (cell[0] + dr, cell[1] + dc)
            if 0 <= nxt[0] < GRID_H and 0 <= nxt[1] < GRID_W and grid[nxt] == 0:
                cand = g + int(traffic[nxt])
                if cand < best.get(nxt, float("inf")):
                    best[nxt], parent[nxt] = cand, cell
                    heapq.heappush(heap, (cand + weight * _manhattan(nxt), cand, nxt))
    return None, np.nan, np.nan, expanded, (time.perf_counter() - t0) * 1000.0


def run_q_learning_demo(grid, traffic, episodes=2500, alpha=0.25, gamma=0.98, seed=42):
    """نمایش آموزشی یادگیری تقویتی جدولی (Q-learning) روی یک نقشه ثابت برای مقایسه با A* (اسلاید ۳۴).

    هر گام پاداش منفی برابر هزینه ترافیک خانه بعدی دارد؛ برخورد به دیوار جریمه -10 دارد
    و رسیدن به مقصد پاداش +100 می‌گیرد.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q_table = np.zeros((GRID_H, GRID_W, 4), dtype=float)
    episode_costs = []

    for ep in range(episodes):
        eps = max(0.05, 1.0 - ep / (0.8 * episodes))
        state = ORIGIN
        steps = 0
        reached = False
        while steps < 250:
            if rng.random() < eps:
                action = int(rng.integers(4))
            else:
                action = int(np.argmax(q_table[state[0], state[1]]))
            dr, dc = DIRECTIONS[action]
            nr, nc = state[0] + dr, state[1] + dc
            if not (0 <= nr < GRID_H and 0 <= nc < GRID_W) or grid[nr, nc] == 1:
                reward = -10.0
                nxt = state
            elif (nr, nc) == TARGET:
                reward = 100.0 - float(traffic[nr, nc])
                nxt = (nr, nc)
                reached = True
            else:
                reward = -float(traffic[nr, nc])
                nxt = (nr, nc)
            target_q = reward if reached else reward + gamma * float(np.max(q_table[nxt[0], nxt[1]]))
            q_table[state[0], state[1], action] += alpha * (target_q - q_table[state[0], state[1], action])
            state = nxt
            steps += 1
            if reached:
                break
        if reached:
            episode_costs.append(steps)

    # استخراج مسیر حریصانه پس از آموزش
    route, visited = [ORIGIN], {ORIGIN}
    cur = ORIGIN
    for _ in range(200):
        if cur == TARGET:
            break
        q_vals = q_table[cur[0], cur[1]].copy()
        for a, (dr, dc) in enumerate(DIRECTIONS):
            nr, nc = cur[0] + dr, cur[1] + dc
            if not (0 <= nr < GRID_H and 0 <= nc < GRID_W) or grid[nr, nc] == 1 or (nr, nc) in visited:
                q_vals[a] = -1e9
        best_a = int(np.argmax(q_vals))
        if q_vals[best_a] <= -1e8:
            break
        cur = (cur[0] + DIRECTIONS[best_a][0], cur[1] + DIRECTIONS[best_a][1])
        route.append(cur)
        visited.add(cur)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if route[-1] == TARGET:
        cost = sum(int(traffic[p]) for p in route[1:])
        return route, len(route) - 1, cost, episodes, elapsed_ms
    return None, np.nan, np.nan, episodes, elapsed_ms


def compare_routing_algorithms(grids, traffics):
    """اجرای منصفانه هر چهار الگوریتم قطعی روی تمام ۲۰۰ نقشه."""
    rows = []
    for i, (g, t) in enumerate(zip(grids, traffics)):
        rb, sb, cb, eb, tb = run_bfs(g, t)
        rd, sd, cd, ed, td = run_dijkstra(g, t)
        ra, sa, ca, ea, ta = run_astar(g, t, 1.0)
        rw, sw, cw, ew, tw = run_astar(g, t, 1.5)
        rows.append({
            "map_id": i, "success": rb is not None,
            "bfs_steps": sb, "bfs_cost": cb, "bfs_exp": eb, "bfs_ms": tb,
            "dijk_steps": sd, "dijk_cost": cd, "dijk_exp": ed, "dijk_ms": td,
            "astar_steps": sa, "astar_cost": ca, "astar_exp": ea, "astar_ms": ta,
            "wastar_steps": sw, "wastar_cost": cw, "wastar_exp": ew, "wastar_ms": tw,
        })
    return pd.DataFrame(rows)


def bootstrap_ci_pct_saving(base_costs, new_costs, n_boot=2000, seed=42):
    """بازه اطمینان ۹۵ درصد bootstrap برای درصد کاهش میانگین هزینه."""
    rng = np.random.default_rng(seed)
    base_costs = np.asarray(base_costs, dtype=float)
    new_costs = np.asarray(new_costs, dtype=float)
    n = len(base_costs)
    samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b = base_costs[idx].mean()
        samples.append(100.0 * (b - new_costs[idx].mean()) / b)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    point = 100.0 * (base_costs.mean() - new_costs.mean()) / base_costs.mean()
    return float(point), float(lo), float(hi)


def _cell_degree(grid, pt):
    r, c = pt
    return sum(1 for dr, dc in DIRECTIONS if 0 <= r + dr < GRID_H and 0 <= c + dc < GRID_W and grid[r + dr, c + dc] == 0)


def _reach_count(grid, start, max_depth):
    q, seen = deque([(start, 0)]), {start}
    while q:
        (r, c), d = q.popleft()
        if d == max_depth:
            continue
        for dr, dc in DIRECTIONS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID_H and 0 <= nc < GRID_W and grid[nr, nc] == 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), d + 1))
    return len(seen)


def build_dead_end_features(city_df, grids):
    """ساخت دقیق همان ۱۰ ویژگی گام ۵ و ۶ برای پیش‌بینی بن‌بست."""
    df = city_df.copy()
    df["is_dead_end"] = (~df["is_solvable"]).astype(int)
    df["min_end_deg"] = [min(_cell_degree(g, ORIGIN), _cell_degree(g, TARGET)) for g in grids]
    df["min_local_reach3"] = [min(_reach_count(g, ORIGIN, 3), _reach_count(g, TARGET, 3)) for g in grids]
    df["min_local_reach5"] = [min(_reach_count(g, ORIGIN, 5), _reach_count(g, TARGET, 5)) for g in grids]
    df["min_local_reach8"] = [min(_reach_count(g, ORIGIN, 8), _reach_count(g, TARGET, 8)) for g in grids]
    df["mid_open_ratio"] = [float(1.0 - g[3:7, :].mean()) for g in grids]
    return df, df[DEAD_END_FEATURES], df["is_dead_end"].to_numpy()


def build_dead_end_models(random_state=42):
    """مدل‌های لایه بن‌بست؛ همگی داخل Pipeline مقیاس‌گذاری می‌شوند تا نشت داده رخ ندهد."""
    return {
        "Dummy Baseline": DummyClassifier(strategy="most_frequent"),
        "k-NN (k=3)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3, metric="manhattan")),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Decision Tree (d=4)": make_pipeline(StandardScaler(), DecisionTreeClassifier(max_depth=4, random_state=random_state)),
        "Random Forest": make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, max_depth=6, random_state=random_state)),
    }


def evaluate_dead_end_repeated_cv(X, y, n_repeats=10, n_splits=5):
    """ارزیابی منصفانه ۱۰ بار Stratified 5-Fold CV روی تقسیم‌های مشترک برای همه مدل‌ها."""
    model_names = list(build_dead_end_models(0).keys())
    records = []
    agg_cm = {name: np.zeros((2, 2), dtype=int) for name in model_names}

    for rep in range(n_repeats):
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        oof = {name: np.zeros(len(y), dtype=int) for name in model_names}
        for tr_idx, te_idx in cv.split(X, y):
            models = build_dead_end_models(random_state=rep)
            for name, pipe in models.items():
                pipe.fit(X.iloc[tr_idx], y[tr_idx])
                oof[name][te_idx] = pipe.predict(X.iloc[te_idx])
        for name in model_names:
            pred = oof[name]
            agg_cm[name] += confusion_matrix(y, pred, labels=[0, 1])
            records.append({
                "model": name, "repeat": rep,
                "accuracy": accuracy_score(y, pred),
                "precision": precision_score(y, pred, zero_division=0),
                "recall": recall_score(y, pred, zero_division=0),
                "f1": f1_score(y, pred, zero_division=0),
            })

    rep_df = pd.DataFrame(records)
    summary = rep_df.groupby("model", sort=False)[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    return rep_df, summary, agg_cm


if __name__ == "__main__":
    csv_default = os.path.join(os.path.dirname(__file__), "data", "city_router_dataset.csv")
    cdf, grids, traffics = load_city_maps(csv_default)
    rdf = compare_routing_algorithms(grids, traffics)
    ok = rdf[rdf["success"]]
    print(f"Maps: {len(rdf)} | Solvable: {len(ok)} ({100*len(ok)/len(rdf):.1f}%)")
    for label, p in [("BFS", "bfs"), ("Dijkstra", "dijk"), ("A* (w=1.0)", "astar"), ("Weighted A* (w=1.5)", "wastar")]:
        print(f"{label:20s} | cost={ok[p+'_cost'].mean():.2f} | steps={ok[p+'_steps'].mean():.2f} | expanded={ok[p+'_exp'].mean():.2f}")
    pt, lo, hi = bootstrap_ci_pct_saving(ok["bfs_cost"], ok["astar_cost"])
    print(f"A* vs BFS cost saving: {pt:.2f}% (95% CI: [{lo:.2f}, {hi:.2f}])")
    print(f"A* vs Dijkstra node saving: {100*(ok['dijk_exp'].mean()-ok['astar_exp'].mean())/ok['dijk_exp'].mean():.2f}%")
    _, X, y = build_dead_end_features(cdf, grids)
    _, summ, _ = evaluate_dead_end_repeated_cv(X, y, n_repeats=10)
    print("\nDead-end 10x Stratified 5-Fold CV:")
    print(summ.round(3))
