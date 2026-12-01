# ======================================================================
# File        : Module4_integrated_system.py
# Project     : AI-Based Smart Operations System (IESCO Power-Fault Repair Crew)
# Module      : 4 - Integrated Smart System (Req 10: risk-aware routing,
#               Req 11: multi-target planning & re-planning, Req 12: experiments)
# Name        : Shaheer  |  Partner: <partner name>
# Roll No     : RBSCS2258421  |  Partner roll no: <partner roll no>
# Course Code : <course code>  (Artificial Intelligence Lab, BSCS 4th, Fall-2026)
# Group Code  : <group code>
# ======================================================================
"""Uses the predictions of Module 3 to guide the repair-crew agent.

Every cell of the 10x10 area gets a real record from the unseen test set, so its TRUE
risk and the model's PREDICTED risk are both known. The agent plans with predicted risk
(cost = base cost + 3 x risk level) but the world charges the TRUE cost, so wrong
predictions really hurt.
Performance measure (lower = better): priority-weighted mean arrival time at the targets
(an unserved target counts as arrival time + 100)."""

import os
import sys
import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Module3_neural_network as m3

N, START, W, SEED = 10, (0, 0), 3, 42      # grid size, start cell, cost per risk level, seed
EVENTS = (4, 10)                           # after these steps a new road closes
TARGETS = [("Hospital feeder", 3), ("Residential area", 2), ("Market area", 1)]   # name, priority
# Three layouts: (blocked cells, slow roads with cost > 1)
LAYOUTS = {
    "Layout 1": ([(1, 3), (2, 3), (3, 3), (4, 3), (5, 6), (6, 6), (7, 6), (3, 7), (4, 7), (8, 2)],
                 {(2, 5): 4, (3, 5): 5, (6, 3): 4}),
    "Layout 2": ([(0, 4), (1, 4), (2, 4), (3, 4), (5, 2), (5, 3), (6, 7), (7, 7), (8, 7)],
                 {(2, 6): 3, (6, 3): 2}),
    "Layout 3": ([(r, 5) for r in range(N) if r not in (2, 3, 4, 7)] + [(6, 8), (7, 8)], {(7, 3): 3})}


def neighbours(cell):
    """The 4 neighbouring cells inside the grid."""
    r, c = cell
    return [(a, b) for a, b in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= a < N and 0 <= b < N]


def astar(start, goal, cost):
    """A* search. cost(cell) = cost of entering a cell, None if blocked. The Manhattan heuristic
    is admissible because every step costs at least 1. Returns (path, cost) or (None, None)."""
    heap, best, parent = [(0, 0, start)], {start: 0}, {start: None}
    while heap:
        _, g, cell = heapq.heappop(heap)
        if cell == goal:
            path = []
            while cell:
                path.append(cell)
                cell = parent[cell]
            return path[::-1], g
        for nxt in neighbours(cell):
            step = cost(nxt)
            if step is not None and g + step < best.get(nxt, 1e9):
                best[nxt], parent[nxt] = g + step, cell
                h = abs(nxt[0] - goal[0]) + abs(nxt[1] - goal[1])
                heapq.heappush(heap, (g + step + h, g + step, nxt))
    return None, None                                      # no path exists


class World:
    """The service area: base costs, blocked roads, true and predicted risk of every cell."""

    def __init__(self, layout, bank, seed):
        blocked, slow = LAYOUTS[layout]
        self.base = np.ones((N, N), int)
        for cell, c in slow.items():
            self.base[cell] = c
        self.blocked, self.start_blocked = set(blocked), set(blocked)
        i = np.random.default_rng(seed).integers(0, len(bank["true"]), (N, N))   # same seed = same world
        self.true, self.pred = bank["true"][i], bank["pred"][i]

    def cost(self, cell):
        """REAL cost of entering a cell: base cost + penalty for its TRUE risk."""
        return int(self.base[cell]) + W * int(self.true[cell])


def make_bank():
    """True and predicted risk class of every unseen test record (uses the saved model)."""
    b, d = m3.load_all(), m3.prepare()
    return {"true": d["y_test"], "pred": np.argmax(m3.predict_proba(b, d["X_test"]), axis=1)}


def pick_targets(w, rng):
    """3 random target cells (far from the start), one for each priority."""
    free = [(r, c) for r in range(N) for c in range(N) if (r, c) not in w.blocked and r + c >= 6]
    cells = [free[i] for i in rng.choice(len(free), 3, replace=False)]
    return [{"name": n, "priority": p, "cell": c} for (n, p), c in zip(TARGETS, cells)]


def run_mission(w, use_pred, targets, events=EVENTS, log=False):
    """Model-based reflex agent. It senses only its 4 neighbours and keeps an internal state
    (position, blocked roads it knows, goal, route). Rules: at goal -> serve; no goal -> choose
    target; new blocked road on the route -> re-plan; otherwise -> move one cell.
    With predictions the next target is the one with the best priority x predicted risk / cost."""
    known = set(w.start_blocked)                            # internal state: known blocked roads
    level = w.pred if use_pred else np.zeros_like(w.pred)   # risk the agent believes in
    cost = lambda c: None if c in known else int(w.base[c]) + W * int(level[c])
    pos, path, plan, goal, left, done = START, [START], [], None, list(targets), {}
    closed, replans, clock, risk = [], 0, 0, 0
    say = print if log else (lambda *a: None)
    while left and len(path) < 300:
        new = [c for c in neighbours(pos) if c in w.blocked and c not in known]
        known.update(new)                                   # sense the neighbours
        if goal and pos == goal["cell"]:                    # rule 1: serve
            done[goal["name"]] = clock
            say(f"  step {len(path) - 1}: SERVED {goal['name']} (priority {goal['priority']})")
            left.remove(goal)
            goal = None
        elif goal is None:                                  # rule 2: choose the next target
            options = []
            for t in left:
                route, c = astar(pos, t["cell"], cost)
                if route is None:
                    say(f"  No path exists to {t['name']}")
                    continue
                score = t["priority"] * (1 + level[t["cell"]]) / (c + 1) if use_pred else t["priority"]
                options.append((score, -c, t["name"], t, route[1:]))
            left = [o[3] for o in options]
            if options:
                goal, plan = max(options, key=lambda o: o[:3])[3:]
                say(f"  step {len(path) - 1}: next target = {goal['name']}")
        elif any(c in plan for c in new):                   # rule 3: re-plan
            replans += 1
            say(f"  step {len(path) - 1}: sensed closed road {new} -> RE-PLAN")
            route, _ = astar(pos, goal["cell"], cost)
            if route is None:
                say(f"  No path exists to {goal['name']}")
                left.remove(goal)
                goal = None
            else:
                plan = route[1:]
        else:                                               # rule 4: move one cell
            pos = plan.pop(0)
            path.append(pos)
            clock += w.cost(pos)
            risk += int(w.true[pos])
            if len(path) - 1 in events and len(plan) > 2 and plan[1] not in [t["cell"] for t in left]:
                w.blocked.add(plan[1])                      # the world changes: a road ahead closes
                closed.append(plan[1])
                say(f"  [world] step {len(path) - 1}: road closed at {plan[1]}")
    mission = sum(t["priority"] * done.get(t["name"], clock + 100) for t in targets) / 6
    return {"mission": mission, "risk": risk, "replans": replans,
            "path": path, "closed": closed}


def draw(ax, w, title, routes=(), targets=()):
    """Predicted-risk map (green/orange/red), blocked cells black, routes and targets."""
    shown = w.pred.copy()
    for r, c in w.blocked:
        shown[r, c] = 3
    ax.imshow(shown, cmap=ListedColormap(["#d9f0d3", "#fdd49e", "#e34a33", "black"]), vmin=0, vmax=3)
    ax.set_title(title, fontsize=10)
    for path, color, label, style in routes:
        ax.plot([c for _, c in path], [r for r, _ in path], style, color=color, lw=2.5, label=label)
    for t in targets:
        ax.plot(t["cell"][1], t["cell"][0], "*", ms=16, color="gold", mec="black")
    ax.legend(loc="upper right", fontsize=7)


def risk_routing(bank, layout="Layout 1"):
    """Req 10: plain shortest route vs risk-aware route (cost uses the PREDICTED risk)."""
    w, goal = World(layout, bank, SEED), (N - 1, N - 1)
    plain, _ = astar(START, goal, lambda c: None if c in w.blocked else int(w.base[c]))
    aware, _ = astar(START, goal, lambda c: None if c in w.blocked else int(w.base[c]) + W * int(w.pred[c]))
    if plain is None or aware is None:
        print("No path exists")
        return
    table = pd.DataFrame([{"Route": n, "Length": len(p) - 1, "Real cost": sum(w.cost(c) for c in p[1:]),
                           "Risk faced": int(sum(w.true[c] for c in p[1:]))}
                          for n, p in [("Plain shortest", plain), ("Risk-aware", aware)]])
    print(f"\n{layout}\n", table.to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, n, p, col in zip(axes, ["Plain shortest route", "Risk-aware route"], [plain, aware], ["royalblue", "purple"]):
        draw(ax, w, n, [(p, col, n, "-")])
    fig.suptitle("green / orange / red = predicted Low / Medium / High risk")
    plt.show()


def replanning_demo(bank, layout="Layout 1"):
    """Req 11: 3 targets of different priority, roads close, the agent re-plans."""
    targets = pick_targets(World(layout, bank, SEED), np.random.default_rng(SEED))
    print(f"\n{layout} targets:", [(t["name"], t["priority"], t["cell"]) for t in targets])
    before = run_mission(World(layout, bank, SEED), True, targets, events=())
    w = World(layout, bank, SEED)
    print("Execution log:")
    after = run_mission(w, True, targets, log=True)
    print(f"Before re-planning: {len(before['path']) - 1} moves. After: {len(after['path']) - 1} moves, "
          f"{after['replans']} re-plan(s), closed roads {after['closed']}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    draw(axes[0], World(layout, bank, SEED), "BEFORE re-planning", [(before["path"], "royalblue", "Plan", "-")], targets)
    draw(axes[1], w, "AFTER re-planning (X = closed road)",
         [(before["path"], "royalblue", "Old plan", "--"), (after["path"], "purple", "New route", "-")], targets)
    for r, c in after["closed"]:
        axes[1].plot(c, r, "X", color="red", ms=12, mec="black")
    plt.show()


def experiments(bank, runs=10):
    """Req 12: agent without vs with predictions, `runs` runs on each of the 3 layouts."""
    rows = []
    for li, layout in enumerate(LAYOUTS):
        for run in range(runs):
            seed = SEED + 100 * li + run
            targets = pick_targets(World(layout, bank, seed), np.random.default_rng(seed))
            for use_pred, name in [(False, "Without predictions"), (True, "With predictions")]:
                r = run_mission(World(layout, bank, seed), use_pred, targets)
                rows.append({"Layout": layout, "Agent": name, "Mission cost": r["mission"],
                             "Risk faced": r["risk"], "Re-plans": r["replans"]})
    df = pd.DataFrame(rows)
    print(f"\nAverage over {runs} runs (mission cost: lower is better):\n",
          df.groupby(["Layout", "Agent"]).mean().round(2))
    df.pivot_table(index="Layout", columns="Agent", values="Mission cost").plot.bar(rot=0)
    plt.ylabel("Mission cost (lower is better)")
    plt.show()
    mean = df.groupby("Agent")["Mission cost"].mean()
    print(f"\nDiscussion: mission cost {mean['Without predictions']:.1f} without vs {mean['With predictions']:.1f} "
          f"with predictions. The model is right for {np.mean(bank['true'] == bank['pred']):.0%} of records; "
          "a too-low prediction sends the agent through a dangerous cell, a too-high one causes a detour. "
          "Limitations: simulated grid, scripted road closures, only 4 neighbours sensed, one crew, "
          "synthetic data, 10 runs per layout.")


def run_module4():
    """Menu for requirements 10, 11 and 12."""
    print("=" * 50, "\nMODULE 4 - Integrated Smart System\n" + "=" * 50)
    try:
        bank = make_bank()
    except FileNotFoundError as error:
        print("Cannot start Module 4:", error)
        return
    actions = {"1": risk_routing, "2": replanning_demo, "3": experiments}
    while True:
        try:
            choice = input("\n1) Risk-aware routing  2) Re-planning  3) Experiments  4) All  0) Back: ").strip()
        except EOFError:
            return
        if choice == "0":
            return
        if choice not in ("1", "2", "3", "4"):
            print("Invalid choice. Enter 0-4.")
            continue
        for key in actions if choice == "4" else [choice]:
            actions[key](bank)


if __name__ == "__main__":
    run_module4()
