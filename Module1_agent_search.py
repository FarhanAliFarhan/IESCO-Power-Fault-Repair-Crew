"""
Name: [Enter student name]
Roll Number: [Enter roll number]
Course Code: [Enter course code]
Module: 1 — Agent & Search
Project: IESCO Power-Fault Repair Crew — AI-Based Smart Fault Response and Routing System

Implements a model-based reflex repair-crew agent and from-scratch BFS, DFS and A*
search on weighted grids. BFS/DFS minimize number of moves; A* minimizes weighted
travel cost using an admissible Manhattan heuristic.
"""
from collections import deque
import math
import heapq
import time
try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
except ImportError:
    plt = None
    ListedColormap = None
    Patch = None

# Grid convention: 0 = blocked; 1 = normal; values > 1 = higher entry cost.
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def validate_grid(grid, start, goal):
    """Validate a rectangular grid and ensure start/goal are traversable."""
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ValueError("Grid must be a non-empty 2D list or tuple.")
    if not all(isinstance(row, (list, tuple)) for row in grid):
        raise ValueError("Every grid row must be a list or tuple.")

    width = len(grid[0])
    if width == 0 or any(len(row) != width for row in grid):
        raise ValueError("Grid must be rectangular and have at least one column.")

    for row in grid:
        for value in row:
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Cell costs must be finite, non-negative numbers.")

    rows = len(grid)
    for label, point in (("start", start), ("goal", goal)):
        if (not isinstance(point, (tuple, list)) or len(point) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in point)):
            raise ValueError(f"{label} must be an (row, column) integer pair.")
        r, c = point
        if not (0 <= r < rows and 0 <= c < width):
            raise ValueError(f"{label} is outside the grid.")
        if grid[r][c] <= 0:
            raise ValueError(f"{label} cell is blocked.")
    return rows, width


def neighbours(grid, cell):
    """Return traversable four-direction neighbours in a fixed order."""
    rows, cols = len(grid), len(grid[0])
    r, c = cell
    return [(r + dr, c + dc) for dr, dc in DIRECTIONS
            if 0 <= r + dr < rows and 0 <= c + dc < cols
            and grid[r + dr][c + dc] > 0]


def path_cost(grid, path):
    """Sum the entry costs of all cells after the starting cell."""
    if not path:
        return 0
    return sum(grid[r][c] for r, c in path[1:])


def reconstruct_path(parent, goal):
    """Reconstruct a path from predecessor links."""
    path = []
    current = goal
    while current is not None:
        path.append(current)
        current = parent[current]
    return path[::-1]


def bfs(grid, start, goal):
    """Breadth-first search: finds a minimum-move path, not a minimum-cost path."""
    validate_grid(grid, start, goal)
    queue = deque([start])
    parent = {start: None}
    expanded = 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == goal:
            path = reconstruct_path(parent, goal)
            return path, path_cost(grid, path), expanded
        for nxt in neighbours(grid, cell):
            if nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    return None, None, expanded


def dfs(grid, start, goal):
    """Depth-first search: finds a path when one exists; not guaranteed optimal."""
    validate_grid(grid, start, goal)
    stack = [start]
    parent = {start: None}
    expanded = 0
    while stack:
        cell = stack.pop()
        expanded += 1
        if cell == goal:
            path = reconstruct_path(parent, goal)
            return path, path_cost(grid, path), expanded
        for nxt in neighbours(grid, cell):
            if nxt not in parent:
                parent[nxt] = cell
                stack.append(nxt)
    return None, None, expanded


def manhattan(cell, goal):
    """Admissible for four-way movement when every traversable entry cost is >= 1."""
    return abs(cell[0] - goal[0]) + abs(cell[1] - goal[1])


def astar(grid, start, goal):
    """A* weighted shortest path; skips stale heap entries and reopens improved nodes."""
    validate_grid(grid, start, goal)
    # Scale Manhattan distance by the cheapest traversable entry cost.
    # This keeps the heuristic admissible even for fractional cell costs.
    min_step_cost = min(value for row in grid for value in row if value > 0)

    def heuristic(cell):
        return min_step_cost * manhattan(cell, goal)

    counter = 0
    frontier = [(heuristic(start), 0, counter, start)]
    parent = {start: None}
    best_g = {start: 0}
    expanded = 0
    while frontier:
        _, queued_g, _, cell = heapq.heappop(frontier)
        # Ignore an outdated queue entry if a cheaper route was found later.
        if queued_g != best_g.get(cell):
            continue
        expanded += 1
        if cell == goal:
            path = reconstruct_path(parent, goal)
            return path, best_g[goal], expanded
        for nxt in neighbours(grid, cell):
            new_g = best_g[cell] + grid[nxt[0]][nxt[1]]
            if new_g < best_g.get(nxt, float("inf")):
                best_g[nxt] = new_g
                parent[nxt] = cell
                counter += 1
                f_score = new_g + heuristic(nxt)
                heapq.heappush(frontier, (f_score, new_g, counter, nxt))
    return None, None, expanded


class RepairCrewAgent:
    """Model-based reflex agent with neighbour sensing and route replanning."""
    def __init__(self, start):
        self.position = tuple(start)
        self.visited_cells = [tuple(start)]
        self.blocked_cells_found = set()
        self.last_action = "start"
        self.current_route = None

    def sense_neighbours(self, grid, pos=None):
        """Sense adjacent cells only; return (cell, blocked) percepts."""
        pos = tuple(self.position if pos is None else pos)
        percepts = []
        for dr, dc in DIRECTIONS:
            cell = (pos[0] + dr, pos[1] + dc)
            r, c = cell
            if 0 <= r < len(grid) and 0 <= c < len(grid[0]):
                blocked = grid[r][c] == 0
                percepts.append((cell, blocked))
                if blocked:
                    self.blocked_cells_found.add(cell)
        return percepts

    def _move_to(self, nxt):
        self.position = nxt
        if nxt not in self.visited_cells:
            self.visited_cells.append(nxt)
        self.last_action = "move"
        return self.last_action, nxt

    def choose_action(self, grid, goal, known_route=None):
        """Alert at goal; follow a valid route; otherwise calculate a new A* route."""
        # Validate the grid and current position first. A blocked/out-of-range
        # destination is not a programming crash for the agent: it must wait.
        validate_grid(grid, self.position, self.position)
        if (not isinstance(goal, (tuple, list)) or len(goal) != 2
                or any(isinstance(v, bool) or not isinstance(v, int) for v in goal)):
            raise ValueError("goal must be an (row, column) integer pair.")
        goal = tuple(goal)
        if not (0 <= goal[0] < len(grid) and 0 <= goal[1] < len(grid[0])):
            raise ValueError("goal is outside the grid.")
        if grid[goal[0]][goal[1]] == 0:
            self.last_action = "wait"
            self.sense_neighbours(grid)
            return self.last_action, self.position

        if self.position == goal:
            self.last_action = "alert"
            return self.last_action, self.position

        percepts = self.sense_neighbours(grid)
        open_cells = [cell for cell, blocked in percepts if not blocked]
        route = known_route if known_route is not None else self.current_route

        if route and len(route) > 1 and tuple(route[0]) == self.position:
            if tuple(route[1]) in open_cells:
                self.current_route = list(route[1:])
                return self._move_to(tuple(route[1]))

            # Planned next cell is blocked: calculate a replacement route.
            self.last_action = "re-plan"
            new_route, _, _ = astar(grid, self.position, goal)
            self.current_route = new_route
            if new_route is None:
                self.last_action = "wait"
            return self.last_action, self.position

        # No usable route supplied: plan from the current position.
        new_route, _, _ = astar(grid, self.position, goal)
        self.current_route = new_route
        if new_route is None:
            self.last_action = "wait"
            return self.last_action, self.position
        if len(new_route) > 1:
            return self._move_to(new_route[1])

        self.last_action = "alert"
        return self.last_action, self.position

    def performance_measure(self):
        """Demonstration score: unique visited cells minus blocked cells discovered."""
        return len(set(self.visited_cells)) - len(self.blocked_cells_found)

    def show_internal_state(self):
        return {
            "position": self.position,
            "visited_cells": list(self.visited_cells),
            "blocked_cells_found": sorted(self.blocked_cells_found),
            "current_route": list(self.current_route) if self.current_route else None,
            "last_action": self.last_action,
        }


def run_agent_scenarios():
    """Print percept, internal state, action and score for five required scenarios."""
    open_grid = [[1] * 3 for _ in range(3)]
    enclosed_grid = [[0] * 3 for _ in range(3)]
    enclosed_grid[1][1] = 1
    blocked_neighbour_grid = [[1] * 3 for _ in range(3)]
    blocked_neighbour_grid[0][1] = 0
    reroute_grid = [[1] * 3 for _ in range(3)]
    reroute_grid[0][1] = 0  # The next cell on the planned route is now blocked.

    scenarios = [
        ("Scenario 1 — Move", open_grid, (1, 1), (2, 2), None),
        ("Scenario 2 — Alert", open_grid, (1, 1), (1, 1), None),
        ("Scenario 3 — Re-plan after planned next cell is blocked", reroute_grid,
         (1, 1), (2, 2), [(1, 1), (0, 1), (0, 2), (1, 2), (2, 2)]),
        ("Scenario 4 — Wait", enclosed_grid, (1, 1), (0, 0), None),
        ("Scenario 5 — Detect blocked neighbour", blocked_neighbour_grid, (0, 0), (2, 2), None),
    ]
    for name, test_grid, start, goal, route in scenarios:
        agent = RepairCrewAgent(start)
        percept = agent.sense_neighbours(test_grid)
        action, next_pos = agent.choose_action(test_grid, goal, route)
        print(f"\n{name}\nPercept: {percept}")
        print(f"Action: {action} | Position: {next_pos}")
        if name.startswith("Scenario 3") and action == "re-plan":
            print(f"New route calculated by A*: {agent.current_route}")
            follow_action, follow_pos = agent.choose_action(test_grid, goal)
            print(f"Next action after replanning: {follow_action} | Next position: {follow_pos}")
        print(f"Internal state: {agent.show_internal_state()}")
        print(f"Score: {agent.performance_measure()}")


def compare_search_algorithms(grid, start, goal, layout_name="Layout"):
    """Run BFS, DFS and A* and return a comparable result table."""
    results = []
    print(f"\n{layout_name}: {start} -> {goal}")
    for name, function in (("BFS", bfs), ("DFS", dfs), ("A*", astar)):
        started = time.perf_counter()
        path, cost, expanded = function(grid, start, goal)
        elapsed = time.perf_counter() - started
        if path is None:
            print(f"{name}: No path exists")
            path_length, display_cost = None, "No path"
        else:
            print(f"{name} path: {path}\nTotal entry cost: {cost}")
            path_length, display_cost = len(path), round(cost, 3)
        results.append({
            "Algorithm": name,
            "Path length (cells)": path_length,
            "Path cost": display_cost,
            "Nodes expanded": expanded,
            "Time (seconds)": round(elapsed, 6),
        })
    print("\nComparison:")
    for row in results:
        print(row)
    reachable = [r for r in results
                 if r["Algorithm"] == "A*" and r["Path length (cells)"] is not None]
    if reachable:
        print("Best for weighted travel cost: A* (it minimizes accumulated cell-entry cost).")
    else:
        print("No route is available for this layout.")
    return results


def draw_grid(grid, path, start, goal, title):
    """Visualise blocked cells, weighted cells, selected path, start and goal."""
    if plt is None:
        print("Matplotlib is not installed; skipping plot:", title)
        return

    display = [[1 if value == 0 else 2 if value > 1 else 0 for value in row]
               for row in grid]
    if path:
        for r, c in path:
            if (r, c) not in (start, goal):
                display[r][c] = 3
    display[start[0]][start[1]] = 4
    display[goal[0]][goal[1]] = 5
    plt.figure(figsize=(7, 6))
    cmap = ListedColormap(["white", "black", "orange", "lightgreen", "blue", "red"])
    plt.imshow(display, cmap=cmap, vmin=0, vmax=5)
    plt.xticks(range(len(grid[0])))
    plt.yticks(range(len(grid)))
    plt.grid(color="gray", linewidth=0.5)
    plt.title(title)
    colors = ["white", "black", "orange", "lightgreen", "blue", "red"]
    labels = ["Normal", "Blocked", "Higher cost", "A* path", "Start", "Goal"]
    plt.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, labels)],
               bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def build_layouts():
    """Create three deterministic 10x10 layouts; the third separates start and goal."""
    grid1 = [[1] * 10 for _ in range(10)]
    for r, c in [(1, 3), (2, 3), (3, 3), (4, 3), (5, 6), (6, 6),
                 (7, 6), (3, 7), (4, 7), (5, 7), (8, 2), (8, 3)]:
        grid1[r][c] = 0
    for (r, c), cost in {(2, 5): 4, (2, 6): 3, (3, 5): 5,
                         (6, 2): 3, (6, 3): 4, (7, 3): 2}.items():
        grid1[r][c] = cost

    grid2 = [[1] * 10 for _ in range(10)]
    for r, c in [(0, 4), (1, 4), (2, 4), (3, 4), (5, 2), (5, 3),
                 (5, 4), (6, 7), (7, 7), (8, 7)]:
        grid2[r][c] = 0
    grid2[2][6], grid2[3][6], grid2[6][3] = 3, 4, 2

    grid3 = [[1] * 10 for _ in range(10)]
    for r in range(10):
        grid3[r][5] = 0
    return [("Layout 1 — Original weighted grid", grid1),
            ("Layout 2 — Alternate obstacles and costs", grid2),
            ("Layout 3 — Unreachable goal", grid3)]


def run_module1(show_plots=True):
    """Run agent scenarios, compare algorithms on three layouts and return results."""
    print("=" * 70, "\nMODULE 1 — AGENT & SEARCH\n", "=" * 70)
    run_agent_scenarios()
    all_results = {}
    for name, grid in build_layouts():
        results = compare_search_algorithms(grid, (0, 0), (9, 9), name)
        all_results[name] = results
        path, _, _ = astar(grid, (0, 0), (9, 9))
        if show_plots:
            draw_grid(grid, path, (0, 0), (9, 9), name + " — A* route")
    return all_results


if __name__ == "__main__":
    try:
        run_module1()
    except (ValueError, IndexError, TypeError) as error:
        print("Module 1 could not complete:", error)
