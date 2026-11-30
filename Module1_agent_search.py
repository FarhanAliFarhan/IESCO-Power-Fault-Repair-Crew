
from collections import deque
import heapq, time
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

# 1 = normal cell, 0 = blocked cell, values above 1 = travel cost
grid = [[1] * 10 for _ in range(10)]
blocked = [(1,3),(2,3),(3,3),(4,3),(5,6),(6,6),(7,6),
           (3,7),(4,7),(5,7),(8,2),(8,3)]
costs = {(2,5):4,(2,6):3,(3,5):5,(6,2):3,(6,3):4,(7,3):2}

for r, c in blocked:
    grid[r][c] = 0
for (r, c), cost in costs.items():
    grid[r][c] = cost

start, goal = (0, 0), (9, 9)
print("Grid:", len(grid), "x", len(grid[0]), "| Start:", start, "| Goal:", goal)

class RepairCrewAgent:
    """Model-based reflex agent with a small internal memory."""
    def __init__(self, start):
        self.visited_cells = [start]
        self.blocked_cells_found = []
        self.last_action = "start"

    def sense_neighbours(self, grid, pos):
        """Sense only the four neighbouring cells (partial observability)."""
        r, c = pos
        cells = [(r-1,c), (r+1,c), (r,c-1), (r,c+1)]
        percept = [(p, grid[p[0]][p[1]] == 0) for p in cells
                   if 0 <= p[0] < len(grid) and 0 <= p[1] < len(grid[0])]
        self.blocked_cells_found = list(set(self.blocked_cells_found) |
                                       {p for p, blocked in percept if blocked})
        return percept

    def choose_action(self, grid, pos, goal):
        """Rules: reached goal=alert, new route=move, stuck=re-plan, surrounded=wait."""
        if pos == goal:
            action, nxt = "alert", pos
        else:
            percept = self.sense_neighbours(grid, pos)
            open_cells = [p for p, blocked in percept if not blocked]
            new_cells = [p for p in open_cells if p not in self.visited_cells]
            if new_cells:
                action, nxt = "move", new_cells[0]
                self.visited_cells.append(nxt)
            elif open_cells:
                action, nxt = "re-plan", pos
            else:
                action, nxt = "wait", pos
        self.last_action = action
        return action, nxt

    def show_internal_state(self):
        return {"visited_cells": self.visited_cells,
                "blocked_cells_found": self.blocked_cells_found,
                "last_action": self.last_action}

    def performance_measure(self):
        """Simple score: reward movement and goal alert; penalise waiting."""
        return len(self.visited_cells) - len(self.blocked_cells_found)

def run_agent_test(name, test_grid, pos, target):
    agent = RepairCrewAgent(pos)
    percept = agent.sense_neighbours(test_grid, pos)
    if name.startswith("Scenario 3"):
        agent.visited_cells += [p for p, blocked in percept
                                if not blocked and p not in agent.visited_cells]
    action, nxt = agent.choose_action(test_grid, pos, target)
    print(f"\n{name}\nPercept: {percept}\nInternal state: {agent.show_internal_state()}")
    print("Action:", action, "| Next position:", nxt,
          "| Performance score:", agent.performance_measure())

# Five scenarios: move, alert, re-plan, wait, and sense a blocked neighbour.
open_grid = [[1]*3 for _ in range(3)]
blocked_grid = [[0]*3 for _ in range(3)]; blocked_grid[1][1] = 1
corner_grid = [[1]*3 for _ in range(3)]; corner_grid[0][1] = 0

run_agent_test("Scenario 1 - Move", open_grid, (1,1), (2,2))
run_agent_test("Scenario 2 - Alert", open_grid, (1,1), (1,1))
run_agent_test("Scenario 3 - Re-plan", open_grid, (1,1), (2,2))
run_agent_test("Scenario 4 - Wait", blocked_grid, (1,1), (2,2))
run_agent_test("Scenario 5 - Move with blocked cell sensed", corner_grid, (0,0), (2,2))

def neighbours(grid, cell):
    r, c = cell
    return [(x,y) for x,y in [(r-1,c),(r+1,c),(r,c-1),(r,c+1)]
            if 0 <= x < len(grid) and 0 <= y < len(grid[0]) and grid[x][y] != 0]

def path_cost(grid, path):
    return sum(grid[r][c] for r,c in path[1:])

def make_path(parent, goal):
    path = []
    while goal is not None:
        path.append(goal)
        goal = parent[goal]
    return path[::-1]

def bfs(grid, start, goal):
    """Breadth-First Search: explores in queue order."""
    q, parent, expanded = deque([start]), {start: None}, 0
    while q:
        cell = q.popleft(); expanded += 1
        if cell == goal:
            path = make_path(parent, goal)
            return path, path_cost(grid, path), expanded
        for nxt in neighbours(grid, cell):
            if nxt not in parent:
                parent[nxt] = cell; q.append(nxt)
    return None, 0, expanded

def dfs(grid, start, goal):
    """Depth-First Search: explores in stack order."""
    stack, parent, expanded = [start], {start: None}, 0
    while stack:
        cell = stack.pop(); expanded += 1
        if cell == goal:
            path = make_path(parent, goal)
            return path, path_cost(grid, path), expanded
        for nxt in neighbours(grid, cell):
            if nxt not in parent:
                parent[nxt] = cell; stack.append(nxt)
    return None, 0, expanded

def manhattan(cell, goal):
    # Admissible: each move costs at least 1, so this never overestimates.
    return abs(cell[0]-goal[0]) + abs(cell[1]-goal[1])

def astar(grid, start, goal):
    """A* chooses the lowest actual cost plus estimated remaining cost."""
    queue, parent, cost, expanded = [(0, start)], {start: None}, {start: 0}, 0
    while queue:
        _, cell = heapq.heappop(queue); expanded += 1
        if cell == goal:
            return make_path(parent, goal), cost[goal], expanded
        for nxt in neighbours(grid, cell):
            new_cost = cost[cell] + grid[nxt[0]][nxt[1]]
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt], parent[nxt] = new_cost, cell
                heapq.heappush(queue, (new_cost + manhattan(nxt, goal), nxt))
    return None, 0, expanded

def compare_search_algorithms(grid, start, goal):
    """Compare path length, cost, expanded nodes and execution time."""
    results = []
    for name, fn in [("BFS", bfs), ("DFS", dfs), ("A*", astar)]:
        t0 = time.perf_counter()
        path, cost, expanded = fn(grid, start, goal)
        elapsed = time.perf_counter() - t0
        if path is None:
            print(name, ": No path exists")
            length, cost = "No path", "No path"
        else:
            print(f"\n{name} path: {path}\nTotal cost: {cost}")
            length = len(path)
        results.append([name, length, cost, expanded, round(elapsed, 6)])
    print("\nAlgorithm | Path length | Path cost | Nodes expanded | Time (sec)")
    for row in results: print(*row, sep=" | ")
    return results

comparison_results = compare_search_algorithms(grid, start, goal)
print("\nBest for weighted routing: A*, because it considers travel cost and an admissible distance estimate.")

def draw_grid(grid, path, start, goal, title):
    """Plot blocked, costly and normal cells, plus the selected route."""
    shown = [[1 if v == 0 else 2 if v > 1 else 0 for v in row] for row in grid]
    if path:
        for r,c in path:
            if (r,c) not in (start, goal): shown[r][c] = 3
    shown[start[0]][start[1]], shown[goal[0]][goal[1]] = 4, 5
    plt.figure(figsize=(6,6))
    plt.imshow(shown, cmap=ListedColormap(["white","black","orange","lightgreen","blue","red"]), vmin=0, vmax=5)
    plt.xticks(range(len(grid[0]))); plt.yticks(range(len(grid))); plt.grid()
    plt.title(title)
    plt.legend(handles=[Patch(color=c,label=n) for c,n in zip(
        ["white","black","orange","lightgreen","blue","red"],
        ["Normal","Blocked","Higher cost","Path","Start","Goal"])],
        bbox_to_anchor=(1.02,1), loc="upper left")
    plt.show()

best_path, best_cost, best_expanded = astar(grid, start, goal)
draw_grid(grid, best_path, start, goal, "Layout 1: A* path")

# Layout 2: another arrangement of blocked and higher-cost cells.
grid_2 = [[1]*10 for _ in range(10)]
for r,c in [(0,4),(1,4),(2,4),(3,4),(5,2),(5,3),(5,4),(6,7),(7,7),(8,7)]:
    grid_2[r][c] = 0
grid_2[2][6], grid_2[3][6], grid_2[6][3] = 3, 4, 2

# Layout 3: a complete blocked column makes the goal unreachable.
grid_3 = [[1]*10 for _ in range(10)]
for r in range(10): grid_3[r][5] = 0

def test_layout(name, test_grid):
    print("\n", name)
    compare_search_algorithms(test_grid, (0,0), (9,9))
    path, cost, expanded = astar(test_grid, (0,0), (9,9))
    if path is None: print("No path exists")
    else: print("A* selected path cost:", cost)
    draw_grid(test_grid, path, (0,0), (9,9), name + " - A*")

test_layout("Layout 1 - Original weighted grid", grid)
test_layout("Layout 2 - Different blocked cells", grid_2)
test_layout("Layout 3 - Unreachable goal", grid_3)
