###MultipleAgentExploration.py#######################################
#                                                                   #
#   This file contains the code for multiple agents exploration.    #
#                                                                   #
#   This code is working with BFS.                                  #
#   It is only necessary to run this program once to find the       #
#   best solution this file can provide.                            #
#                                                                   #
#   The file that contains the code for single agent is called      #
#   "SoloAgentExploration.py"                                       #
#                                                                   #
#####################################################################

# pylint: disable=no-member
import json
import os
import sys
import numpy as np
import pygame
import datetime
import time
from collections import deque
from mazeClass import Maze

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MAZE_FILE = str(input("Name of the file of the maze: "))
CELL_SIZE_KM = 0.05
RATIO = 10

# Physical parameters
BASE_FPS = 10
SPEED_CELLS_PER_S = 5.0  # Agent movement speed

DIRS = [(0, 1), (1, 0), (0, -1), (-1, 0)]


def format_time(seconds_flat):
    hours = int(seconds_flat // 3600)
    minutes = int((seconds_flat % 3600) // 60)
    seconds = int(seconds_flat % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def bfs_shortest_path(start, goal, current_map, width, height):
    """Pure shortest path (BFS, uniform cost). Replaces the old plan_path_weighted:
    no weighting needed anymore, since the heatmap/pheromone bias was removed from
    the path cost (it used to cause expensive detours on mandatory corridors)."""
    start = tuple(start)
    goal = tuple(goal)
    if start == goal:
        return [list(start)]

    visited = {start: None}
    queue = deque([start])

    while queue:
        cur = queue.popleft()
        x, y = cur
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            npos = (nx, ny)
            if 0 <= nx < width and 0 <= ny < height and current_map[ny][nx] != 1 and npos not in visited:
                visited[npos] = cur
                if npos == goal:
                    path = [list(npos)]
                    node = cur
                    while node is not None:
                        path.append(list(node))
                        node = visited[node]
                    path.reverse()
                    return path
                queue.append(npos)
    return []


def blur_inaccessible_zones(agent_map):
    new_map = np.copy(agent_map)
    height, width = new_map.shape
    reachable = np.zeros((height, width), dtype=bool)
    queue = deque()

    for y in range(height):
        for x in range(width):
            if new_map[y][x] == 0:
                reachable[y][x] = True
                queue.append((y, x))

    while queue:
        y, x = queue.popleft()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = y + dy, x + dx
            if 0 <= nx < width and 0 <= ny < height:
                if (not reachable[ny][nx]) and new_map[ny][nx] == -1:
                    reachable[ny][nx] = True
                    queue.append((ny, nx))

    for y in range(height):
        for x in range(width):
            if (not reachable[y][x]) and new_map[y][x] == -1:
                new_map[y][x] = 1
    return new_map


def find_nearest_frontier(agent_pos, current_map, width, height, excluded):
    """Pure BFS: guarantees finding the CLOSEST unknown frontier
    (unlike the old heatmap-sorted DFS, which did not guarantee this)."""
    start = tuple(agent_pos)
    visited = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            npos = (nx, ny)
            if 0 <= nx < width and 0 <= ny < height and npos not in visited:
                cell = current_map[ny][nx]
                if cell == -1:
                    visited.add(npos)
                    if npos not in excluded:
                        return npos
                    continue
                if cell != 1:
                    visited.add(npos)
                    queue.append(npos)
    return None


def find_nearest_unvisited(agent_pos, static_map, sensed_global, width, height, excluded):
    """Phase 2 (known map): BFS to the CLOSEST free cell not yet visited by any
    agent. Unlike phase 1, we can freely move through any already-known cell
    (no need to handle incremental discovery)."""
    start = tuple(agent_pos)
    visited = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRS:
            nx, ny = x + dx, y + dy
            npos = (nx, ny)
            if 0 <= nx < width and 0 <= ny < height and npos not in visited and static_map[ny][nx] != 1:
                visited.add(npos)
                if npos not in sensed_global and npos not in excluded:
                    return npos
                queue.append(npos)
    return None


def choose_target(agent, agents, shared_internal_map, width, height):
    """Picks the closest frontier for this agent, excluding targets already
    claimed by other active agents: this naturally spreads the work between
    agents, without needing a heatmap or random noise to tell them apart."""
    others_targets = {
        tuple(a["current_target"])
        for a in agents
        if a is not agent and a["active"] and a["current_target"] is not None
    }
    excluded = agent["blocked_targets"] | others_targets

    target = find_nearest_frontier(agent["pos"], shared_internal_map, width, height, excluded)
    if target is not None:
        return target

    # No free frontier left: everything remaining is already claimed by another
    # agent or marked blocked. Allow targeting an already-claimed frontier in
    # that case (better than stopping while there's still work to do).
    return find_nearest_frontier(agent["pos"], shared_internal_map, width, height, agent["blocked_targets"])


def choose_coverage_target(agent, agents, static_map, sensed_global, width, height):
    """Same idea as choose_target, but for phase 2: targets the closest free
    cell not yet visited, on the now fully-known map."""
    others_targets = {
        tuple(a["current_target"])
        for a in agents
        if a is not agent and a["active"] and a["current_target"] is not None
    }
    excluded = agent["blocked_targets"] | others_targets

    target = find_nearest_unvisited(agent["pos"], static_map, sensed_global, width, height, excluded)
    if target is not None:
        return target
    return find_nearest_unvisited(agent["pos"], static_map, sensed_global, width, height, agent["blocked_targets"])


def render_frame(window, maze, display_map, agents, agent_colors, sim_step, speed_mult, font, phase_label):
    window.fill("white")
    maze.PrintMaze(window, RATIO, agent=True, agentmap=display_map)

    for ag in agents:
        if ag["active"] or len(ag["path"]) > 0:
            color = agent_colors[ag["id"] % len(agent_colors)]
            pygame.draw.circle(
                window, color,
                (ag["pos"][0] * RATIO + RATIO // 2, ag["pos"][1] * RATIO + RATIO // 2),
                max(3, RATIO // 2)
            )

    sim_time_s = sim_step / SPEED_CELLS_PER_S
    time_string = format_time(sim_time_s)
    hud1 = font.render(f"{phase_label} - Time: {time_string}", True, (0, 0, 0))
    hud2 = font.render(f"Visual Speed: {speed_mult}x", True, (200, 0, 0))
    window.blit(hud1, (5, 5))
    window.blit(hud2, (5, 25))
    pygame.display.flip()


def handle_events(agents):
    speed_mult = None
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            for ag in agents: ag["active"] = False
        if event.type == pygame.KEYDOWN:
            if event.key in [pygame.K_1, pygame.K_KP1]: speed_mult = 1
            elif event.key in [pygame.K_2, pygame.K_KP2]: speed_mult = 2
            elif event.key in [pygame.K_4, pygame.K_KP4]: speed_mult = 4
            elif event.key in [pygame.K_5, pygame.K_KP5]: speed_mult = 50
    return speed_mult


def run_reconnaissance(maze, width, height, nagents, display, window, font, agent_colors):
    """Phase 1: unknown map. Each agent targets the closest unknown frontier,
    excluding targets already claimed by other active agents."""
    shared_internal_map = np.full((height, width), -1, dtype=int)
    for (i, j) in [(0, 1), (1, 0), (0, 0)]:
        if 0 <= i < width and 0 <= j < height:
            shared_internal_map[j][i] = int(maze.matrix[j][i])

    agents = []
    for a_id in range(nagents):
        agents.append({
            "id": a_id, "pos": [0, 0], "path": [[0, 0]],
            "blocked_targets": set(), "current_target": None, "active": True
        })

    for ag in agents:
        ag["current_target"] = choose_target(ag, agents, shared_internal_map, width, height)
        if ag["current_target"] is None:
            ag["active"] = False

    speed_mult = 1
    sim_step = 0
    clock = pygame.time.Clock() if display else None

    while any(ag["active"] for ag in agents):
        sim_step += 1

        if display:
            new_speed = handle_events(agents)
            if new_speed:
                speed_mult = new_speed

        for ag in agents:
            if not ag["active"]:
                continue
            x, y = ag["pos"]
            for dx, dy in DIRS:
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    shared_internal_map[ny][nx] = int(maze.matrix[ny][nx])

        shared_internal_map = blur_inaccessible_zones(shared_internal_map)

        for ag in agents:
            if not ag["active"]:
                continue

            if ag["pos"] == list(ag["current_target"]):
                ag["current_target"] = choose_target(ag, agents, shared_internal_map, width, height)
                if ag["current_target"] is None:
                    ag["active"] = False
                    continue

            cx, cy = ag["current_target"]
            if shared_internal_map[cy][cx] != -1:
                ag["current_target"] = choose_target(ag, agents, shared_internal_map, width, height)
                if ag["current_target"] is None:
                    ag["active"] = False
                    continue

            path = bfs_shortest_path(ag["pos"], ag["current_target"], shared_internal_map, width, height)
            if not path or len(path) < 2:
                ag["blocked_targets"].add(tuple(ag["current_target"]))
                ag["current_target"] = choose_target(ag, agents, shared_internal_map, width, height)
                if ag["current_target"] is None:
                    ag["active"] = False
            else:
                ag["pos"] = path[1]
                ag["path"].append(ag["pos"].copy())

        if display:
            render_frame(window, maze, shared_internal_map, agents, agent_colors, sim_step, speed_mult, font, "Reconnaissance")
            clock.tick(BASE_FPS * speed_mult)

    return shared_internal_map, agents, sim_step


def mark_sensed(pos, sensed_global, static_map, width, height):
    """Marks the given cell and its 4 free neighbors as 'sensed', using the
    exact same adjacency-sensing rule as phase 1 (an agent doesn't need to
    physically step on a cell for it to count as covered)."""
    x, y = pos
    sensed_global.add((x, y))
    for dx, dy in DIRS:
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height and static_map[ny][nx] != 1:
            sensed_global.add((nx, ny))


def run_coverage(maze, static_map, width, height, nagents, display, window, font, agent_colors):
    """Phase 2: fully known map (built during reconnaissance). Each agent
    targets the closest not-yet-'sensed' free cell, with guaranteed optimal
    paths. Same coverage rule as phase 1 (adjacency sensing, no need to
    physically step on every cell): this makes the comparison fair, so any
    performance difference only comes from already knowing the full map."""
    agents = []
    for a_id in range(nagents):
        agents.append({
            "id": a_id, "pos": [0, 0], "path": [[0, 0]],
            "blocked_targets": set(), "current_target": None, "active": True
        })

    sensed_global = set()
    mark_sensed((0, 0), sensed_global, static_map, width, height)

    for ag in agents:
        ag["current_target"] = choose_coverage_target(ag, agents, static_map, sensed_global, width, height)
        if ag["current_target"] is None:
            ag["active"] = False

    speed_mult = 1
    sim_step = 0
    clock = pygame.time.Clock() if display else None

    while any(ag["active"] for ag in agents):
        sim_step += 1

        if display:
            new_speed = handle_events(agents)
            if new_speed:
                speed_mult = new_speed

        for ag in agents:
            if not ag["active"]:
                continue

            if ag["current_target"] is not None and tuple(ag["current_target"]) in sensed_global:
                ag["current_target"] = choose_coverage_target(ag, agents, static_map, sensed_global, width, height)
                if ag["current_target"] is None:
                    ag["active"] = False
                    continue

            if ag["pos"] == list(ag["current_target"]):
                mark_sensed(ag["pos"], sensed_global, static_map, width, height)
                ag["current_target"] = choose_coverage_target(ag, agents, static_map, sensed_global, width, height)
                if ag["current_target"] is None:
                    ag["active"] = False
                    continue

            path = bfs_shortest_path(ag["pos"], ag["current_target"], static_map, width, height)
            if not path or len(path) < 2:
                ag["blocked_targets"].add(tuple(ag["current_target"]))
                ag["current_target"] = choose_coverage_target(ag, agents, static_map, sensed_global, width, height)
                if ag["current_target"] is None:
                    ag["active"] = False
            else:
                ag["pos"] = path[1]
                mark_sensed(ag["pos"], sensed_global, static_map, width, height)
                ag["path"].append(ag["pos"].copy())

        if display:
            render_frame(window, maze, static_map, agents, agent_colors, sim_step, speed_mult, font, "Optimal Coverage")
            clock.tick(BASE_FPS * speed_mult)

    return agents, sim_step


def main():
    nagents = int(input("How many agents? : "))
    auto = str(input("Automatically run without display? (Y/N): ")).strip().lower() == "y"

    maze = Maze(1, 1)
    maze.ImportMaze(MAZE_FILE)
    width, height = maze.x, maze.y

    agent_colors = [
        (0, 200, 0), (0, 0, 255), (255, 165, 0), (255, 0, 255), (0, 255, 255)
    ]

    pygame.init()
    font = pygame.font.SysFont("Arial", 18)
    window = None
    display = False
    if not auto:
        if str(input("Display simulations? (Y/N): ")).strip().lower() == "y":
            display = True
            window = pygame.display.set_mode((width * RATIO, height * RATIO))
            pygame.display.set_caption("Multi-Agent Exploration")

    # Both phases are deterministic (no randomness): running each one once is
    # enough, repeating them would always give the same result.
    print("\n--- Phase 1: Reconnaissance (unknown map) ---")
    known_map, recon_agents, recon_steps = run_reconnaissance(
        maze, width, height, nagents, display, window, font, agent_colors
    )
    recon_total_moves = sum(len(ag["path"]) - 1 for ag in recon_agents)
    print(f"Reconnaissance finished in {recon_steps} steps.")
    moves_count = len(recon_agents[0]["path"]) - 1
    print(f" -> Total moves per agent: {moves_count} ({moves_count * CELL_SIZE_KM:.3f} km).")

    print("\n--- Phase 2: Optimal exploration (known map) ---")
    cov_agents, cov_steps = run_coverage(
        maze, known_map, width, height, nagents, display, window, font, agent_colors
    )
    cov_total_moves = sum(len(ag["path"]) - 1 for ag in cov_agents)
    print(f"Optimal exploration finished in {cov_steps} steps.")
    moves_count = len(cov_agents[0]["path"]) - 1
    print(f" -> Total moves per agent: {moves_count} ({moves_count * CELL_SIZE_KM:.3f} km).")

    print("\n--- Comparison ---")
    print(f"Reconnaissance : {recon_total_moves} total moves ({recon_total_moves * CELL_SIZE_KM:.3f} km)")
    print(f"Optimal        : {cov_total_moves} total moves ({cov_total_moves * CELL_SIZE_KM:.3f} km)")
    if cov_total_moves < recon_total_moves:
        gain = 100 * (recon_total_moves - cov_total_moves) / recon_total_moves
        print(f"Improvement from already knowing the full map: {gain:.1f}%")

    if not auto:
        if str(input("\nSave all agents paths? (Y/N): ")).strip().lower() == "y":
            datestr = datetime.datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
            all_paths = {
                "reconnaissance": {f"agent_{ag['id']}": ag["path"] for ag in recon_agents},
                "optimal_coverage": {f"agent_{ag['id']}": ag["path"] for ag in cov_agents},
            }
            filename = f"multi_agent_paths_{datestr}.json"
            with open(filename, "w") as f:
                json.dump(all_paths, f)
            print(f"Paths saved to {filename}")

    pygame.quit()


if __name__ == "__main__":
    main()