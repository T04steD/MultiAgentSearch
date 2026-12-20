###SoloAgentExploration.py###########################################
#                                                                   #
#   This file contains the code for the single agent exploration.   #
#                                                                   #
#   This code is working with iterative deepening.                  #
#   To achieve the best results, you should run multiple            #
#   simulations. The best path found will be extracted at the end.  #
#                                                                   #
#   The file that contains the code for multiple agent is called    #
#   "MultipleAgentExploration.py"                                   #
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

# Adds the parent directory (group09) to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
 

 
 
MAZE_FILE = str(input("Name of the file of the maze: "))
CELL_SIZE_KM = 0.05
RATIO = 10
 
# At 1x speed, the agent moves 10 cells per second (for better visibility)
BASE_FPS = 10 
BASE_AGENT_SPEED_CELLS_PER_S = 1.0 # The "physical" speed of the agent model
 
def format_time(seconds_flat):
    """Converts raw seconds into HH:MM:SS string format."""
    hours = int(seconds_flat // 3600)
    minutes = int((seconds_flat % 3600) // 60)
    seconds = int(seconds_flat % 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
 
def plan_path(start, goal, current_map, width, height):
    queue = deque([[start]])
    visited = {tuple(start)}
    while queue:
        path = queue.popleft()
        x, y = path[-1]
        if [x, y] == list(goal):
            return path
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and current_map[ny][nx] != 1:
                if (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append(path + [[nx, ny]])
    return []
 
def plan_path_weighted(start, goal, current_map, heatmap, width, height, lambda_penalty=1.0):
    import heapq
    counter = 0
    heap = [(0, counter, start, [start])]
    visited = {}
    
    while heap:
        cost, _, pos, path = heapq.heappop(heap)
        x, y = pos
 
        if [x, y] == list(goal):
            return path
        
        if (x, y) in visited:
            continue
        visited[(x, y)] = True
        
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and current_map[ny][nx] != 1:
                if (nx, ny) not in visited:
                    penalty = lambda_penalty * heatmap[ny][nx]
                    new_cost = cost + 1 + penalty
                    counter += 1
                    heapq.heappush(heap, (new_cost, counter, [nx, ny], path + [[nx, ny]]))
    return []
 
def create_heatmap(agent_path, width, height):
    heatmap = Maze(width,height)
    for pos in agent_path:
        x, y = pos
        heatmap.matrix[y][x] += 1
    return heatmap
 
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
 
def find_best_frontier(agent_pos, current_map, heatmap_static, width, height):
    frontiers = []
    visited = {tuple(agent_pos)}
    queue = deque([agent_pos])
    dist_to_frontier = {}
 
    while queue:
        x, y = queue.popleft()
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited:
                if current_map[ny][nx] == -1:
                    frontiers.append((nx, ny))
                    dist_to_frontier[(nx, ny)] = len(deque())
                elif current_map[ny][nx] == 0:
                    visited.add((nx, ny))
                    queue.append([nx, ny])
 
    if not frontiers:
        return None
 
    dist = {}
    queue = deque([agent_pos])
    dist[tuple(agent_pos)] = 0
    visited2 = {tuple(agent_pos)}
 
    while queue:
        x, y = queue.popleft()
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited2:
                if current_map[ny][nx] != 1:
                    visited2.add((nx, ny))
                    dist[(nx, ny)] = dist[(x, y)] + 1
                    queue.append([nx, ny])
 
    best = None
    best_score = float('inf')
 
    for (fx, fy) in frontiers:
        d_agent = dist.get((fx, fy), float('inf'))
        if d_agent == float('inf'):
            continue
 
        unexplored_neighbors = 0
        for rx in range(-3, 4):
            for ry in range(-3, 4):
                nx, ny = fx + rx, fy + ry
                if 0 <= nx < width and 0 <= ny < height:
                    if current_map[ny][nx] == -1:
                        unexplored_neighbors += 1
 
        heat_penalty = heatmap_static[fy][fx]
 
        score = d_agent - 2.0 * unexplored_neighbors + 0.5 * heat_penalty
        
        if score < best_score:
            best_score = score
            best = (fx, fy)
 
    return best
 
def find_all_frontiers(agent_pos, current_map, width, height):
    frontiers = []
    visited = {tuple(agent_pos)}
    queue = deque([agent_pos])
    dist_to_frontier = {}
 
    while queue:
        x, y = queue.popleft()
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited:
                if current_map[ny][nx] == -1:
                    frontiers.append((nx, ny))
                    dist_to_frontier[(nx, ny)] = len(deque())
                elif current_map[ny][nx] == 0:
                    visited.add((nx, ny))
                    queue.append([nx, ny])
 
    if not frontiers:
        return None
    else:
        return frontiers
 
def push_sorted_frontiers(new_frontiers, stack, seen_frontiers, heatmap_static, dead_ends=None):
    if dead_ends is None:
        dead_ends = set()
    candidates = [f for f in new_frontiers if f not in seen_frontiers]
    candidates.sort(key=lambda f: (
        1 if f in dead_ends else 0,
        heatmap_static[f[1], f[0]]
    ))
    for f in candidates:
        stack.append(f)
        seen_frontiers.add(f)
 

 
def bounded_dfs_find_frontier(agent_pos, current_map, heatmap_static, dead_ends, excluded, width, height, depth_limit):
    start = tuple(agent_pos)
    visited = {start}
    stack = [(start, 0)]
    fallback_dead_end = None
 
    while stack:
        (x, y), depth = stack.pop()
        if depth >= depth_limit:
            continue
 
        neighbors = [(x, y + 1), (x + 1, y), (x, y - 1), (x - 1, y)]
        neighbors = [n for n in neighbors if 0 <= n[0] < width and 0 <= n[1] < height]
        neighbors.sort(key=lambda p: heatmap_static[p[1]][p[0]], reverse=True)
 
        for (nx, ny) in neighbors:
            if (nx, ny) in visited:
                continue
            cell = current_map[ny][nx]
 
            if cell == -1:
                if (nx, ny) in excluded:
                    continue
                if (nx, ny) in dead_ends:
                    if fallback_dead_end is None:
                        fallback_dead_end = (nx, ny)
                    continue
                return (nx, ny)
 
            if cell == 0:
                visited.add((nx, ny))
                stack.append(((nx, ny), depth + 1))
 
    return fallback_dead_end
 
 
def find_nearest_unknown_fallback(agent_pos, current_map, width, height, excluded):
    start = tuple(agent_pos)
    visited = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in visited:
                cell = current_map[ny][nx]
                if cell == -1:
                    visited.add((nx, ny))
                    if (nx, ny) not in excluded:
                        return (nx, ny)
                    queue.append((nx, ny))
                    continue
                if cell != 1:
                    visited.add((nx, ny))
                    queue.append((nx, ny))
    return None
 
 
def find_next_frontier_iddfs(agent_pos, current_map, heatmap_static, dead_ends, width, height, excluded=None):
    if excluded is None:
        excluded = set()

    max_depth = width * height
    depth_limit = 1

    while depth_limit <= max_depth:
        if pygame.get_init():
            pygame.event.pump()

        target = bounded_dfs_find_frontier(
            agent_pos, current_map, heatmap_static, dead_ends, excluded, width, height, depth_limit
        )
        if target is not None:
            return target

        depth_limit *= 2

    return find_nearest_unknown_fallback(agent_pos, current_map, width, height, excluded)
 
 
def main():
    nsim = int(input("How many simulations? : "))
    auto = str(input("Do you want the simulations to be run automatically one after another without user input? (Y/N): "))
    if auto == "Y" or auto == "y": auto = True
    else: auto = False
 
 
    moves = [0] * nsim
    distance_km = [0] * nsim
    final_time_string = [0] * nsim
    best_path = None
    best_moves = float('inf')
 
    maze = Maze(1, 1)
    maze.ImportMaze(MAZE_FILE)
    width, height = maze.x, maze.y
 
    exploration_heat = np.zeros((height, width), dtype=float)
    path_pheromone = np.zeros((height, width), dtype=float)
    dead_ends = set()
 
    for sim in range(nsim):
        maze = Maze()
        maze.ImportMaze(MAZE_FILE)
        maze.matrix[0][0] = 0
 
        agent_pos = [0, 0]
        agent_path = [agent_pos.copy()]
        if sim == 0:
            agent_internal_map = np.full((height, width), -1, dtype=int)
            for (i,j) in [(0, 1), (1, 0), (0, 0)]:
                agent_internal_map[j][i] = int(maze.matrix[j][i])
        else:
            agent_internal_map = np.full((height, width), -1, dtype=int)
            for (i,j) in [(0, 1), (1, 0), (0, 0)]:
                agent_internal_map[j][i] = int(maze.matrix[j][i])
        
 
 
        heatmap_dynamic = np.zeros((height, width), dtype=float)
        path_pheromone *= 0.7
 
        
 
        if not auto:
            display = str(input("Display this simulation? (Y/N): "))
            if display == "Y" or display == "y": display = True
            else: display = False
 
            if display:
                pygame.init()
                window = pygame.display.set_mode((width * RATIO, height * RATIO))
                pygame.display.set_caption("Simulation number " + str(sim+1))
                font = pygame.font.SysFont("Arial", 18)
                clock = pygame.time.Clock()
 
        speed_mult = 1
        sim_time_s = 0.0
        running = True
 
        blocked_targets = set()
 
        current_target = find_next_frontier_iddfs(
            agent_pos, agent_internal_map, exploration_heat, dead_ends, width, height,
            excluded=blocked_targets
        )
        if current_target is None:
            running = False
 
        start_time = time.perf_counter()
 
        while running:
            if not auto:
                if display:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                        if event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_1: speed_mult = 1
                            elif event.key == pygame.K_2: speed_mult = 2
                            elif event.key == pygame.K_4: speed_mult = 4
                            elif event.key == pygame.K_5: speed_mult = 100
                            elif event.key == pygame.K_8: speed_mult = 8
                            elif event.key == pygame.K_9: speed_mult = 16
 
            # Perception
 
            x, y = agent_pos
            cx, cy = current_target
 
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height:
                    agent_internal_map[ny][nx] = int(maze.matrix[ny][nx])
 
            agent_internal_map = blur_inaccessible_zones(agent_internal_map)
 
 
            if agent_pos == list(current_target):
    
                ax, ay = agent_pos
                exploration_heat[ay][ax] += 1
                heatmap_dynamic[ay][ax] += 1

                current_target = find_next_frontier_iddfs(
                    agent_pos, agent_internal_map, exploration_heat, dead_ends, width, height,
                    excluded=blocked_targets
                )
                if current_target is None:
                    running = False
            else:
                cx, cy = current_target
                if agent_internal_map[cy][cx] != -1:
                    current_target = find_next_frontier_iddfs(
                        agent_pos, agent_internal_map, exploration_heat, dead_ends, width, height,
                        excluded=blocked_targets
                    )
                    if current_target is None:
                        running = False
                else:
                    explo_norm = exploration_heat / (exploration_heat.max() + 1e-9)
                    dyn_norm   = heatmap_dynamic / (heatmap_dynamic.max() + 1e-9)
                    pher_norm  = path_pheromone / (path_pheromone.max() + 1e-9)

                    combined = 0.3 * explo_norm + 0.2 * dyn_norm - 0.4 * pher_norm
 
 
                    path = plan_path_weighted(agent_pos, current_target, agent_internal_map, combined, width, height)
 
                    if not path or len(path) < 2:
                        blocked_targets.add(tuple(current_target))
                        current_target = find_next_frontier_iddfs(
                            agent_pos, agent_internal_map, heatmap_dynamic, dead_ends, width, height,
                            excluded=blocked_targets
                        )
                        if current_target is None:
                            running = False
                    else:
                        agent_pos = path[1]
                        ax, ay = agent_pos
                        exploration_heat[ay][ax] += 1
                        heatmap_dynamic[ay][ax] += 1
                        agent_path.append(agent_pos.copy())
                        
 
            # Convert raw seconds into HH:MM:SS for display
            sim_time_s = time.perf_counter() - start_time
            time_string = format_time(sim_time_s)
 
            # Rendering
            if not auto:
                if display:
                    window.fill("white")
                    maze.PrintMaze(window, RATIO, agent=True, agentmap=agent_internal_map)
                    pygame.draw.circle(
                        window, "green",
                        (agent_pos[0] * RATIO + RATIO // 2, agent_pos[1] * RATIO + RATIO // 2),
                        max(2, RATIO // 2 - 1)
                    )
 
                    hud1 = font.render(f"Sim Time: {time_string}", True, (0, 0, 0))
                    hud2 = font.render(f"Visual Speed: {speed_mult}x", True, (200, 0, 0))
                    window.blit(hud1, (5, 5))
                    window.blit(hud2, (5, 25))
                    pygame.display.flip()
 
                    # Speed Control
                    clock.tick(BASE_FPS * speed_mult)
 
        if not auto:
            if display:
                pygame.quit()
 
      
 
        # Post-Simulation Stats
        for i in range(1, len(agent_path) - 1):
            prev = tuple(agent_path[i-1])
            curr = tuple(agent_path[i])
            next_ = tuple(agent_path[i+1])
            if next_ == prev:
                dead_ends.add(curr)
 
 
        moves[sim] = max(0, len(agent_path) - 1)
        distance_km[sim] = moves[sim] * CELL_SIZE_KM
        final_time_string[sim] = format_time(sim_time_s)
 
 
  
        Q = 50.0
        deposit = Q / max(1, moves[sim])
        for (x, y) in agent_path:
            path_pheromone[y][x] += deposit

        if moves[sim] < best_moves:
            best_moves = moves[sim]
            best_path = agent_path.copy()
 
 
        if (sim+1)%10 == 1 and (sim+1)%100 != 11:
            print("\n=== Results for "+ str(sim+1) +"st simulation ===")
        elif (sim+1)%10 == 2 and (sim+1)%100 != 12:
            print("\n=== Results for "+ str(sim+1) +"nd simulation ===")
        elif (sim+1)%10 == 3:
            print("\n=== Results for "+ str(sim+1) +"rd simulation ===")
        else:
            print("\n=== Results for "+ str(sim+1) +"th simulation ===")
 
        print(f"Total Moves: {moves[sim]}")
        print(f"Total Distance: {distance_km[sim]:.3f} km")
        #print(f"Simulated Duration: {final_time_string[sim]} ({sim_time_s:.2f} seconds)")
        if sim>0:
            print("Improvement from last simulation: " + str(100*(moves[sim-1] - moves[sim])/moves[sim-1])+"%")
 
        if not auto: 
            show = str(input("Show heatmap? (Y/N): "))
            if show == "Y" or show == "y":
                heatmap = create_heatmap(agent_path, width, height)
                pygame.init()
                window = pygame.display.set_mode((RATIO*width, RATIO * height))
                pygame.display.set_caption("heatmap")
                heatmap.PrintHeatmap(window, RATIO)
                running = True
                while running:
                    pygame.display.flip()
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            running = False
                            pygame.display.quit()
                            pygame.quit()
                            print("Program stopped.")
 
            save = input("Save path? (Y/N): ").strip().upper()
            if save == "Y" or save == "y":
                with open("path_output_sim"+str(sim+1)+".json", "w") as f:
                    json.dump(agent_path, f)
                print("Saved.")
 
    savebest = str(input("Save best path of length " + str(best_moves) + "? (Y/N): "))
    if savebest == "Y" or savebest == "y":
        datenow = datetime.datetime.now()
        datestr = datenow.strftime("%D-%m-%Y_%H:%M:%S")
        with open("best_path"+datestr+".json", "w") as f:
            json.dump(best_path, f)
        print("Saved.")
 
if __name__ == "__main__":
    main()
