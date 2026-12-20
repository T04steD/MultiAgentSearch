import os
import sys
import numpy as np
import pygame
from mazeClass import Maze

# Adds the parent directory (group09) to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))



def main():
    # Ask for file name via args or input
    if len(sys.argv) > 1:
        maze_file = sys.argv[1]
    else:
        maze_file = input("Enter the name of the maze file to edit (e.g., maze.npy): ").strip()
    
    if not maze_file.endswith(".npy"):
        maze_file += ".npy"

    if not os.path.exists(maze_file):
        print(f"File {maze_file} not found! Creating a new 50x50 blank maze.")
        maze_matrix = np.zeros((50, 50), dtype=int)
        np.save(maze_file, maze_matrix)

    # Load maze
    maze = Maze(1, 1)
    maze.ImportMaze(maze_file)
    width, height = maze.x, maze.y
    ratio = 15  # Slightly larger ratio for easier editing

    pygame.init()
    window = pygame.display.set_mode((width * ratio, height * ratio + 40))
    pygame.display.set_caption(f"Maze Editor: {maze_file} (Left:Wall, Right:Free, Middle:Target, S:Save)")
    font = pygame.font.SysFont("Arial", 18)

    running = True
    drawing = False
    erasing = False

    while running:
        window.fill("white")
        
        # Draw the maze
        for j in range(height):
            for i in range(width):
                rect = pygame.Rect(i * ratio, j * ratio + 40, ratio, ratio)
                if maze.matrix[j][i] == 1:
                    pygame.draw.rect(window, "black", rect)
                elif maze.matrix[j][i] == 0:
                    pygame.draw.rect(window, "white", rect)
                    pygame.draw.rect(window, "lightgray", rect, 1) # Grid lines
                elif maze.matrix[j][i] == 2:
                    pygame.draw.rect(window, "red", rect)

        # Draw HUD
        hud = font.render("Left Click: Wall | Right Click: Free | Mid Click: Target | 'S' to Save", True, (0, 0, 0))
        window.blit(hud, (5, 10))
        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_s:
                    np.save(maze_file, maze.matrix)
                    print(f"Maze saved successfully to {maze_file}")
                elif event.key == pygame.K_q:
                    running = False

            # Mouse controls
            elif event.type == pygame.MOUSEBUTTONDOWN:
                x, y = event.pos
                grid_x, grid_y = x // ratio, (y - 40) // ratio
                if 0 <= grid_x < width and 0 <= grid_y < height:
                    if event.button == 1:  # Left click
                        drawing = True
                        maze.matrix[grid_y][grid_x] = 1
                    elif event.button == 3:  # Right click
                        erasing = True
                        maze.matrix[grid_y][grid_x] = 0
                    elif event.button == 2:  # Middle click
                        maze.matrix[grid_y][grid_x] = 2

            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button == 1: drawing = False
                if event.button == 3: erasing = False

            elif event.type == pygame.MOUSEMOTION:
                if drawing or erasing:
                    x, y = event.pos
                    grid_x, grid_y = x // ratio, (y - 40) // ratio
                    if 0 <= grid_x < width and 0 <= grid_y < height:
                        if drawing:
                            maze.matrix[grid_y][grid_x] = 1
                        elif erasing:
                            maze.matrix[grid_y][grid_x] = 0

    pygame.quit()

if __name__ == "__main__":
    main()