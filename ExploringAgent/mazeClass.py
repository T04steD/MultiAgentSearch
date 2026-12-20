import pygame
import time
import random
import numpy as np

#Functions for display of buttons

def draw_button(surface, text, rect, colour, hover_colour):
    mouse_pos = pygame.mouse.get_pos()
    if rect.collidepoint(mouse_pos):
        current_colour = hover_colour 
    else:
        current_colour = colour
    pygame.draw.rect(surface, current_colour, rect)

    font = pygame.font.SysFont("Arial", 32)
    label = font.render(text, True, (0, 0, 0))
    label_rect = label.get_rect(center=rect.center)
    surface.blit(label, label_rect)

def is_button_clicked(rect, event):
    return (event.type == pygame.MOUSEBUTTONDOWN and
            event.button == 1 and
            rect.collidepoint(event.pos))


#Maze class

class Maze:
    def __init__(self, xdim = 0, ydim = 0):
        """
        Constructor of a maze.
        In the matrix: - 0 is a free space
                       - 1 is an obstacle
                       - 2 is a target
        Inputs: x, y: the dimensions of the maze
        """
        self.x = xdim
        self.y = ydim
        self.matrix = np.array([[0 for i in range (xdim)] for j in range(ydim)])

    def ImportMaze(self, filename):
        """
        Method that imports a maze stored as a .npy file.
        Input: filename: path to the file
        """

        #Checks if the file is of the correct extension
        if not filename.endswith(".npy"):
            filename += ".npy"
        
        self.matrix = np.load(filename)
        self.y,self.x = self.matrix.shape
    
    def ExportMaze(self, filename):
        """
        Method that imports a maze stored as a .npy file.
        Input: filename: path to the file
        """
        if not filename.endswith('.npy'):
            filename += "npy"
        np.save(filename, self.matrix)

    def RandomMaze(self, freq=0.2):
        """
        Method that generates a new maze randomly.
        In this maze, the number of obstacles is randomly generated.
        The frequency can be changed.

        Input: freq: the probability of each tile to be an obstacle
        """
        for j in range(self.y):
            for i in range(self.x):
                if random.uniform(0,1) < freq:
                    self.matrix[j][i] = 1
                else:
                    self.matrix[j][i] = 0

    def PrintMaze(self, window, ratio = 20, agent = False, agentmap = []):
        """
        Method that displays the maze on a preexisting window.

        Inputs: window: the window in which the maze will be printed.
                ratio: the number of pixel per cell of the matrix (20 by default)
                agent: True if the maze is the agents' map, False else (False by default)
        """
        for j in range(self.y):
            for i in range(self.x):
                if self.matrix[j][i] == 1:
                    pygame.draw.rect(window, "black", pygame.Rect(i*ratio, j*ratio, ratio,ratio))
                elif self.matrix[j][i] == 0:
                    pygame.draw.rect(window, "white", pygame.Rect(i*ratio, j*ratio, ratio,ratio))
                elif self.matrix[j][i] == 2:
                    pygame.draw.rect(window, "red", pygame.Rect(i*ratio, j*ratio, ratio,ratio))
        if agent:
            for j in range(self.y):
                for i in range(self.x):
                    if agentmap[j][i] == 1:
                        pygame.draw.rect(window, "darkslategrey", pygame.Rect(i*ratio, j*ratio, ratio,ratio))
                    elif agentmap[j][i] == 0:
                        pygame.draw.rect(window, "darkslategray4", pygame.Rect(i*ratio, j*ratio, ratio,ratio))
                    elif agentmap[j][i] == 2:
                        pygame.draw.rect(window, "yellow", pygame.Rect(i*ratio, j*ratio, ratio,ratio))

    def PrintHeatmap(self, window, ratio = 20):
        """
        Method that displays the heatmap of a path.

        Inputs: window: the window in which the maze will be printed.
                ratio: the number of pixel per cell of the matrix (20 by default)
        """
        max = self.matrix.max()
        for j in range(self.y):
            for i in range(self.x):
                colorval = int((self.matrix[j][i] / max)*255)
                pygame.draw.rect(window, pygame.Color(colorval, 0, 0), pygame.Rect(i*ratio, j*ratio, ratio,ratio))

    def PlaceTarget(self, xpos, ypos):
        """
        Method that places a target in the maze.

        Inputs: x, y: the coordinates of the target we want to place
        Output: newmaze: the modified maze
        """
        if self.y>ypos and self.x>xpos:
            self.matrix[ypos][xpos] = 2
        else:
            print("Index given out of bounds!")

    def IsSolvable(self, agentlist=[]):
        """
        Methods that checks if the maze is solvable with a list of starting coordinates for agents.
        
        Output: boolean: True if the maze is solvable, False else
        """
        if len(agentlist) == 0:
            print("No agents, the maze isn't solvable.")
            return False
        
        solvable = False
        oldmatrix = np.copy(self.matrix)
        itermatrix = np.copy(self.matrix)
        for agent in agentlist:
            itermatrix[agent[1]][agent[0]] = 3
        while not solvable and oldmatrix.all != itermatrix.all:
            oldmatrix = itermatrix
            for j in range(self.y):
                for i in range(self.y):
                    if itermatrix[j][i] == 2 or itermatrix[j][i] == 3:
                        if itermatrix[j][i] == 2:
                            val = 2
                            target = 3
                        else:
                            val = 3
                            target = 2
                        if j > 0:
                            if itermatrix[j-1][i] == target:
                                solvable = True
                            elif itermatrix[j-1][i] == 0:
                                itermatrix[j-1][i] = val
                        if i > 0:
                            if itermatrix[j][i-1] == target:
                                solvable = True
                            elif itermatrix[j][i-1] == 0:
                                itermatrix[j][i-1] = val
                        if j < self.y-1:
                            if itermatrix[j+1][i] == target:
                                solvable = True
                            elif itermatrix[j+1][i] == 0:
                                itermatrix[j+1][i] = val
                        if i < self.x-1:
                            if itermatrix[j][i+1] == target:
                                solvable = True
                            elif itermatrix[j][i+1] == 0:
                                itermatrix[j][i+1] = val
        return solvable

    def GenerateMazeFile(self):
        xdim = int(input("Choose the width of the maze: "))
        ydim = int(input("Choose the height of the maze: "))
        options = True
        ratio = 20
        freq = 0.2
        while options:
            print("You have selected a maze of width " + str(xdim) + " and of height " + str(ydim) +".\n"
            "The presets are as follow:\n"
            "Ratio of display: " + str(ratio) + " pixels per cell.\n"
            "Frequency of obstacles: " + str(freq) +".\n")
            command = str(input("Please type 'start' to start the geneation;\n'dim' to change the dimensions of the maze;\n'ratio' to change the ratio;\nor 'freq' to change the frequency: "))

            suboption = True
            while suboption:
                if command == "start" :
                    print("Starting maze generation.")
                    options = False
                    suboption = False
                elif command == "dim":
                    xdim = int(input("Choose the width of the maze: "))
                    ydim = int(input("Choose the height of the maze: "))
                    suboption = False
                elif command == "ratio":
                    ratio = int(input("Select the new ratio pixel/cell that you want: "))
                    suboption = False
                elif command == "freq":
                    freq = float(input("Select the new frequency of obstacles that you want (be mindful that it should be a number between 0 and 1): "))
                    suboption = False
                else:
                    command = str(input("Incorrect input.\nPlease type 'start' to start the geneation;\n'dim' to change the dimensions of the maze;\n'ratio' to change the ratio;\nor 'freq' to change the frequency: "))

        pygame.init()
        window = pygame.display.set_mode((max(xdim*ratio, 300), ydim*ratio+50))
        window.fill("darkslategrey")
        pygame.display.set_caption("Choosing a maze...")

        maze = Maze(xdim, ydim)
        selected = False
        running = True

        while not selected and running:
            maze.RandomMaze(freq)

            maze.PrintMaze(window, ratio)
            
            #Text
            font = pygame.font.SysFont("Arial", 20)
            label = font.render("Do you want to save \nthis maze?", True, (0,0,0))
            label_rect = label.get_rect()
            setattr(label_rect,"topleft", (0, maze.y*ratio))
            window.blit(label, label_rect)

            #Buttons
            yes_button = pygame.Rect(max(maze.x*ratio-100, 200),maze.y*ratio,50,50)
            no_button = pygame.Rect(max(maze.x*ratio-50, 250),maze.y*ratio,50,50)
            
            another = False
            while running and not another and not selected:
                draw_button(window,"Y",yes_button,"green", "darkgreen")
                draw_button(window,"N",no_button,"red", "darkred")
                pygame.display.flip()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        pygame.display.quit()
                        pygame.quit()
                        print("Program stopped.")
                    elif is_button_clicked(yes_button, event):
                        selected = True
                        pygame.display.quit()
                        pygame.quit()
                    elif is_button_clicked(no_button, event):
                        another = True
                    
        

        if selected:
            filename = str(input("Name the file: "))
            if not filename.endswith(".npy"):
                filename += ".npy"
            np.save(filename, maze.matrix)
            print("File saved as " + filename + " successfully!")

