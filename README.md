_This project was made during the summer semester of the school year 2025-2026 at TUHH (Hamburg University of Technology, in Germany). I studied there for one semester as an ERASMUS student._

_The following README is what we delivered with the final product._

# Group 9

## Exploring agents

We are Group 9, and during this semester we have worked on a software within the framework of the **Software Development** course in **TUHH**.

The goal of the project was to simulate a damaged area in which agents would be able to explore and organize the rescue process. To achieve that, the agents would have to explore the area multiple times so they can get more efficient with machine learning.

To do that, we used Python as a programming language. The area is computed as a matrix called *maze*, and we have two solutions for this problem: one that only includes one agent and another that can withstand multiple agents (cf: *How to use* part).

---

In this folder you can find the results of Group 9's project. These should be the files that appear in the `ExploringAgent` folder:
```
GenerateMaze.py
maze.npy
mazeClass.py
mazeEditor.py
MultipleAgentExploration.py
SoloAgentExploration.py
```

To display the results graphically, we used the library pygame: https://github.com/pygame-community/pygame-ce/releases

## How to use

### 0 - How to run a `.py` file
To run a python file, you should open a terminal window and go to the folder in which the files are using the command `cd`.
Once there, type `python [name_of_the_file.py]` and the program should run.

If it doesn't, you might find a solution on this website: https://digiscorp.com/how-to-run-python-file-in-terminal/

If you want to stop a program early, press `Ctrl` + `C` in the terminal where you launched the program and it should stop.

### 1 - Create a new maze: `GenerateMaze.py` 
To get started, you need a maze. There is a default maze provided in this folder (`maze.npy`), but to create one from scratch, you should run the file `GenerateMaze.py`, and then follow the instructions. It will create a `.npy` file to store the maze.

### 2 - Edit an existing maze: `mazeEditor.py`
If the maze you created is not of your liking, you can edit it with the editor. To use the editor, run the program `mazeEditor.py` and follow the instructions.

### 3 - Start a simulation
Once you have a maze, you can start exploring it with one or multiple agent(s).
* to explore using **one agent**, run the `SoloAgentExploration.py` file and follow the instructions. Please be aware that this program uses iterative deepening depth first search, and to see improving results, you may want to set a large number of simulations.
* to explore using **several agents**, run the `MultipleAgentExploration.py` file and follow the instructions. This program only uses breadth first search, so it only needs 2 simulations to achieve its best performance.

During simulations, you can press keys to fasten the exploration:
* 1: x1 speed
* 2: x2 speed
* 4: x4 speed
* 8: x8 speed
* 9: x16 speed
* 5: "x50" speed (the fastest it can show on screen/it can be computed)