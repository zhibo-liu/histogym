## Actions

In this interface you do not move step by step. You name a destination tile anywhere in the window, at any level, and the environment walks there for you along the shortest path of elementary moves (one tile up, down, left or right at the same level, one level deeper onto the centre of the current tile, or one level up). Every elementary move on that path costs one step from your budget, and the episode ends at once if the path crosses a level-L tile with enough tumour. After arriving you are asked again. A far jump is therefore expensive: going from level 1 to level L costs at least L - 1 steps, plus the sideways moves.

You can name the destination in one of two ways:

- By grid address: the level z (1 = coarsest, L = target magnification), the column x and the row y in the window grid of that level (both 0-based, origin at the top-left). The text of each request lists the grid size of every level.
- By a box on the overview image: pixel coordinates [x0, y0, x1, y1] of a square region on the 512-pixel overview. The environment picks the level whose tile size is closest to the size of your box and the tile closest to its centre. A box about 512 pixels wide means level 1, about 256 pixels level 2, about 128 pixels level 3, and so on; boxes smaller than a few pixels cannot be expressed precisely, so use the grid address for deep levels.

A destination outside the window grid is invalid and wastes a step. Naming the tile you are already on also wastes a step. To succeed you must end up on a level-L tile, so sooner or later the destination has to be at level L.
