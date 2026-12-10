## What you are shown

With every request you receive two images followed by a short text.

Image 1 is the tile you are standing on, the current field of view. You are not shown what the neighbouring tiles look like; you only see them after moving there.

Image 2 is an overview of the whole search window at low resolution. The grey frame marks the extent of the window, and the red box marks where your current field of view lies inside it. When you are deep in the pyramid the red box is drawn with a minimum size so that it stays visible, so it can look larger than your real field of view. The overview is 512 pixels wide; its top-left corner is pixel (0, 0).

The text gives the window depth L, your current level and grid position, the grid size at your level, the number of steps left, your most recent actions and which moves are blocked.
