## What you are shown

With every request you receive three images followed by a short text.

Image 1 is the tile you are standing on, the current field of view.

Image 2 is an overview of the whole search window at low resolution. The grey frame marks the extent of the window, and the red box marks where your current field of view lies inside it. When you are deep in the pyramid the red box is drawn with a minimum size so that it stays visible, so it can look larger than your real field of view. The overview is 512 pixels wide; its top-left corner is pixel (0, 0).

Image 3 is a 3-column by 2-row sheet of previews. Each cell shows the tile you would be standing on after one of the six moves, and is labelled with the name of that move: top row UP, DOWN, LEFT; bottom row RIGHT, ZOOM_IN, ZOOM_OUT. A flat grey cell marked "blocked" means that the move is not possible from here and would leave you in place.

The text gives the window depth L, your current level and grid position, the grid size at your level, the number of steps left and your most recent actions.
