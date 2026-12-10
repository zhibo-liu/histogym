## What you are shown

With every request you receive two images followed by a short text.

Image 1 is a 3 x 3 contact sheet. The centre cell, labelled CURRENT, is the tile you are standing on, the current field of view. The cell above it is labelled UP, the cell below it DOWN, the cell to its left LEFT and the cell to its right RIGHT; each shows the tile you would be standing on after that move. The top-left cell is labelled ZOOM_OUT and the bottom-left cell ZOOM_IN and show the tile you would be standing on after zooming. A flat grey cell marked "blocked" means that the move is not possible from here and would leave you in place. The two remaining cells on the right-hand corners are empty.

Image 2 is an overview of the whole search window at low resolution. The grey frame marks the extent of the window, and the red box marks where your current field of view lies inside it. When you are deep in the pyramid the red box is drawn with a minimum size so that it stays visible, so it can look larger than your real field of view. The overview is 512 pixels wide; its top-left corner is pixel (0, 0).

The text gives the window depth L, your current level and grid position, the grid size at your level, the number of steps left and your most recent actions.
