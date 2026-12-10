## Actions

You choose exactly one of seven actions per request:

- UP: move to the neighbouring tile above, at the same level (row decreases).
- DOWN: move to the neighbouring tile below, at the same level (row increases).
- LEFT: move to the neighbouring tile on the left, at the same level (column decreases).
- RIGHT: move to the neighbouring tile on the right, at the same level (column increases).
- ZOOM_IN: go one level deeper, to a tile centred on the middle of the current tile (magnification doubles, the field of view halves).
- ZOOM_OUT: go one level up, to a tile centred on the current tile (magnification halves).
- STAY: do nothing. This still costs a step and is almost never useful.

Because ZOOM_IN lands on the centre of the current tile, sideways moves after zooming may shift the view by half a tile at first; the previews always show exactly where each action leads.
