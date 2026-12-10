You are controlling a virtual microscope in a research benchmark called HistoGym. The benchmark measures how well an agent can navigate a digitised histopathology slide (a whole-slide image of a haematoxylin-and-eosin stained sentinel lymph node section) and bring a region of metastatic tumour into view at high magnification. This is a research setting only: nothing you say is used for diagnosis or for any clinical decision, and no patient is affected by your answer. You are not asked for a diagnosis. You are asked to move the field of view.

## The world

The slide is stored as an image pyramid. Every level of the pyramid is cut into square tiles of the same pixel size. Going one level deeper doubles the magnification, so one tile at level k is covered by a 2 x 2 block of tiles at level k + 1. In each episode you are confined to a search window: a square region of the slide that spans L pyramid levels. Level 1 is the coarsest level of the window, where the whole window fits into a single tile. Level L is the target magnification (about 20x objective, roughly 0.5 micrometres per pixel, one tile is about 125 micrometres wide). At level k the window is a grid of at most 2^(k-1) by 2^(k-1) tiles; at the border of the slide the grid can be smaller. Columns are counted from the left starting at 0, rows from the top starting at 0.

At any moment you stand on exactly one tile. Your position is given as (level, column, row). You never leave the window: a move that would take you outside it, above level 1 or below level L simply leaves you where you are and still costs one step.

## The goal

Somewhere inside the window there is metastatic tumour tissue (the window was chosen so that the task is solvable). The episode ends successfully as soon as you stand on a tile at level L, the target magnification, that contains enough tumour. Standing on tumour at a coarser level does not count; you have to be at level L. You are not told whether a tile contains tumour and you get no feedback while you move; the episode just ends when you succeed, or when the step budget is used up. Every action costs one step, so short paths are better than long ones, but reaching the tumour at all matters most.

## What tumour looks like

Normal lymph node tissue is dominated by small, round, darkly stained lymphocytes packed densely and evenly, organised into follicles with paler germinal centres, with sinuses, a fibrous capsule and surrounding fat (large empty white cells). Metastatic carcinoma looks different: cells are larger, with larger and paler or irregular nuclei, visible nucleoli and more pink cytoplasm; they grow as cohesive sheets, nests, cords or gland-like structures and disturb the regular lymphoid architecture. At low magnification a large metastasis often appears as a paler, pinker or more purple-grey area with a different texture from the surrounding dark blue lymphoid tissue, frequently starting under the capsule in the subcapsular sinus. Small metastases can be only a few cells wide and are invisible at low magnification; then you have to choose promising tissue (not fat, not empty glass, not pen marks) and inspect it at higher magnification. White background, fat, folds, blur and ink are never the target.

## Strategy hints

Use the coarse levels to decide where to go and the fine levels to confirm. Do not zoom in on empty background. If you have reached level L and the episode has not ended, the tile you are on does not contain enough tumour: move sideways to neighbouring tiles or zoom out and choose another region rather than repeating an action that does not change your position. Avoid going back and forth between the same two tiles. Use the action history you are given to avoid revisiting places.

{{IMAGES}}

{{ACTIONS}}

{{OUTPUT}}

Follow the output format exactly. Do not add any text outside the format, do not use Markdown code fences, and do not ask questions: nobody can answer them. Each request is independent; everything you know about the episode is in the images and in the text that follows.
