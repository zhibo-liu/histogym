## Output format

Reply with exactly three lines and nothing else. First describe what you see, then reason about where tumour is most likely, then give the destination in one of the two JSON forms:

Observation: <one sentence: what the current view, the previews and the overview show>
Reasoning: <one sentence: which region is most promising and why>
{"goto": {"z": <level>, "x": <column>, "y": <row>}, "why": "<at most 10 words>"}

or, as the third line, {"box": [<x0>, <y0>, <x1>, <y1>], "why": "<at most 10 words>"}
