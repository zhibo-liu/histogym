<!-- 基础 prompt：七张 tile（当前 + 六个落点）+ 窗口缩略图。静态指令块由 llm_policy.build_static 拼出：
     _common.md 里的 {{IMAGES}} / {{ACTIONS}} / {{OUTPUT}} 换成下面三行指到的文件。
     images 一行按 --layout 取（separate = 三张图；montage = 3×3 蒙太奇 + 缩略图）；
     actions / output 按 --interface 取（step / jump）。 -->
images: images-{layout}.md
actions: actions-{interface}.md
output: output-{interface}.md
