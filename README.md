# 千问 · LangCore Live2D 角色包

《星见丘的六重奏》千问正常比例版：浅蓝紫长发、斜戴深蓝贝雷帽、
前置麻花辫、耳坠，白裙+深蓝宽袖外袍。

- 27 个部件（后发/双臂/躯干/脸模/双眼 12 件/嘴 3 件/双眉/耳坠 2 件/
  前发麻花辫/贝雷帽），画布 1752×2336，rig schema 2，faceTurn 关（v1.0.1 起，face_base 含脖子肩膀时开 faceTurn 会脸崩）。
- 图层由 Gemini Nano Banana 3 逐层生成（Neon+高思考），headwear
  拆贝雷帽+双耳坠三件配准，其余原生同坐标。
- 试玩：https://langcore-live2d-studio.togetherconsider.workers.dev/?pkg=guxixi278/qianwen-live2d

美术素材 CC BY-NC-ND 4.0（草案，待权利人确认），见
characters/qianwen/LICENSE.md。

## 仓库内容

- 根目录 `Qianwen.moc3/.cmo3/atlas.png/.model3.json` 等：Cubism 模型
- `langcore.json` + `characters/qianwen/`：LangCore 模型包（27 部件）
- `tools/build_pack.py`：部件裁剪、rig 生成打包脚本（bust:false、禁 faceTurn）

美术素材 CC BY-NC-ND 4.0；代码 MIT。
