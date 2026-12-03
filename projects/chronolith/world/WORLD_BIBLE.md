# 《铭晶纪年》（Chronolith Chronicles）世界观与视觉设定圣经

> **一句话定位**：在风雪、煤烟与黄铜蒸汽交织的另类中世纪废土工业世界里，“记忆、知识与燃料”共用同一块矿石——一切哲学命题只藏在算术账本与抉择代价里，由一群讲逻辑、有血肉的正常人用行动走出来。

---

## 一、美学基调与视觉规范

- **叙事质感**：对标《钢之炼金术师 FA》（稳重现实的工业历史感 + 毫不拖泥带水的利落表演 + 克制而真诚的情感重量）。
- **时代与建筑**：另类中世纪 × 早期废土重工业。石砌高架拱桥外加铆接生铁桁架、锈蚀蒸汽阀门、黄铜精密仪表、高耸煤炭供暖烟囱与飘雪灰烬。
- **胶片与调色（35mm Retro Cel + `chronolith_35mm_fma.cube`）**：
  - 90 年代末–2000 年代剧场版赛璐璐质感，微粒感暖调柯达 35mm 胶片。
  - **高光暖琥珀**（煤气灯、炉火、铭晶发光体）、**暗部冷铁青/深褐阴影**（严冬风雪、石拱门夜色），保留细节不死黑。
  - **禁用元素**：赛博霓虹、全息投影、光滑塑料 3D 质感、现代都市元素。

---

## 二、核心物质法则：铭晶 / 烬石（Chronolith / Cinderstone）

1. **记录知识与记忆**：人类可将视觉记忆、声音、工艺手感刻录进琥珀色天然晶柱。
2. **转述复制（10% 损耗铁律）**：每拓印复制一次，不仅损失约 **10% 能量密度**，画面噪点与技艺细节也会永久退化一层（孤本原晶极为珍贵）。
3. **回看过去（黄铜映镜）**：把铭晶装入黄铜光学映镜，借助煤气灯光束与齿轮调焦，像 35mm 老电影一样把过去投映在墙面或白布上。
4. **燃料与不可逆“白灰”**：铭晶同时是驱动蒸汽机车与城市供暖大炉的核心燃料。一旦投入炉膛烧尽，其内部封存的记忆、歌谣与手艺便永久沦为无用的灰白色矿渣——**“白灰（White Ash）”**。
5. **隐藏底层冲突**：整个世界遵循严格的“热值与信息守恒”。矿脉总储量有限，**烧掉历史换来今天活命，还是省下燃料等待明天冻死**，不是口号之争，而是真实摆在账本上的算术题。

---

## 三、三层社会结构与 12 年枯竭危机

- **下城灰区（Low-City Ash Ward）**：矿工、烧炉工、铁路搬运工居住，依靠“白灰大炉”集中供暖；没有铭晶就撑不过零下三十度的暴雪夜。
- **中城工坊区（Mid-City Artisan Quarter）**：映镜匠人、机修学徒、商队聚集；以修补裂纹铭晶、复制旧技艺图谱、维修蒸汽仪表为生。
- **上城提纯塔与纪年署（Upper-City Refining Tower & Archive）**：帝国官僚、学者与重工业能量调度中心；掌握主矿脉配额、军用干线列车与提纯高能铭晶炉。
- **当前危机**：地下地质勘探证实主矿脉将在 **12 年内枯竭**，上城实际供暖损耗还多出一笔账面对不上的 **30% 异常赤字**。

---

## 四、核心常驻角色（拒绝降智反派与谜语人）

| 角色 ID | 姓名 | 定位 | 视觉锚点（English Prompt Anchor） | 性格与沟通原则 |
| :--- | :--- | :--- | :--- | :--- |
| `char_linche` | **林彻**（24岁） | 主角 · 前学徒鉴定匠 | `ch_linche, 1boy, messy dark brown hair, practical short fringe, focused warm amber eyes, oil-stained dark khaki canvas craftsman coat, dark crimson wool scarf, leather tool belt with small brass pouches, folding brass jeweler loupe clipped over left ear, faint coal smudge on knuckles` | 务实、手稳、看重微末细节，擅长用技术手段保住原本会被浪费的东西；说话不绕弯，直接给方案。 |
| `char_holden` | **霍尔德**（38岁） | 反派 · 能源与纪年署总调度官 | `ch_holden, 1boy, neatly combed salt-and-pepper dark hair, subtle stubble, calm steely grey eyes, tired composed gaze, charcoal wool imperial logistics greatcoat with muted brass lapel emblem, crisp dark vest and collared shirt, thin leather-bound geological ledger tucked under arm, weathered engineer hands` | 从下城矿井一路考上来的技术官僚；推行冷酷《统铭法案》的理由完全公开透明——救下 2/3 的人总好过一起冻死；尊重讲道理的专业同行。 |
| `char_sulan` | **苏岚**（19岁） | 搭档 · 蒸汽干线信使/机修学徒 | `ch_sulan, 1girl, short chestnut brown ponytail tucked under goggles, bright sharp hazel eyes, worn brown leather steam-courier jacket, canvas utility satchel, sturdy work gloves, brass railway goggles resting on forehead` | 行动力拉满、记忆力极好、消息灵通；和林彻之间零无效猜忌，收到新情报第一时间同步。 |
| `char_stoker` | **老烧炉工**（58岁） | 第1集关键配角 · 白灰大炉老工长 | `ch_stoker, 1boy, weathered grey short hair under wool flat cap, deep-set tired kind brown eyes, heavy soot-stained furnace apron over patched grey wool sweater, calloused hands gripping a cracked amber crystal` | 一辈子把废晶铲进炉膛，只为自己留下一小块已过世妻子的碎裂记忆晶。 |

---

## 五、五大常驻锚点场景（可跨集高频复用）

1. `scene_ash_station` — **灰烬驿站**：石拱高架桥站台，生铁蒸汽桁架、琥珀油灯、风雪中进站的黑铁蒸汽机车。
2. `scene_brass_shop` — **老黄铜映镜铺**：林彻的砖木工坊，黄铜映镜机、工作台、排架上微弱发亮的琥珀色修补晶。
3. `scene_white_furnace` — **白灰大炉**：下城高耸的铆接铁皮集中供暖塔，白灰碎屑与雪花在探照灯光束里盘旋。
4. `scene_broken_bridge` — **断桥矿坑口**：通向古代铭晶深矿井的石砌断桥与钢缆栈道，晨雾弥漫。
5. `scene_train_dining` — **蒸汽快车餐车**：帝国干线软席餐车，紫檀木车壁、拱形黄铜窗外暴雪呼啸、桌面台灯与两杯热红茶。

---

## 六、RWKV 数据飞轮规范

每一次成片渲染并经 QC 质检通过后，管线自动输出 `projects/<project_id>/rwkv_datalake/manifest.jsonl`，归档标准配对样本：
- 35mm《钢炼》风 `keyframe.png` + 24fps `mp4` 视频段
- 结构化景别/运镜字段 + 中英文 Prompt 与对白文本
- 作为下一阶段 **RWKV-7 编剧分镜微调** 与 **Wan 2.2 → RWKV-7 时序蒸馏 + 3D-VAE 潜空间训练** 的原生高质量底料。
