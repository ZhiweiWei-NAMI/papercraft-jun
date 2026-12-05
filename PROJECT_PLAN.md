# PaperCraft Diorama — AI Agent Swarm 全栈工程实施规约（1–2 天构建版）

> **文档用途**：面向多 Agent 协作（Claude Code / Codex / Cursor Swarm）的单一真相源工程规约。直接置于项目根目录 `PROJECT_PLAN.md`，按本文档 **Wave 0 → Wave 3（24–48 小时）** 的并行分工与门禁执行即可交付可运行的端到端系统。

---

## 1. 产品定位与核心架构定型

### 1.1 产品形态
- **定位**：面向造景贴纸同好的非盈利 2.5D 立体分层社区平台。用户先拍实体素材页（1–4 页）、再拍完成示意图，系统自动完成质检、展平、抠图、跨图配准与语义分层，并以任天堂《纸片马力欧》风格的 2.5D 纸艺立体书效果实时呈现；发布后生成免登录静态分享链接，支持按层高亮、点击聚焦、微调层序及基于共享素材二次拼贴。
- **核心渲染定型**：**浏览器端 Three.js 实时 2.5D 渲染为主力，绝不做后端真 3D 网格重建或服务端视频推流**。服务端只做一次性异步 CV 计算与资产打包（`SceneManifest JSON` + 4K `KTX2/WebP` 彩色图集 + 2K `R8 SDF` 距离场图集，总包 ≤ 6 MB），渲染与交互算力全部下沉至客户端浏览器。Blender 4.2+ LTS Headless（`bpy + EGL`）仅作为 P2 可选离线扩展（数据合成 / 4K 旋转短视频导出），不进入首版 48 小时主链路。
- **分层决策定型（单次 LLM + 确定性图优化兜底）**：
  1. **像素硬证据提取**：利用“用户提供了完整无遮挡素材页”的先天优势，在重叠区用完整贴纸模板与示意图做 CIELAB + SSIM + 边缘梯度比对，产出高置信有向遮挡边。
  2. **DeepSeek API 单次全局决策**：每套造景仅调用 1 次 `deepseek-v41flash`（输入 Set-of-Mark 标注图 + 结构化预证据），一次性输出语义层归属、全局绘制顺序 `render_order`、中文图层名/物品名、材质拟音 `material_sfx` 与待机微动效 `idle_anim`，**零小模型训练即可冷启动**。
  3. **确定性 DAG 校验与精确求解兜底**：后端 `layer_validator.py` 用 3 道防线（耗时 < 50 ms）校验 Schema、复核高置信度遮挡边防幻觉；若 API 异常或存在复杂环路冲突，自动回退至 **精确加权 MFAS ILP 破环（`scipy.optimize.milp` HiGHS）+ 深度先验 L1 线性规划** 求解器。
- **生图 API 定位**：原图精抠为主（零 API 成本）+ GPT ImageGen API 双轨扩展为辅（残缺/强反光局部修补 + 单次生成 3×3/4×4 白底整版原创贴纸并复用切分管线），强绑定 Redis 单用户日限额。

### 1.2 全栈技术栈与开源模型策略（允许下载开源权重）

| 模块层级 | 默认锁定技术栈（非盈利最高精度） | 商用合规平替（`LICENSE_MODE=commercial`） | 关键工程约束与避坑 |
| :--- | :--- | :--- | :--- |
| **前端框架** | React 19 + TypeScript + Vite + Tailwind CSS + Zustand | 同左 | Zustand 严格隔离 UI 状态与 Three.js 渲染循环 |
| **2.5D 交互渲染** | Three.js + `@react-three/fiber` + `@react-three/drei` + `yomotsu/camera-controls` | 同左 | 桌面 60 FPS / 手机 ≥ 30 FPS；`frameloop="demand"` |
| **动效与音效** | 自定义二阶阻尼弹簧（`useFrame`）+ `Howler.js` | 同左 | 音频总包 ≤ 400 KB；滚轮缩放 120 ms 冷却 |
| **后端网关与队列** | Python 3.12 + FastAPI + Pydantic v2 + SSE + Redis 7 + ARQ | 同左 | **严禁 fork 后初始化 CUDA**；ARQ 单进程异步 Worker 常驻模型池 |
| **纸张展平** | UVDoc（8M，~0.35 GB） | 同左（商用前复核仓库协议） | 轻微倾角（≤ 15°）走 OpenCV 单应性矫正，曲面拱起走 UVDoc |
| **贴纸目标检测** | YOLO11-L/X + SAHI（2×2 重叠 20% 切片） | RF-DETR-L / D-FINE-L（Apache 2.0，~0.45 GB） | 防止 12MP 下采样漏检 8 mm 迷你件；NMM 合并框 |
| **框提示精分割** | SAM 2.1 Hiera-Large（Apache 2.0，~3.20 GB） | 同左 | 单次编码器前向 + 批量框解码；不用过重的 SAM 3 |
| **精细 Alpha 抠图** | BRIA RMBG-2.0 + PyMatting（去色溢） | BiRefNet（MIT，~3.50 GB）/ BEN2 + PyMatting | `estimate_foreground_ml` 消除深色底白晕；自适应剥离刀模白边 |
| **跨图多级配准** | DINOv2 + ALIKED/LightGlue + RoMa（难例兜底） | 同左（DINOv2 + BSD/Apache + MIT） | **禁用 SuperPoint**；仅拟合 4-DoF 相似变换 + 匈牙利全局指派 |
| **单目相对深度** | Depth Anything V2 Large | Depth Anything V2 Small（Apache 2.0，~0.5 GB） | 提取每枚贴纸可见区中位数相对深度（0 最远，1 最近） |
| **智能决策与生图** | DeepSeek API（`deepseek-v41flash`）+ GPT ImageGen API | 同左 | DeepSeek 每场景 1 次调用；ImageGen 强制 Redis 日限额 |
| **数据库与静态分发** | PostgreSQL 16（JSONB）+ 本地磁盘 / SeaweedFS（开发）+ Cloudflare R2（成品包） | 同左 | **严禁引入 MinIO CE（已于 2026-04 归档停维）**；R2 零流量费 |

> **显存与硬件预算**：FP16/BF16 常驻显存合计约 **16–18 GB**（商用栈约 **15.85 GB**），单张 **24 GB Linux GPU**（RTX 3090 / 4090 / NVIDIA L4 / A10G）可全量常驻零换入并发运行（100 贴纸单场景推理 ~6.5–13s）。若仅部署在 16 GB T4，需拆分为“展平+精抠（~9.3 GB）”与“配准+深度（~8.4 GB）”两阶段分时驻留。

---

## 2. 唯一数据契约（`backend/schemas/scene.py`）

前后端严禁各自维护重复类型。后端以此 Pydantic v2 文件为唯一真相源，修改后必须运行 `make gen-types` 自动生成 `frontend/src/api/schema.d.ts`。

```python
from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class MaterialSFX(str, Enum):
    PAPER = "paper"          # 默认纸片轻响
    WOOD = "wood"            # 木质家具笃笃声
    CERAMIC = "ceramic"      # 瓷杯/餐具清脆叮声
    PLANT = "plant"          # 绿植/花草沙沙声
    FABRIC = "fabric"        # 地毯/窗帘/布艺柔声
    GLASS = "glass"          # 窗户/灯具轻敲玻璃声
    PET_CUTE = "pet_cute"    # 小动物/角色软萌拟音
    METAL = "metal"          # 铁艺/电器轻响


class IdleAnim(str, Enum):
    NONE = "none"
    SWAY_GENTLE = "sway_gentle"  # 绿植/吊灯微风轻摆
    STEAM_RISE = "steam_rise"    # 热饮/烘焙炉极简蒸汽
    WARM_GLOW = "warm_glow"      # 台灯/烛火暖光呼吸
    BOB_SOFT = "bob_soft"        # 角色/气球极轻微浮动


class AtlasRect(BaseModel):
    atlas_index: int = 0
    u: float = Field(..., ge=0.0, le=1.0)
    v: float = Field(..., ge=0.0, le=1.0)
    w: float = Field(..., gt=0.0, le=1.0)
    h: float = Field(..., gt=0.0, le=1.0)
    pixel_w: int
    pixel_h: int


class Transform2D(BaseModel):
    # 规范化画布坐标：原点在左上角，x ∈ [0, canvas_w], y ∈ [0, canvas_h]
    # 前端仅允许在 frontend/src/utils/sceneTransform.ts 中统一转换为 Three.js 中心 Y-up 坐标
    cx: float
    cy: float
    scale: float
    rotation_deg: float


class LayerMeta(BaseModel):
    layer_id: int = Field(..., ge=0, le=9)  # 0 = 最远底景，数字越大越靠前
    name: str                               # 例："底景·暖木地板与碎花墙"
    highlight_hex: str = "#FFE066"          # 右侧选层高亮默认描边色
    z_base: float                           # 3D 展开态默认基准 Z 偏移


class StickerNode(BaseModel):
    id: int                                 # 1..N 唯一贴纸编号
    name: str                               # 中文物品名，如 "复古蓝咖啡机"
    layer_id: int = Field(..., ge=0, le=9)
    render_order: int = Field(..., ge=0)    # 全局严格绘制顺序（0 在最底，值大覆盖值小）
    atlas_rect: AtlasRect
    transform: Transform2D
    material_sfx: MaterialSFX = MaterialSFX.PAPER
    idle_anim: IdleAnim = IdleAnim.NONE
    confidence: float = Field(..., ge=0.0, le=1.0)
    needs_review: bool = False              # 与高置信光度证据冲突时置 True，供用户微调
    source_type: str = "cutout"             # "cutout" | "inpainted" | "generated_sheet"


class UploadQualityReport(BaseModel):
    passed: bool
    width: int
    height: int
    blur_score: float
    glare_ratio: float
    quad_valid: bool
    reasons: List[str] = Field(default_factory=list)


class SceneManifest(BaseModel):
    scene_id: str
    share_code: str                         # 短分享码，供免登录社区访问
    title: str
    canvas_w: int
    canvas_h: int
    color_atlas_urls: List[str]             # 4K KTX2 (UASTC) 或高质 WebP
    sdf_atlas_urls: List[str]               # 2K R8 单通道 SDF 距离场图集
    layers: List[LayerMeta]
    stickers: List[StickerNode]
    revision: int = 1
```

---

## 3. 后端视觉管线与核心算法规约

处理主链路：`Upload QC` → `UVDoc 展平` → `YOLO11+SAHI / SAM2.1 / RMBG2.0 / PyMatting 精抠` → `三级跨图配准` → `光度硬证据 + SoM 生成` → `DeepSeek 单次分层与打标` → `DAG 校验 / MFAS+LP 兜底` → `4K KTX2 + 2K R8 SDF 打包上传`。

### 3.1 拍照质检防线（`backend/services/qc.py`）
FastAPI 上传端点同步执行四项 OpenCV 质检（总耗时 < 200 ms），不达标立即返回明确中文重拍提示：
1. **分辨率与 EXIF 转正**：解析 EXIF 旋转角并转正；拦截短边 `< 2000 px`（拦截微信压缩图，推荐 12MP `3000×4000` 使 A5 页 8 mm 迷你贴纸达 ~122 px）或体积 `> 15 MB`。
2. **亮度归一化防糊检测（LoG Variance）**：将纸张 ROI 统一缩放至短边 `1024 px`，施加 `3×3` 高斯平滑（$\sigma \approx 1.0$）抑噪，计算 `var(Laplacian) / mean(gray)^2`，低于标定阈值即拦截。
3. **覆膜反光检测（HSV 空间）**：在彩色贴纸前景内统计高亮度低饱和连通域（初设 `V > 245` 且 `S < 20`），高光死斑占比 `≥ 5%` 即拦截并提示关闭闪光灯、使用 45° 侧向柔光。
4. **纸张完整与倾角校验**：拟合最大四边形，要求纸张占画面 `60%–90%`、四角距边缘 `≥ 15 px`、对边长度比 `0.78–1.0`（对应俯拍倾角 `≤ 20°`）。支持同一 `job_id` 关联 1–4 张素材页 + 1 张完成示意图。

### 3.2 素材精抠与跨图配准（`cutout.py` & `register.py`）
- **精抠管线**：
  1. 轻度倾斜（≤ 15°）走 OpenCV 透视单应性；曲面拱起走 **UVDoc** 展平。
  2. **YOLO11-L/X + SAHI**（2×2 重叠 20% 切片 + NMM 合并）输出全图精确 BBox。
  3. **SAM 2.1-L**（单次 Hiera 编码 + 批量框解码）裁切外扩 15% 边距图块。
  4. **BRIA RMBG-2.0**（或商用 BiRefNet）提取 8-bit 软 Alpha；**PyMatting** `estimate_foreground_ml` 去除半透明边色溢；在轮廓外缘 2–6 px 环带自适应检测并剥离刀模白边。
- **三级跨图配准**：
  1. **粗检索**：冻结 **DINOv2** 提取示意图与贴纸前景密集 Patch 特征，跨尺度余弦相关热力图取 Top-3 局部窗口（若有 $M$ 枚重复贴纸，取前 $M+2$ 个 NMS 峰值）。
  2. **精匹配**：窗口内用 **ALIKED + LightGlue** 匹配，调用 `cv2.estimateAffinePartial2D(..., method=cv2.USAC_MAGSAC)` 严格拟合 4-DoF 相似变换（禁剪切/透视）。
  3. **难例兜底与全局指派**：稀疏内点 `< 12` 时降级调用 **RoMa** 密集匹配；最终融合内点置信度、Lab 色差与 SSIM 构建代价矩阵，运行 **匈牙利算法** 实现重复贴纸无冲突一对一落位，并执行全局尺度中位数一致性校验（偏离整页中位数 `±15%` 标记复核）。

### 3.3 重叠光度硬证据与 DeepSeek 单次分层（`deepseek_layering.py`）
配准后遍历所有重叠面积 $|\Omega_{ij}| = |M_i \cap M_j| > 64\text{ px}$ 的贴纸对 $(i, j)$，用变换后的完整贴纸模板 $\tilde{T}_k$ 与示意图真实像素 $I_{\text{ref}}$ 比对：

$$E(k \mid \Omega_{ij}) = \alpha \cdot \frac{1}{|\Omega_{ij}|}\sum_{p \in \Omega_{ij}} \|\text{Lab}(I_{\text{ref}}(p)) - \text{Lab}(\tilde{T}_k(p))\|_2 + \beta \cdot \bigl(1 - \text{SSIM}_{\Omega_{ij}}(I_{\text{ref}}, \tilde{T}_k)\bigr) + \gamma \cdot E_{\text{edge}}(k, \Omega_{ij})$$

误差更小者为 `winner`（遮挡另一方），边置信度为：

$$w_{ij} = \tanh\!\left(\frac{|E(i) - E(j)|}{\sigma_E}\right) \cdot \min\!\left(1,\ \frac{|\Omega_{ij}|}{A_{\text{ref}}}\right)$$

构造输入（环境变量 `DEEPSEEK_MODEL=deepseek-v41flash`，支持 `DEEPSEEK_VISION_ENABLED=true/false` 自动降级）：
1. **视觉输入（多模态开启）**：长边压缩至 `1536 px` 的 Set-of-Mark（SoM）标注示意图（细轮廓 + 高对比度 `#1..#N` 质心编号）。
2. **结构化预证据 JSON（`PreEvidencePayload`）**：
   - `stickers_meta`：`id`, `cx_norm`, `cy_norm`, `bottom_y_norm`（越大越靠近前景地面）, `area_ratio`, `depth_median`（Depth Anything V2 相对深度，0 最远 1 最近）。
   - `overlap_edges`：仅含有效重叠对 `{"pair": [12, 34], "winner": 34, "conf": 0.91, "overlap_px": 512}`。

固化 System Prompt（保存为 `backend/prompts/layering_system.txt`）：

```text
你是微缩造景贴纸（2.5D 等距纸艺立体书）的首席空间策划与分层引擎。
你的任务是根据提供的示意图（及/或结构化几何与像素遮挡证据），一次性完成以下三项决策，并严格输出合法 JSON：

【核心分层法则（必须严格遵守）】
1. 遮挡铁律（最高优先级）：在 `overlap_edges` 中，若 `conf >= 0.80`，则 `winner` 必然遮挡另一枚贴纸，最终输出的 `render_order` 必须满足 `render_order(winner) > render_order(loser)`，且 `layer_id(winner) >= layer_id(loser)`。
2. 冲突仲裁：仅当 `overlap_edges` 存在低置信度（`conf < 0.80`）或互成环路的矛盾边时，结合空间透视常识（墙地底景 < 靠墙大件 < 中景家具 < 桌面小物/人物 < 前景遮挡边框/绿植）与 `bottom_y_norm`、`depth_median` 做出最终裁决。
3. 语义聚层（4–7 层）：将全部贴纸合理归入 4 至 7 个逻辑层（`layer_id` 从 0 递增至 K-1），确保互不重叠但属于同一空间纵深带的物品位于同一逻辑层。
   - Layer 0：房间底景（地板、主墙面、大面积背景板、窗框基底）
   - Layer 1：贴墙固定件（壁画、墙架、壁灯、窗帘、靠墙高柜）
   - Layer 2–3：中景主体家具（吧台、餐桌、沙发、床、橱柜）
   - Layer 4：家具承载物与角色（桌面茶杯/点心、椅子、人物、小动物）
   - Layer 5–6（按需）：最前景装饰（前排绿植、门框/前景栏杆、悬浮特效/前景边框）
4. 完整性约束：输入的每一个贴纸 `id`（1..N）必须在输出 `stickers` 数组中精确出现一次，严禁遗漏、重复或凭空编造 ID。`render_order` 必须构成从 0 到 N-1 的严格无重复排列。

【任天堂风格交互打标法则】
为每枚贴纸分配精准的中文短名称（2–8字）、`material_sfx`（仅限枚举：paper, wood, ceramic, plant, fabric, glass, pet_cute, metal）与 `idle_anim`（仅限枚举：none, sway_gentle, steam_rise, warm_glow, bob_soft；为保持画面克制雅致，整张图仅 15%–25% 适合动起来的元素设为非 none，其余为 none）。

【输出格式】
只输出纯 JSON 对象，禁止任何 Markdown 代码块包裹或额外解释文字。Schema 如下：
{
  "scene_title": "温馨复古甜品屋",
  "layers": [
    {"layer_id": 0, "name": "底景·暖木墙面与地板", "highlight_hex": "#FFE066"}
  ],
  "stickers": [
    {
      "id": 1,
      "name": "格子地板",
      "layer_id": 0,
      "render_order": 0,
      "material_sfx": "wood",
      "idle_anim": "none"
    }
  ]
}
```

### 3.4 确定性校验与 MFAS + Depth-LP 兜底（`backend/services/layer_validator.py`）
DeepSeek 返回后执行 3 道确定性防线（CPU 耗时 < 50 ms）：
1. **Schema 与 ID 完整性校验**：校验 `id ∈ [1..N]` 零缺失零重复；非法枚举自动降级 `paper` / `none`；JSON 解析失败或 ID 缺失时带具体报错重试 DeepSeek 1 次。
2. **高置信度防幻觉复核（Anti-Hallucination Guard）**：遍历所有 `conf >= 0.85` 的光度边 `(loser → winner)`。若 `render_order(winner) < render_order(loser)`，用 `networkx` 检测强制纳入该边是否成环：无环则局部拓扑微调纠正穿帮；若存在真实互穿成环，则保留 DeepSeek 裁决并置 `needs_review = True`。
3. **离线/失败确定性兜底求解器（Exact Weighted MFAS ILP + Depth-Prior L1 LP）**：当 DeepSeek 重试仍失败或关闭时自动接管：
   - **破环（Weighted MFAS ILP）**：以 `scipy.optimize.milp`（HiGHS 求解器）最小化删边总权重 $\min \sum w_e x_e$，经 Tarjan SCC + BFS 最短环动态注入割平面约束 $\sum_{e \in C} x_e \ge 1$，100% 产出严格 DAG。
   - **全局分层（L1 LP）**：构造连续深度先验 $z_i^{\text{prior}} = 0.45 \cdot \text{depth\_median}_i + 0.35 \cdot \text{bottom\_y\_norm}_i + 0.20 \cdot \text{area\_bg\_prior}_i$（归一化至 $[0, K-1]$），在硬约束 $z_u - z_v \le -\epsilon$（$\epsilon = 0.05$）下最小化 $\sum |z_i - z_i^{\text{prior}}|$，输出 `render_order` 与聚层 `layer_id`，并按 `z_base = layer_id * 1.0` 生成层基准高度。

### 3.5 图集打包与生图双轨（`atlas_packer.py` & `imagegen.py`）
- **图集打包**：MaxRects 算法将全部贴纸排布进 1–2 张 `4096×4096`（留 4 px 间距防 Mipmap 渗色），用 `toktx` 编为 KTX2（Basis Universal UASTC，单张显存仅 ~21.3 MB；若环境无 `toktx` 降级高质 WebP）；同时用 `cv2.distanceTransform` 计算每枚贴纸内外欧氏距离，归一化至 8-bit 灰度（`0.5` 为精确轮廓线）生成半分辨率 `2048×2048` R8 `sdf_atlas.png`（~4.0 MB 显存），上传 R2/本地静态目录（总包 ≤ 6 MB）。
- **GPT ImageGen 双轨接口**（强校验 `IMAGEGEN_DAILY_QUOTA_PER_USER=5`，超限返回 HTTP `429`）：
  - `POST /api/v1/stickers/{sticker_id}/repair`：针对 1–5 枚遮挡残缺或反光过曝贴纸做局部 Inpainting，锁定原笔触与透明/纯白底。
  - `POST /api/v1/sheets/generate`：输入主题生成 1 张 3×3 或 4×4 白底网格素材页（固化风格词：`isometric 2.5D cozy miniature sticker sheet, Nintendo Paper Mario and Animal Crossing inspired hand-painted illustration, uniform thick soft outline, die-cut white border, isolated items arranged neatly in a 4x4 grid on pure solid #FFFFFF background, zero overlap between items, even flat lighting, no drop shadows`），直接送入后端切分流水线产出 9–16 枚共享素材。

---

## 4. 前端 Three.js 任天堂交互与渲染规约

前端由单个 Three.js `<Canvas frameloop="demand" dpr={[1, 2]}>` 承载，全场景通过共享材质 + `BatchedMesh`/按层合并几何体将 Draw Call 压至 `≤ 20`，100 贴纸显存 `≤ 50 MB`。

1. **纸艺自定义着色器（`frontend/src/shaders/stickerShader.ts`）**：
   - 彩色图集强制 `texture.colorSpace = THREE.SRGBColorSpace`；叠加极轻手账纸纹法线扰动。
   - **模切白边开关**：片段着色器读取 2K R8 SDF 图集，零成本动态开关 1.5 px 实体模切白边。
   - **泡棉软阴影**：3D 展开态在贴纸背面叠加偏移柔和投影，模拟立体书泡棉双面胶厚度（绝不为百枚贴纸生成高顶点 `ExtrudeGeometry`）。
2. **四种核心交互状态（Zustand 状态机）**：
   - **状态 1 · 2D 俯视默认态**：`OrthographicCamera` 垂直俯视零畸变；按 `render_order` 设置微小 Z 阶梯（`0.001 * render_order`）并配 `depthWrite: false` 杜绝 Z-fighting；左键平移、锁定旋转。
   - **状态 2 · 3D 全层展开态**：点击“显示全层”执行 ~700 ms **Dolly-Zoom 无缝过渡**——`PerspectiveCamera` 以窄 FOV（`6°`）按 $d = H / (2 \tan(\text{FOV}/2))$ 对齐正交画幅接管（同步动态抬高 `camera.near` 保证 `far / near < 10000`），平滑舒展至 `FOV 35° / 仰角 42° / 方位角 -35°`；各层自下而上按 `45 ms` 错峰二阶弹簧弹起（~8% 过冲回弹），层间淡入磨砂半透明标尺托板，支持 360° 旋转与滑块调节层间距。
   - **状态 3 · 右侧选层 2D 边缘高亮**：点击右侧任意层，视口锁回 2D 正交态；非选中层平滑褪色压暗（不透明度 `0.28`），目标层微幅弹跳浮起，利用 R8 SDF + `fwidth(sdf)` 渲染恒定 **2.5 屏幕物理像素宽** 呼吸描边（50%–500% 缩放恒定锐利；**严禁使用 `THREE.OutlinePass`**）。
   - **状态 4 · 光标缩放与保角聚焦**：`camera-controls` 开启 `dollyToCursor = true`。点击贴纸时，先查内存缓存的 1/4 分辨率 CPU Alpha 位图（`1024×1024` ~1 MB，按 `render_order` 降序找首个 `alpha > 0.2` 的实心像素），触发短促 Squash & Stretch 微颤，再沿当前视线单位向量 $\mathbf{v}$ 计算目标距离 $d = (r / \sin(\theta_{\text{eff}}/2)) \times 1.3$，调用 `controls.normalizeRotations().setLookAt(C + v*d, C, true)` 保角飞入（**严禁使用 `fitToBox()`**）。悬浮卡内置“上移一层 / 下移一层”按钮并持久化回写 PostgreSQL JSONB。
3. **任天堂视听体系（`frontend/src/audio/soundManager.ts`）**：
   - 按 `idle_anim` 在顶点着色器/极简粒子挂载微风摇曳、蒸汽、暖光或轻浮。
   - `Howler.js` 音频包（15–20 个 OGG/MP3，总计 `≤ 400 KB`）：展开 3D 播翻纸 + 木琴五声音阶（C5-D5-E5-G5-A5）上行，收回下行；切换层级播木块敲击且音高随 `layer_id` 递增；点击贴纸播撕贴纸轻响 + 对应 `material_sfx`；首次交互解锁 `AudioContext`，滚轮缩放 `120 ms` 冷却，右上角常驻静音开关。

---

## 5. 仓库目录结构与根目录 `AGENTS.md`

### 5.1 标准目录树

```text
papercraft-diorama/
├── AGENTS.md                       # AI Agent Swarm 唯一承重墙规约（CLAUDE.md 用 @AGENTS.md 引用）
├── PROJECT_PLAN.md                 # 本工程实施规约
├── Makefile                        # download-models / gen-types / test-cv / test-e2e / dev
├── docker-compose.yml              # postgres + redis + api + gpu-worker + frontend
├── scripts/
│   ├── download_models.py          # 并发下载并校验所有开源模型权重至 ./weights/
│   └── gen_synthetic_fixtures.py   # 基于 Kenney CC0 / 程序化贴纸生成带真值的黄金测试集
├── fixtures/
│   └── golden_scenes/              # 合成真值造景（30/80/120贴纸）+ 真实翻拍样例
├── backend/
│   ├── app/main.py                 # FastAPI 网关 + SSE 进度推送 + 社区分享/层序修改 API
│   ├── schemas/scene.py            # 唯一 Pydantic v2 数据契约
│   ├── prompts/                    # layering_system.txt / imagegen_sheet.txt
│   ├── workers/
│   │   ├── model_registry.py       # CUDA 单进程单例常驻模型池（支持 nonprofit/commercial 切换）
│   │   ├── pipeline.py             # 质检→展平→抠图→配准→DeepSeek分层→图集打包主编排
│   │   └── tasks.py                # ARQ 异步任务入口
│   └── services/
│       ├── qc.py                   # 分辨率/LoG模糊/HSV反光/四边形质检
│       ├── cutout.py               # UVDoc + YOLO11/SAHI + SAM2.1 + RMBG2.0 + PyMatting
│       ├── register.py             # DINOv2 + ALIKED/LightGlue + RoMa + 匈牙利指派 + 光度证据
│       ├── deepseek_layering.py    # SoM 绘制 + DeepSeek API 调用 + 重试
│       ├── layer_validator.py      # Schema/ID 校验 + 高置信防幻觉 + MFAS ILP & Depth-LP 兜底
│       ├── atlas_packer.py         # MaxRects 4K KTX2/WebP + 2K R8 SDF + R2/本地上传
│       └── imagegen.py             # GPT ImageGen 修补与整版生成 + Redis 日限额
└── frontend/
    ├── src/api/schema.d.ts         # make gen-types 自动生成，严禁手改
    ├── src/store/useSceneStore.ts  # Zustand 状态（视图模式/选层/聚焦/静音/白边开关）
    ├── src/utils/sceneTransform.ts # 唯一坐标系换算点（2D左上原点 → Three.js中心Y-up）
    ├── src/utils/alphaPicker.ts    # 1/4分辨率 CPU Alpha 像素级穿透拾取
    ├── src/audio/soundManager.ts   # Howler.js 任天堂音效管理器（含冷却与解锁）
    ├── src/shaders/stickerShader.ts# 纸纹 + SDF等宽描边 + 模切白边 + 压暗褪色 + 泡棉投影
    └── src/components/             # DioramaCanvas / LayerSidebar / FocusCard / UploadWizard / SharePage
```

### 5.2 可直接落盘的 `AGENTS.md`（承重墙级硬约束）

```markdown
# AGENTS.md — PaperCraft Diorama Engineering Guardrails

## 1. Architecture & Type Contract
- Single source of truth: `backend/schemas/scene.py`. After ANY schema edit, ALWAYS run `make gen-types` to regenerate `frontend/src/api/schema.d.ts`. NEVER hand-write duplicate TypeScript API interfaces.
- NEVER build real 3D mesh reconstruction or server-side video streaming. All scenes are 2.5D layered paper-craft cutouts rendered in browser Three.js.
- Call DeepSeek API (`DEEPSEEK_MODEL`, default `deepseek-v41flash`) AT MOST ONCE per scene (plus 1 retry on JSON/ID error), strictly followed by `layer_validator.py` (with Exact Weighted MFAS ILP + Depth-Prior L1 LP fallback).

## 2. Backend Linux GPU & Storage Rules
- NEVER initialize PyTorch CUDA inside a `fork` subprocess. Use ARQ single-process async worker with `ModelRegistry` singleton preloading all weights once at startup under `torch.inference_mode()` and `torch.bfloat16`/`float16`.
- Default non-profit stack: `UVDoc`, `YOLO11-L/X + SAHI`, `SAM 2.1-L`, `BRIA RMBG-2.0`, `PyMatting`, `DINOv2`, `ALIKED + LightGlue`, `RoMa`, `Depth Anything V2 Large`. Support `LICENSE_MODE=commercial` swap (`RF-DETR-L`, `BiRefNet`, `Depth Anything V2 Small`).
- NEVER introduce `minio/minio` (archived) or `SuperPoint` (non-commercial weights). Use local disk/SeaweedFS for dev and Cloudflare R2 for static bundles.
- All GPT ImageGen endpoints MUST enforce Redis per-user daily quota (`IMAGEGEN_DAILY_QUOTA_PER_USER=5`, return HTTP 429 on exceed) before calling upstream API.

## 3. Frontend Three.js & Nintendo UX Rules
- Coordinate conversion ONLY inside `frontend/src/utils/sceneTransform.ts`. NEVER scatter `-y` flips across components.
- NEVER use `THREE.OutlinePass` for 2D layer highlighting. MUST use custom fragment shader reading 2K R8 SDF atlas with `fwidth(sdf)` for constant 2.5px screen-space outlines.
- NEVER use `cameraControls.fitToBox()` for click-focus. MUST compute bounding sphere distance along current view vector and call `controls.normalizeRotations().setLookAt(..., true)`.
- Always set `texture.colorSpace = THREE.SRGBColorSpace` for color atlases.
- `<Canvas>` MUST use `frameloop="demand"` and call `invalidate()` only during spring transitions, idle animations, or user interaction.
- Sticker click picking MUST check cached 1/4-res CPU Alpha bitmap (`alpha > 0.2`) sorted by `render_order` descending.
- Audio via `Howler.js`: unlock AudioContext on first user gesture, enforce 120ms cooldown on zoom SFX, provide global mute toggle.

## 4. Swarm Verification Loop
- Each agent edits ONLY files within its assigned module boundary.
- Backend CV/layering changes MUST pass `make test-cv`; frontend 3D changes MUST pass `make test-e2e` (Playwright 4-state screenshots + zero WebGL console errors).
```

---

## 6. Agent Swarm 1–2 天（24–48 小时）并行构建排期

通过 **契约先行（Contract-First）+ 严格文件边界隔离 + 4 Agent 并行开发**，将传统 6–8 周人月工期压缩至 **2 天（4 个 Wave）** 交付完整可玩平台。

### 执行总览与角色分工

| 波次与时间窗口 | 参与 Agent | 核心交付物与并行任务 | 目录/文件独占边界 | 退出门禁（Go / No-Go） |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 0：地基、契约与模型下载**<br>Day 1 · Hour 0–3 | **Lead Agent**<br>**Infra Agent** | 1. 初始化 Monorepo、`AGENTS.md`、`Makefile`、`docker-compose.yml`（Postgres 16 + Redis 7 + 静态服务）。<br>2. 落盘 `backend/schemas/scene.py` 并跑通 `make gen-types` 生成 `schema.d.ts` 与前端 Mock `SceneManifest`。<br>3. 编写并执行 `scripts/download_models.py` 并发拉取开源权重（UVDoc / YOLO11 / SAM 2.1-L / RMBG-2.0 / DINOv2 / ALIKED / LightGlue / RoMa / Depth Anything V2）至 `./weights/`。<br>4. 编写 `scripts/gen_synthetic_fixtures.py`，5 分钟生成 30 套带 BBox/Mask/4-DoF/层真值的合成造景入库 `fixtures/golden_scenes/`。 | 根目录、`scripts/`、`fixtures/`、`backend/schemas/`、`frontend/src/api/` | 1. `docker compose up -d` 健康启动；<br>2. `make gen-types` 零报错；<br>3. 全部开源模型权重下载完成且 `ModelRegistry` 显存加载验证通过（≤ 18 GB，无 OOM）；<br>4. 黄金测试集与前端 Mock 场景包就绪。 |
| **Wave 1A：质检、展平与精抠管线**<br>Day 1 · Hour 3–12（并行） | **CV-Cutout Agent** | 1. 实现 `qc.py`（EXIF/分辨率/LoG 防糊/HSV 反光/四边形 4 维质检）。<br>2. 实现 `model_registry.py`（单进程 FP16/BF16 单例加载，支持 `LICENSE_MODE` 切换）。<br>3. 实现 `cutout.py`（UVDoc 展平 → YOLO11+SAHI → SAM 2.1-L → RMBG-2.0 → PyMatting 去色溢 → 模切白边剥离）。 | `backend/workers/model_registry.py`<br>`backend/services/qc.py`<br>`backend/services/cutout.py` | 1. 合成测试集检测 Recall@0.5 ≥ 96%，抠图 mIoU ≥ 0.94；<br>2. 模糊/反光/缺角负样本拦截准确；<br>3. 单张 12MP 素材页处理 ≤ 4.0 秒（24 GB GPU）。 |
| **Wave 1B：跨图配准与硬证据提取**<br>Day 1 · Hour 3–12（并行） | **CV-Register Agent** | 1. 实现 `register.py`：DINOv2 粗检索 → ALIKED/LightGlue + `USAC_MAGSAC` 4-DoF 拟合 → RoMa 难例兜底 → 匈牙利全局指派 + 尺度中位数异常检测。<br>2. 集成 Depth Anything V2 提取 `depth_median`，计算重叠对 CIELAB/SSIM/边缘光度硬证据 $E(k\|\Omega_{ij})$ 与 $w_{ij}$，绘制 1536 px SoM 标注图。 | `backend/services/register.py` | 1. 合成中/高遮挡场景配准成功率 ≥ 90%，重复贴纸无冲突指派 ≥ 95%；<br>2. 中心重投影误差 ≤ 3.0 px，旋转误差 ≤ 1.5°；<br>3. 100 贴纸配准 + 证据提取总耗时 ≤ 3.0 秒。 |
| **Wave 1C：分层决策、图集打包与 API**<br>Day 1 · Hour 3–12（并行） | **Backend-Core Agent** | 1. 落盘 `layering_system.txt`，实现 `deepseek_layering.py`（单次调用 + 报错重试）。<br>2. 实现 `layer_validator.py`（Schema/ID 校验 + `conf >= 0.85` 防幻觉拓扑纠正 + Exact Weighted MFAS ILP & Depth-LP 兜底）。<br>3. 实现 `atlas_packer.py`（MaxRects 4K KTX2/WebP + 2K R8 SDF + R2/本地上传）与 `imagegen.py`（修补/整版生图 + Redis 日限额）。<br>4. 实现 `main.py`、`tasks.py`、`pipeline.py`（FastAPI + SSE 进度推送 + ARQ 单进程 Worker + Postgres JSONB 持久化与层序微调 PATCH 接口）。 | `backend/prompts/`<br>`backend/services/deepseek_layering.py`<br>`backend/services/layer_validator.py`<br>`backend/services/atlas_packer.py`<br>`backend/services/imagegen.py`<br>`backend/app/`<br>`backend/workers/tasks.py`<br>`backend/workers/pipeline.py` | 1. DeepSeek 调用 ≤ 3.5 秒且校验后 Schema/ID 合规率 100%；<br>2. 兜底 MFAS+LP 单场景 CPU 耗时 ≤ 50 ms，100% 破环，合成集成对遮挡准确率 ≥ 95%；<br>3. 100 贴纸打包体积 ≤ 6 MB；<br>4. ImageGen 超日限额准确返回 HTTP 429。 |
| **Wave 1D：Three.js 任天堂前端**<br>Day 1 · Hour 3–12（并行，基于 Mock 资产） | **Frontend-3D Agent** | 1. 实现 `sceneTransform.ts`、`useSceneStore.ts`、`alphaPicker.ts`（1/4 分辨率 CPU Alpha 拾取）。<br>2. 实现 `stickerShader.ts`（纸纹 + R8 SDF `fwidth` 2.5px 等宽描边 + 模切白边开关 + 非选中层压暗 + 泡棉投影）。<br>3. 实现 `soundManager.ts`（Howler.js 音频包 ≤ 400 KB、五声音阶、材质拟音、120 ms 滚轮冷却、静音）。<br>4. 实现 `DioramaCanvas`（2D 俯视 / Dolly-Zoom 错峰弹簧 3D 展开 / 2D SDF 选层高亮 / 保角 `setLookAt` 聚焦）、`LayerSidebar`、`FocusCard`（上移/下移一层）、`UploadWizard` 与免登录 `SharePage`。 | `frontend/src/**`（除 `schema.d.ts`） | 1. `make test-e2e`（Playwright 四态自动截图）全部通过且控制台零 WebGL 报错；<br>2. 50%–500% 缩放 SDF 描边等宽锐利无矩形框，3D 点击聚焦不甩平视角；<br>3. 桌面 60 FPS，100 贴纸纹理显存 ≤ 50 MB，Draw Call ≤ 20。 |
| **Wave 2：全链路联调与实拍校准**<br>Day 2 · Hour 12–20 | **Integration Agent**<br>**QA Agent** | 1. 串联上传 → 质检 → ARQ GPU 流水线 → DeepSeek 分层 → R2/本地静态包 → SSE 推送 → Three.js 渲染与层序回写全链路。<br>2. 用真实手机翻拍样本运行 `make test-cv`，微调 `qc.py` 的 LoG 模糊与 HSV 反光阈值、复核贴纸白边剥离与去色溢效果。<br>3. 联调免登录分享链接与公开素材库二次混搭入口。 | 跨模块集成测试与参数微调 | 1. 端到端全链路（上传完成至 3D 可交互）P95 耗时 ≤ 12 秒；<br>2. 实拍测试集重叠遮挡排序准确率 ≥ 93%，2D 复原拼贴 SSIM ≥ 0.88；<br>3. 匿名访客打开分享页 3 秒内可玩，服务端 GPU 占用 0%。 |
| **Wave 3：稳定性压测与交付封版**<br>Day 2 · Hour 20–32 | **Ops / QA Agent** | 1. 执行连续 30–50 组造景（含并发与断网重连）压测，监控 GPU 显存波动与临时文件自动清理。<br>2. 验证 CORS、R2 静态缓存头、音频防鬼畜与移动端真机/模拟视口帧率。<br>3. 输出部署说明与 `.env.example`（含 `DEEPSEEK_API_KEY`、`OPENAI_API_KEY`、`R2_*`、`LICENSE_MODE`）。 | `tests/`、`docker-compose.yml`、`.env.example`、`README.md` | 1. 连续压测后 GPU 显存波动 < 5%，零 CUDA OOM，任务成功率 ≥ 99%；<br>2. `make test-cv` 与 `make test-e2e` 全绿；<br>3. 新机器单条 `docker compose up` 可复现部署。 |

---

## 7. Swarm 启动命令与 P2 演进项（48 小时后按需开启）

### 7.1 标准 `Makefile` 验收命令（Wave 0 必须落地）
- `make download-models`：一键下载并校验全部开源视觉权重至 `./weights/`。
- `make gen-types`：从 FastAPI OpenAPI 规范生成 `frontend/src/api/schema.d.ts`。
- `make test-cv`：在 `fixtures/golden_scenes/` 上运行全后端管线并输出 Recall、重投影误差、成对遮挡准确率、Kendall's τ 与单场景耗时报告。
- `make test-e2e`：启动前端加载 Mock 场景包，运行 Playwright 自动化切换 4 种视觉状态、保存截图并断言零 WebGL 控制台错误。
- `make dev`：一键拉起 Postgres、Redis、FastAPI、ARQ GPU Worker 与 Vite 前端。

### 7.2 明确延后至 P2（严禁在 1–2 天首版中过度设计）
1. **模型微调**：首版全程零训练冷启动；上线收集 30–50 组真实 Bad Case（如连体贴纸拆碎或 8 mm 迷你件漏检）后，再花数小时算力微调 YOLO11-L / RF-DETR-L。
2. **Headless Blender 扩展**：独立 Docker 容器（`NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`），仅在需要“一键导出 4K 旋转短视频/光追海报”时按需接入。
3. **社区治理进阶**：大规模公开运营后再补齐作品审核队列、CDN 防盗链与多卡 Worker 水平扩容。
