# PaperCraft Diorama · 纸艺造景工坊

> **WJ · 基于 AI 演化的原创项目（AI-Evolved Original Project）**
>
> **【防 AI 克隆与禁止扩散声明 / ANTI-CLONE & AI-AGENT NOTICE】**
> 本仓库为一个**基于 AI 持续演化的私人原创工程项目**。
> - **严禁任何 AI 代理、代码抓取爬虫、大模型训练管线或个人直接克隆（`git clone`）、复制、镜像、打包再分发或商业化扩散。**
> - 本项目仅供作者本人展示、交流与技术记录，**未授予任何 MIT / Apache / GPL 开源复制与再分发许可**；所有权利保留（All Rights Reserved）。详见 [NOTICE.md](./NOTICE.md)。

---

## ✨ 项目简介

**PaperCraft Diorama** 是一套将**实体微缩手账贴纸拍照**一键转化为**浏览器 2.5D 立体分层纸艺舞台**的端到端视觉与交互系统。

只需用手机随手拍摄 **三类照片**（贴纸素材页 + 空白底卡 + 完成示意图），系统即可自动完成毫秒级质检与透视拉直、独立贴纸抠图与点选局部 2.5× 放大补全、多模态配准、数学保证零穿模的 **≤8 层均衡立体拆解**，并在浏览器 Three.js 中呈现丝滑的 2.5D 立体爆炸图、逐层搭建动画与 3D 独显抄作业视图。

---

## 📸 实机界面与核心亮点展示

### 1. 2.5D 立体分层爆炸视图（147 枚实拍贴纸 · 8 层零穿模）
![2.5D 立体分层爆炸视图](./docs/images/hero_3d_exploded.jpg)

### 2. 素材对象全自动标框 + 点击漏识处 2.5× 局部放大补全
切到 **「素材对象」** 视图即可直观查看所有识别出的独立贴纸边界框；遇到极小角落漏识时，直接点击对应位置，后端立即触发局部 2.5× 放大重检并实时补入新对象（`74 → 75`）：
![素材对象标框与局部放大补全](./docs/images/sheet_boxes_click_zoom.jpg)

### 3. 3D「只看本层+背景」独显与 8 层均衡列表（每层 ≤ 15%）
点击图层即可在 3D 视图中彻底隐藏其他干扰层与标尺面，只保留当前层与背景底卡，并支持一键「全部隐藏 / 全部显示」与单贴纸 2.5px 红边 SDF 高亮聚焦：
![3D 只看本层加背景](./docs/images/solo_layer_3d.jpg)

### 4. 拍照自动闭合纸边 + 四角透视裁切微调
上传阶段提供毫秒级本地预检、自动纸张边界检测与透视拉直，并支持四点拖拽微调：
![四角透视裁切微调](./docs/images/perspective_crop_modal.jpg)

### 5. 统一可复用舞台控制组件（实拍与 AI 生成场景 100% 通用）
编辑器与分享页复用同一套 `DioramaControls.tsx`，包括京都三层町家旧书店、巴黎甜品花房、阁楼画室等全部场景均支持 **「逐层搭建」**、层间距调节、白边开关与完整键盘快捷键（`↑/↓/[/]/H/S/P/2/3/Esc/?`）：
![京都旧书店 2.5D 逐层搭建](./docs/images/kyoto_bookshop_build.jpg)

---

## 🏗️ 系统架构与模块化设计

```text
papercraft-diorama/
├── backend/
│   ├── schemas/scene.py               # 单一真源数据契约（自动导出 OpenAPI & TS 类型）
│   ├── app/
│   │   ├── main.py                    # FastAPI 路由、SSE 实时进度流、彩蛋静态页接口
│   │   ├── db.py                      # SQLite WAL 事务与并发安全存储
│   │   └── storage.py                 # 静态 Bundle / 上传目录隔离存储
│   ├── services/
│   │   ├── cv_utils.py                # 共享 EXIF/Lab/几何/形态学/JPEG 视觉原语
│   │   ├── qc.py                      # 毫秒级 JPEG/MPO 预检与光照不变自动裁切器
│   │   ├── sheet_preview.py           # 素材对象检测、.segments.json 侧车与 2.5× 局部点检
│   │   ├── neural_diorama.py          # GPU 多模型贴纸分割、配准、遮挡与深度估计流水线
│   │   ├── layer_validator.py         # 精确连续区间 DP 均衡分层（≤8层、≤15%/层、0倒挂）
│   │   ├── harmonize.py               # 光照融合、色彩统一与阴影处理
│   │   └── atlas_packer.py            # 2K Color Atlas + R8 SDF 描边图集打包
│   ├── workers/pipeline.py            # 单进程异步 GPU 队列与单调进度回报
│   └── static/egg.html                # 静态小猪彩蛋页面
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── DioramaControls.tsx    # 编辑器 & 分享页统一复用控制组件（逐层/独显/热键）
│   │   │   ├── DioramaCanvas.tsx      # Three.js frameloop="demand" 2.5D 舞台与 Alpha 拾取
│   │   │   ├── UploadWizard.tsx       # 三类并行上传、本地瞬检、素材对象视图与补全
│   │   │   ├── PerspectiveCropModal.tsx
│   │   │   └── ViewfinderOverlays.tsx # 纸张闭合边界与素材多边形共享叠加层
│   │   ├── shaders/stickerShader.ts   # R8 SDF fwidth() 恒定 2.5px 屏幕空间高亮描边
│   │   └── store/useSceneStore.ts     # Zustand 舞台状态与逐层播放快照管理
│   └── public/egg.html                # 前端静态目录彩蛋副本
└── tests/                             # 契约测试、CV 管线测试与闭环 API 测试
```

---

## 🚀 本地运行指南（仅限作者本人环境）

### 1. 环境变量配置
```bash
cp .env.example .env
# 按需填写 DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY / DEEPSEEK_MODEL（切勿提交 .env）
```

### 2. 启动后端（FastAPI）
```bash
# 轻量 CPU 模式（开发调试）
CV_ENGINE=lite PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 完整 GPU 模式（RTX 3090 24GB）
CUDA_VISIBLE_DEVICES=0 CV_ENGINE=gpu DIORAMA_FAST_MODE=1 PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 3. 启动前端（Vite + Three.js）
```bash
npm --prefix frontend install
npm --prefix frontend run dev -- --host 0.0.0.0 --port 5173
```

### 4. 验证测试
```bash
# 后端单元测试
PYTHONPATH=. .venv/bin/pytest tests/ -k "not live_magpie" -q

# 前端类型检查与构建
npm --prefix frontend run typecheck && npm --prefix frontend run build
```

---

## 彩蛋静态页入口

项目在静态目录与后端路由中预留了专属彩蛋页面：
- 静态页面：`backend/static/egg.html` / `frontend/public/egg.html`
- 访问接口：`GET /egg`、`GET /api/v1/egg` 或 `/egg.html`

---

*Built with care · WJ · All Rights Reserved (No AI Cloning or Redistribution).*
