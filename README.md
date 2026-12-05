# PaperCraft Diorama · 纸艺造景工坊

> **WJ · 基于 AI 演化的原创小项目（AI-Evolved Original Project）**
>
> **💬 使用说明（非商业随便玩）**
> 这是我结合 AI 一步步打磨出来的原创工程项目。**只要不是拿去做商业用途**（比如商业售卖、接入付费产品、商业打包分发等），**非常欢迎大家自己拉下来跑一跑、拆开看看源码、拿去个人学习或研究折腾**！如果参考了里面的设计或代码，顺手留个原作者署名（WJ）就好啦。详见 [NOTICE.md](./NOTICE.md)。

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
├── install.sh                         # 一键环境安装与自检脚本（自动识别 CPU lite / CUDA GPU）
├── requirements.txt                   # 后端核心与纯 CPU (lite) 视觉算法依赖
├── requirements-gpu.txt               # CUDA GPU 深度视觉模型扩展依赖
├── backend/
│   ├── schemas/scene.py               # 单一真源数据契约（自动导出 OpenAPI & TS 类型）
│   ├── app/
│   │   ├── main.py                    # FastAPI 路由与 SSE 实时进度流
│   │   ├── db.py                      # SQLite WAL 事务与并发安全存储
│   │   └── storage.py                 # 静态 Bundle / 上传目录隔离存储
│   ├── services/
│   │   ├── cv_utils.py                # 共享 EXIF/Lab/几何/形态学/JPEG 视觉原语
│   │   ├── qc.py                      # 毫秒级 JPEG/MPO 预检与光照不变自动裁切器
│   │   ├── sheet_preview.py           # 素材对象检测、.segments.json 侧车与 2.5× 局部点检
│   │   ├── diorama/                   # 模块化 2.5D 深度视觉管线子包
│   │   │   ├── common.py              # 共享常量、指标数据结构与种子点 NMS
│   │   │   ├── models.py              # BiRefNet / ALIKED+LightGlue / DINOv2 / Depth 封装
│   │   │   ├── sheet_cutout.py        # 底卡分离、反光修复、纸张拉直与独立贴纸抠图
│   │   │   ├── inverse_diff.py        # 网格差分对齐、残差连通域与 DINOv2+Lab 逆向检索
│   │   │   ├── compositing.py         # Alpha 缓冲区合成、位姿精修、遮挡判定与色彩融合
│   │   │   ├── assembly.py            # 在线画布装配、准入门控与多阶段补全策略
│   │   │   └── orchestrator.py        # 端到端神经视觉造景主流水线编排
│   │   ├── neural_diorama.py          # 向后兼容视觉流水线门面导出层
│   │   ├── layer_validator.py         # 精确连续区间 DP 均衡分层（≤8层、≤15%/层、0倒挂）
│   │   ├── harmonize.py               # 光照融合、色彩统一与阴影处理
│   │   └── atlas_packer.py            # 2K Color Atlas + R8 SDF 描边图集打包
│   └── workers/pipeline.py            # 单进程异步任务队列与单调进度回报
├── frontend/
│   └── src/
│       ├── components/
│       │   ├── DioramaControls.tsx    # 编辑器 & 分享页统一复用控制组件（逐层/独显/热键）
│       │   ├── DioramaCanvas.tsx      # Three.js frameloop="demand" 2.5D 舞台与 Alpha 拾取
│       │   ├── UploadWizard.tsx       # 三类并行上传、本地瞬检、素材对象视图与补全
│       │   ├── PerspectiveCropModal.tsx
│       │   └── ViewfinderOverlays.tsx # 纸张闭合边界与素材多边形共享叠加层
│       ├── shaders/stickerShader.ts   # R8 SDF fwidth() 恒定 2.5px 屏幕空间高亮描边
│       └── store/useSceneStore.ts     # Zustand 舞台状态与逐层播放快照管理
└── tests/                             # 契约测试、CV 管线测试与闭环 API 测试
```

---

## 🚀 本地快速安装与运行指南

### 1. 一键安装环境（推荐）
无需手动折腾虚拟环境和前端包，克隆后直接运行根目录安装脚本即可（会自动识别是否有 NVIDIA GPU：无显卡默认配置零模型权重的 `CV_ENGINE=lite` 轻量模式，开箱即跑）：

```bash
# 自动检测硬件并安装前后端依赖 + 生成默认 .env + 执行快速自检
bash install.sh      # 或运行 make install

# 常用可选参数：
# bash install.sh --cpu              # 强制安装轻量 CPU (lite) 模式（无需显卡与大模型权重）
# bash install.sh --gpu              # 强制安装完整 CUDA GPU 模式依赖
# bash install.sh --download-models  # 同时自动拉取 BiRefNet / DINOv2 / Depth 等开源权重 (~2-3 GB)
# bash install.sh --start            # 安装自检完成后直接启动前后端服务
```

> **关于可选 API 说明**：`DEEPSEEK_API_KEY` 与 `IMAGEGEN_API_KEY` 均为**可选项**。未填写时，系统会自动回退到本地几何启发式分层与模板排版，不影响核心上传、抠图与 2.5D 舞台体验；如需体验大模型辅助分层，可在 `.env` 中按需填入（切勿提交 `.env`）。

### 2. 启动开发服务
```bash
# 一键同时启动 FastAPI 后端 (:8000) 与 Vite 前端 (:5173)
make dev
```

也可以前后端分开启动调试：
```bash
# 后端：轻量 CPU 模式
CV_ENGINE=lite PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 后端：完整 GPU 模式（如 RTX 3090 24GB，需先运行 make download-models）
CUDA_VISIBLE_DEVICES=0 CV_ENGINE=gpu DIORAMA_FAST_MODE=1 PYTHONPATH=. .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# 前端：Vite + Three.js
npm --prefix frontend run dev -- --host 0.0.0.0 --port 5173
```

### 3. 运行测试与类型校验
```bash
# 后端单元测试
make test

# 导出最新 OpenAPI 契约并执行前端 TypeScript 类型检查与构建
make gen-types && npm --prefix frontend run build
```

---

*Built with care · WJ · 欢迎个人学习与技术交流，未经授权请勿用于商业用途。*
