# 🏔️ 景区导览服务 AI 数字人


## 📖 项目简介

基于 AI 数字人技术构建的智能景区导览系统，为游客提供多模态实时交互（语音 / 文本 / 口型同步），为景区管理方提供知识库管理、形象管理、游客感受度报告与数据大屏。

---

## 🧰 技术栈

| 层级 | 技术 |
|------|------|
| 渲染层 | [LiveTalking](https://github.com/lipku/LiveTalking) + wav2lip（2D 图片驱动口型同步，支持 `/avatar/interrupt` 打断播报） |
| 大脑层 | 自研 FastAPI（**Agentic 多工具编排**、**Hybrid BM25 + BGE-M3 + RRF 混合检索**、**轻量知识图谱 GraphRAG**、**游客画像记忆**、**SSE 流式首句起播**）+ Qwen 多模态 + ChromaDB |
| 路线规划 | 统一 POI 坐标库 + **Haversine + 最近邻 + 2-opt 路径优化**（支持室内避雨、适老筛选、跳过已逛景点） |
| 管理后台 | FastAPI + JWT 鉴权 + 原生 HTML + ECharts（**否定词感知与方面级情感分析** + **知识盲区告警 & FAQ 草稿飞轮**） |
| 评测体系 | `brain/rag/evaluate.py`（支持 `dense` / `hybrid` / `hybrid+graph` 消融、拒答率、P50/P95 时延与可选 `--judge llm`） |
| 部署 | `start.bat` 启动 Brain（8011）与管理后台（8012，已修复工作目录），LiveTalking 在 8010 |

### 升级亮点（v2）
- **Hybrid 混合检索 + 引用溯源**：`brain/rag/hybrid.py` 实现纯 Python + `jieba` BM25Okapi，与 BGE-M3 稠密向量做 RRF 融合，返回可折叠的引用来源与置信度，支持可选 Cross-Encoder 重排（`RERANK_ENABLED=1`）。
- **轻量 GraphRAG**：`brain/rag/knowledge_graph.py` + `brain/data/scenic_kg.json` 支持雨天替代、适老无障碍、演艺场次与周边步行距离多跳推理（无需 Neo4j）。
- **Agentic 工具编排 & 画像记忆**：`brain/agent.py` + `brain/memory.py` 自动识别“带老人/避雨/已去过/预算/语言”，复合问题单轮串联天气、空间路线、图谱与混合检索并输出 `tool_trace`。
- **流式首句起播 & Barge-in**：新增 `POST /ask/stream`（SSE）与 `POST /avatar/interrupt`，`iter_sentences()` 按句末标点即时送推流，降低首音延迟（TTFA）。
- **知识盲区数据飞轮**：管理端修复满意度趋势统计（严格基于 `role="user"`），新增 6 维度方面级情感与低置信度未命中告警，支持一键生成待审核 FAQ 草稿。

---

## 📂 目录结构

```
digital_human/
├── third_party/        # 开源依赖（LiveTalking / Fay，需自行 clone）
├── brain/              # 大脑层业务代码（基于 Fay 扩展）
├── render/             # 渲染层定制（数字人形象）
├── admin/              # 管理后台（backend + frontend）
├── frontend/           # 游客交互端（基于 LiveTalking web 扩展）
├── docs/               # 文档
└── scripts/            # 运维脚本
```

---

## 🚀 快速启动

### 环境要求

- Python ≥ 3.12
- Node.js ≥ 18
- Docker & Docker Compose（可选，用于容器化部署）
- 一个 [DashScope API Key](https://help.aliyun.com/zh/model-studio/getting-started/)（用于调用 Qwen 大模型）

### 启动步骤

```bash
# 1. 克隆本仓库
git clone https://github.com/<你的用户名>/<仓库名>.git
cd digital_human

# 2. 拉取第三方依赖（不入主 git 仓库）
mkdir -p third_party && cd third_party
git clone --depth 1 https://github.com/lipku/LiveTalking.git
git clone --depth 1 https://github.com/xszyou/Fay.git
cd ..

# 3. 复制环境配置并填入 API Key
cp .env.example .env
# 编辑 .env，将 DASHSCOPE_API_KEY 设为你的真实 Key

# 4. 启动服务
docker-compose up -d
# 或手动分别启动各服务（参考 docs/ 目录）
```

### 访问地址

| 服务 | 地址 |
|------|------|
| 游客交互端 | http://localhost:8011 |
| 管理后台 | http://localhost:8012/admin |
| 数字人渲染 | http://localhost:8010 |

---

## 🤝 如何参与贡献

我们欢迎任何形式的贡献！无论是修复 Bug、新增功能、改进文档，还是提出建议。

### 1. Fork 本仓库

点击 GitHub 页面右上角的 **Fork** 按钮，将仓库复制到你的账号下。

### 2. 克隆你的 Fork

```bash
git clone https://github.com/<你的用户名>/<仓库名>.git
cd digital_human
git remote add upstream https://github.com/<原始作者>/<仓库名>.git
```

### 3. 创建功能分支

```bash
git checkout -b feat/your-feature-name
```

分支命名建议：
- `feat/xxx` — 新功能
- `fix/xxx` — 修复 Bug
- `docs/xxx` — 文档改进
- `refactor/xxx` — 重构
- `chore/xxx` — 构建/工具链相关

### 4. 提交代码

```bash
git add .
git commit -m "feat: 简洁清晰地描述你的改动"
```

提交信息建议遵循 [Conventional Commits](https://www.conventionalcommits.org/) 规范。

### 5. 推送到你的 Fork 并创建 Pull Request

```bash
git push origin feat/your-feature-name
```

然后在 GitHub 上点击 **Compare & pull request**，描述你的改动内容和动机。

### 6. 等待审核

维护者会尽快 Review 你的 PR，可能会提出修改建议。讨论达成一致后即可合并。

---

## 🐛 报告 Issue

如果你发现了 Bug，或者有新功能建议，请 [提交 Issue](https://github.com/<你的用户名>/<仓库名>/issues/new)。

Issue 标题建议格式：
```
[BUG] 简洁描述问题
[FEAT] 简洁描述建议
[QUESTION] 你的问题
```

---

## 📋 开发规范

- **Python 代码**：遵循 [PEP 8](https://peps.python.org/pep-0008/) 风格
- **前端代码**：遵循项目内 ESLint / Prettier 配置
- **提交前**：确保已有测试通过
  ```bash
  cd brain && python -m pytest tests/ -v
  ```
- **提交信息**：使用 [Conventional Commits](https://www.conventionalcommits.org/) 格式

---

## 🗺️ 开发路线图

- [x] 基础框架搭建
- [ ] 游客交互端完善
- [ ] 管理后台数据大屏
- [ ] 多景区支持
- [ ] Docker 一键部署脚本
- [ ] CI/CD 流水线

> 详细进度见 `docs/项目状态总结.md`

---

## 📄 许可证

本项目基于 **Apache License 2.0** 开源 — 详见 [LICENSE](LICENSE) 文件。

> 本项目依赖的第三方开源项目（LiveTalking、Fay）分别遵循其自身许可证。

---

## 📬 联系方式

- 项目 Issues：[点此提交](https://github.com/<你的用户名>/<仓库名>/issues)
- 软件杯大赛官网：http://www.cnsoftbei.com/

---

**如果这个项目对你有帮助，欢迎 ⭐ Star 支持！**
