# GitHub 发布改进清单（pixel-permute / ppm）

> 目标：把当前本地工程整理成一个**打开仓库 30 秒内能看懂、clone 后能复现、体积可控、无版权/隐私隐患**的 GitHub 项目。
> 本清单基于对 `E:\Obamfy_review` 的实测体检（436 个文件，合计 39.37 MB；尚无 `.git`）。
> 本轮只新增本文档，**未修改任何代码、配置与数据**。

---

## 0. 现状体检（实测）

| 项目 | 现状 | 结论 |
|---|---|---|
| Git 仓库 | 无 `.git` | 需要初始化并按里程碑提交 |
| 仓库体积 | 39.37 MB；`out/` 24.17 MB（已被 ignore）、`experiments/results/` 10.41 MB、`report/figs/` 1.55 MB、`assets/` 2.27 MB、`src+tests` 0.78 MB | `out/` 不入库即可降到 ~12 MB，再瘦身可到 ~3 MB |
| 许可证 | README 写“以 MIT 许可发布”，但**没有 `LICENSE` 文件** | 必须补，否则默认保留所有权利，他人不能合法使用 |
| 密钥 / 本机路径 | 扫描全部 `.py/.md/.toml/.txt/.json/.csv`：无密钥、无 `C:\Users\...` 绝对路径硬编码 | 安全，可直接公开 |
| README 动图 | 第 6 行 `![飞行动画](out/anim/fly.gif)`，而 `out/` 在 `.gitignore` 中 | **GitHub 上会显示裂图** |
| README 数字 | 第 81 行写 “0.08 s → 4.67 s（×59.7）”，最终 `runs.csv` / `summary.md` 是 **0.088 s → 6.071 s（×68.9）** | 旧数据，需同步 |
| 缓存与临时物 | `__pycache__/`（含 numba `.nbc/.nbi`）、`.pytest_cache/`、`src/ppm.egg-info/`、`.screenshots/.tmp`、`out/` | 均不应入库（大部分已 ignore，需清理 + 补规则） |
| 测试 | `tests/` 9 个文件、58 个 `test_*` 函数 | 完整，适合配 CI |
| 示例素材 | `assets/target.jpg` 4000×3000、2.22 MB；`assets/source.jpg` 45 KB | 演示用不到 4000 px，需压缩；且需标注来源/许可 |
| 根目录文档 | 6 份中文开发文档（Day1–Day6，共约 137 KB）+ `AGENTS.md` + `REPRODUCE.md` | 根目录偏挤，建议归档到 `docs/dev/` |
| 个人向文档 | `docs/DEFENSE_QA.md`（答辩问答）、`docs/REPORT_OUTLINE.md`（论文大纲） | 公开仓库建议改名或移出 |
| 社区/工程文件 | 无 `LICENSE`、无 `.github/workflows/`、无 `.gitattributes`、`pyproject.toml` 缺 `readme/license/authors/urls`，CLI 无 console script | 需补 |

---

## 1. P0 — 发布前必须处理（阻断项）

### 1.1 补 `LICENSE`

- 在根目录新建 `LICENSE`，正文用 MIT 标准文本，版权行写 `Copyright (c) 2026 <你的名字或 GitHub ID>`。
- 注意与上游的关系：本项目复现 [Spu7Nix/obamify](https://github.com/Spu7Nix/obamify)（MIT）。README 已有致谢，建议在 `LICENSE` 末尾或 README “许可与致谢”里加一句：算法思路来自 obamify（MIT），代码为独立实现。
- `pyproject.toml` 同步加：

```toml
license = { text = "MIT" }
```

### 1.2 修 README 的失效图片与旧数字

| 位置 | 问题 | 改法 |
|---|---|---|
| 第 6 行 | `out/anim/fly.gif` 被 `.gitignore` 忽略，GitHub 裂图 | 把压缩后的演示动图放到 `docs/images/demo_fly.gif`（≤3 MB），README 改引用新路径；原 `out/` 继续 ignore |
| 第 81 行 | `0.08 s → 4.67 s（耗时 ×59.7）` | 改为 `0.09 s → 6.07 s（n×16、耗时 ×68.9）`，与 `summary.md` 第 4 节一致 |
| 第 76–84 行 | 只有数字表，没有图 | 插入 `report/figs/fig1_pipeline.png` 和 `fig4_curves.png`（见 §3.1 的 README 结构） |
| 全文 | “合格线 0.80 / 0.45”在 `summary.md` 开头仍出现，但默认参数实测 low_align 0.7836、high_retain 0.0417，两条都没过 | 在 README“已知限制”和 `summary.md` 开头注明：这两条是 Day-2 阶段参考线，Day-6 已改为相对指标（`mean_disp_norm < 0.25` 保留为硬指标） |

### 1.3 扩充 `.gitignore`

现有只有 5 条（`.venv/ __pycache__/ *.egg-info/ .pytest_cache/ out/`），建议替换为：

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
venv/
build/
dist/
.pytest_cache/
.mypy_cache/
.ruff_cache/

# numba 缓存（一般已在 __pycache__ 内，兜底）
*.nbc
*.nbi

# 运行时产物 / 编辑器 / 系统
out/
.screenshots/
.vscode/
.idea/
.DS_Store
Thumbs.db
*.log

# 实验每次运行的中间产物（保留汇总表与汇总 md，可选；见 §1.5）
experiments/results/*/*/
```

> 最后一条是“轻量入库”方案。若想完整保留 52 次运行的原始文件（10.4 MB），删掉这一条即可，两种都可行。

### 1.4 瘦身素材与演示资源

| 文件 | 现状 | 建议 |
|---|---|---|
| `assets/target.jpg` | 4000×3000，2.22 MB | 长边压到 1024（约 150–250 KB，JPEG q≈85），算法入口本来就会缩放到 `side`，画质不受影响 |
| `assets/source.jpg` | 45 KB | 保持 |
| 演示动图 | `out/anim/fly.gif` 5.23 MB、`process.gif` 6.23 MB | 复制一份到 `docs/images/` 并压缩：480–640 px 宽、约 15 fps、GIF 256 色，目标每个 ≤2–3 MB；GitHub 建议单文件 ≤10 MB、README 首屏加载快 |
| GUI 截图 | `out/gui_window.png` 0.36 MB | 复制到 `docs/images/gui.png`，README 里展示 |
| `report/figs/*.png` | 1.55 MB，4 张 | 直接入库，README 引用 |
| `experiments/results/` | 316 个文件 10.41 MB（`.png` 7.2 + `.npy` 3.1 + 其余 0.07） | **推荐**只保留 `runs.csv`、`summary.md`、`eval_gap/gap.csv` 以及 1–2 个代表性 run 的 `contact.png`；`.npy` 和每 run 的 `result.png` 可由 `run_all.py` 重新生成（`contact.png` 里已含 result 面板，重复） |

### 1.5 图片版权与来源（重要）

- `assets/target.jpg` 是人像、`assets/source.jpg` 是航拍图。发布到公开仓库前确认两张图的来源与许可：
  - 若来自 obamify 仓库或网络，补充 `assets/CREDITS.md` 写明“原图 URL + 作者 + 许可”；
  - 若无法确认许可，**换成你自己拍的图或 CC0 / Unsplash / Pexels 等明确可商用的图**（注意保留出处页链接），再重跑一次 `run_all.py` 让 `summary.md` 与结果图上的人像一致（或说明结果基于旧素材，不建议）。
- 同理，README 里引用的 fig1–fig4 都包含这张人像，换图后需重新运行 `make_report_figs.py`。

### 1.6 清理工作区再初始化 Git

```powershell
cd E:\Obamfy_review
Remove-Item -Recurse -Force .pytest_cache, .screenshots, src\ppm.egg-info -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
git init -b main
git add -A
git status            # 确认 out/、缓存、egg-info 没被加入
```

确认暂存文件列表后再提交；建议按阶段拆 3–6 个 commit（如 chore: scaffold / feat: mapping / feat: weights / feat: numba+anim / feat: gui / feat: metrics+experiments / docs+ci），并打 tag `v1.0.0`。

---

## 2. P1 — 强烈建议（决定仓库“像不像一个正式项目”）

### 2.1 `pyproject.toml` 补全

```toml
[project]
name = "ppm"
version = "1.0.0"
description = "Pixel-permute: rearrange pixels of any source image to look like a target image, with CLI, GIF playback and a desktop GUI"
readme = "README.md"
license = { text = "MIT" }
requires-python = ">=3.11"
authors = [{ name = "<你的名字>", email = "<可选>" }]
keywords = ["pixel-sorting", "obamify", "image-processing", "2-opt", "numba", "simulated-annealing"]
classifiers = [
  "License :: OSI Approved :: MIT License",
  "Programming Language :: Python :: 3",
  "Topic :: Multimedia :: Graphics",
]
dependencies = ["numpy>=1.26", "pillow>=10.0"]

[project.optional-dependencies]
fast = ["numba>=0.59"]
gui  = ["PySide6>=6.6"]
eval = ["scipy>=1.11", "matplotlib>=3.8"]
dev  = ["pytest>=8"]

[project.scripts]
ppm      = "ppm.cli:main"
ppm-gui  = "ppm.gui.app:main"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

说明：新增 `ppm = "ppm.cli:main"` 后，README 的 `python -m ppm.cli ...` 可同时写成 `ppm ...`；`cli.main` 已返回 int 且文件尾部有 `raise SystemExit(main())`，可直接作为入口。

### 2.2 加 CI（`.github/workflows/ci.yml`）

作用：README 顶部挂状态徽章，评审者一眼看到“测试是绿的”，每次 push 自动跑 58 个测试。

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.11", "3.13"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - name: System libs for offscreen Qt
        run: sudo apt-get update && sudo apt-get install -y libegl1 libgl1 libxkbcommon0 libdbus-1-3
      - run: pip install -e ".[fast,gui,eval,dev]"
      - run: python -m pytest tests/ -q
        env:
          QT_QPA_PLATFORM: offscreen
```

注意：本机实测环境是 Python 3.13.12；`numba>=0.59` / `PySide6>=6.6` 在 3.13 上可装可跑。CI 不需要 `constraints.txt`（那是本机快照，装到 ubuntu 可能因为平台差异失败）。

### 2.3 加 `.gitattributes`

Windows 下文件是 CRLF，Linux/macOS 评审者 clone 后可能整文件 diff 或脚本告警。

```gitattributes
* text=auto eol=lf
*.png binary
*.jpg binary
*.gif binary
*.npy binary
*.nbc binary
*.nbi binary
```

### 2.4 整理根目录与文档命名

建议的目标结构：

```
Obamfy_review/
├─ README.md              # 门面（见 §3.1）
├─ LICENSE                # 新增
├─ .gitignore .gitattributes
├─ .github/workflows/ci.yml
├─ pyproject.toml requirements.txt constraints.txt REPRODUCE.md
├─ assets/                # source/target 压缩版 + CREDITS.md
├─ docs/
│  ├─ images/             # demo_fly.gif demo_process.gif gui.png
│  ├─ FAQ.md              # 由 DEFENSE_QA.md 改名（去“答辩”字样）
│  ├─ DESIGN.md           # 由 REPORT_OUTLINE.md 改名（去“论文”字样）
│  └─ dev/                # 6 份 Day 开发文档 + AGENTS.md（归档用）
├─ report/figs/           # 4 张报告图
├─ experiments/           # 脚本 + results/{runs.csv,summary.md,eval_gap/gap.csv}
├─ src/ppm/  tests/
```

- 根目录 6 份中文开发文档是“怎么一步步做出来的”过程记录，有展示价值但放根目录太挤：整体移到 `docs/dev/`，文件名可保留中文或改为 `Day1.md`…`Day6.md`；README 里加一行“开发过程记录：`docs/dev/`”。
- `AGENTS.md` 是给 AI 编码助手的约束文件，公开仓库里可以保留在根目录（不少项目这么做），也可以一起放进 `docs/dev/` 并在 README 注释一句。它不含敏感信息。
- `DEFENSE_QA.md` / `REPORT_OUTLINE.md` 带明显的个人毕业设计色彩，面向 GitHub 读者改成 `FAQ.md` / `DESIGN.md` 更自然（内容本身很好，是加分项）。
- 注意：改名/移动后检查 README、REPRODUCE、AGENTS.md 里的交叉引用是否需要同步。

### 2.5 `REPRODUCE.md` 小修

- 第 3 行 `python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate`：`&&` 在 PowerShell 5.1 不可用，建议拆成两行分别给 bash 和 PowerShell。
- `constraints.txt` 注释里写“本机是 conda 环境”，与 `REPRODUCE.md` 的 venv 流程略有出入，改成中性表述即可。
- 补一句预期耗时与结果：`pytest` 约多久、`run_all.py` 约 40 s，便于复核者判断没卡死。

---

## 3. 面向 GitHub 读者的展示优化

### 3.1 README 推荐结构（修改点）

| 区块 | 建议内容 |
|---|---|
| 顶部 | 标题 `pixel-permute (ppm)` + 一句话中英文定位；3 个徽章：CI、Python ≥3.11、License MIT |
| 首屏 | `docs/images/demo_fly.gif`（压缩版）或 `fig1_pipeline.png` 四联图，第一眼看到效果 |
| English TL;DR | 3–5 行英文（What it is / How it works / Quick start），方便非中文读者和搜索引擎收录 |
| 效果 & 原理 | 引用 `report/figs/fig1_pipeline.png`：原图 → 排序映射 → 2-opt → 加权结果；三句话算法保持 |
| 安装 | `pip install -e .` / `".[gui]"` / `".[fast]"` / `".[eval]"`，一句说明 `numba` 可选、无 numba 自动退回纯 Python 且结果逐位一致 |
| 快速开始 | CLI 一条、GUI 一条、脚本入口可选写 `ppm` 命令 |
| 实验结果 | 表保留，改为与 `summary.md` 一致的 5 行；下面嵌 `fig4_curves.png`；提醒“旧合格线已废弃”（见 §1.2） |
| 已知限制 | 保留现有 6 条，补一条 low_align 0.80 参考线的说明 |
| 复现 | 指向 `REPRODUCE.md`，给出 3 条命令（pytest / run_all / make_report_figs） |
| 文档索引 | `docs/dev/`（开发过程）、`docs/FAQ.md`、`docs/DESIGN.md`、`experiments/results/summary.md` |
| 许可与致谢 | 保留 + 链接 `LICENSE` 文件 + 图片素材出处 `assets/CREDITS.md` |

### 3.2 GitHub 仓库设置

- **Description**：`Pixel-sorting (obamify-style): rearrange pixels of any image to look like a target image — CLI, GIF playback, PySide6 GUI, 52-run experiment suite.`
- **Topics**：`pixel-sorting`、`obamify`、`image-processing`、`python`、`numpy`、`numba`、`pyside6`、`2-opt`、`scientific-computing`
- **Social preview**：上传 `report/figs/fig1_pipeline.png` 或 `out/gui_window.png` 的副本
- **Release**：建 `v1.0.0`，release notes 摘要 6 天里程碑的数字（gap 1.8–2.7%、128 端到端 0.72 s、58 tests），附件可选挂原始分辨率的两个 GIF
- **不要提交**：`out/`、缓存、`.egg-info`、`.screenshots`；若后续重跑 `run_all.py`，只提交 `runs.csv`/`summary.md`/`gap.csv`

### 3.3 体积预算（改完后的预期）

| 部分 | 体积 |
|---|---|
| `src + tests + experiments 脚本 + docs/dev` | ≈ 0.9 MB |
| `assets/`（压缩后） | ≈ 0.2–0.3 MB |
| `report/figs/` | 1.55 MB |
| `docs/images/`（demo GIF ×2 + GUI 截图） | ≈ 3–6 MB |
| `experiments/results`（轻量方案） | ≈ 0.05 MB（全量方案 10.4 MB） |
| **合计** | **≈ 6–9 MB（全量 ≈ 16 MB）**，clone 秒级 |

---

## 4. P2 — 可选加分项（有时间再做）

1. **英文 README**：`README.en.md` 完整英文版，顶部互相链接；或保持单文件但提供英文 TL;DR（§3.1 已建议）。
2. **CHANGELOG.md**：把 Day-1…Day-6 压缩成 6 条版本记录，和 git tag 对应。
3. **代码风格**：可选加 `ruff`（`pip install ruff && ruff check src tests`），但会引出大量格式改动，个人项目可不做；至少确保没有未使用的 import。
4. **打包验证**：`pip install build && python -m build`，确认 wheel 包含 `src/ppm`、`ppm.gui`，不含 `tests`/`out`（若加 `MANIFEST.in`/`[tool.setuptools.packages.find]` 更好）。
5. **演示动图放到 `docs/images/` 而不是 `out/`**，并在 README 用 `<img>` 控制宽度（如 `width="640"`），避免首屏过大。
6. **GitHub Pages / 在线演示**：本项目纯本地，不必强做；README + GIF 已足够。
7. **Issue 模板 / CONTRIBUTING**：个人项目可不加；如果希望别人提 bug，加一个简单 `.github/ISSUE_TEMPLATE/bug_report.md` 即可。

---

## 5. 发布前自检清单

- [ ] 根目录有 `LICENSE`（MIT），README、pyproject 三处许可一致
- [ ] `git status` 里没有 `out/`、`__pycache__/`、`.pytest_cache/`、`*.egg-info`、`.screenshots/`
- [ ] README 里所有图片路径在仓库内真实存在（无 `out/...` 引用）
- [ ] README 数字与 `experiments/results/summary.md`、`runs.csv` 一致（尤其 side 64→256 耗时 0.09→6.07 s，×68.9）
- [ ] `assets/target.jpg` 已压缩；`assets/CREDITS.md` 写明 source/target 来源与许可；fig1–fig4 与素材一致
- [ ] `pyproject.toml` 可 `pip install -e ".[fast,gui,eval]"`，`ppm` 与 `ppm-gui` 两个入口可启动
- [ ] 干净环境执行 `QT_QPA_PLATFORM=offscreen python -m pytest tests/ -q` 全绿（58 项）
- [ ] CI 工作流在 GitHub Actions 上首次运行通过
- [ ] 仓库体积 < 10 MB（轻量方案）；单个文件 < 10 MB，无 >50 MB 文件
- [ ] GitHub About：Description、Topics、Social preview 已填
- [ ] 打完 tag `v1.0.0` 并发布 Release

---

## 6. 一句话总结

**必做 6 件**：补 `LICENSE`、修 README 裂图与旧数字、扩 `.gitignore`、压素材/动图并写素材来源、清缓存后 `git init`、补 `pyproject` 元数据与 CLI 入口；**强烈建议**：加 CI + `.gitattributes` + 根目录文档归档到 `docs/dev/`；**可选**：英文 README、CHANGELOG、ruff。
按此整理后，仓库从 39 MB 降到 6–9 MB，README 首屏能看到效果动图与四联对比图，测试状态有 CI 徽章背书，版权与来源清楚，可以直接作为个人项目链接发给别人或写进简历。