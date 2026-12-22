# 像素重排 · Day-1 MVP 开发文档

> 目标读者：Trae / Cursor 等 AI IDE 的 Builder 模式，以及写代码的人。
> 用法：把本文件放在项目根目录（或 `docs/mvp-day1.md`），并在根目录同时放一份精简的 `AGENTS.md` 硬约束（见第 11 节），Builder 会自动遵守。
> 语言栈假设：**Python**。若改用 TypeScript + Canvas，第 6 节的算法规范与第 9 节的验收标准可原样迁移，只需替换第 5 节的函数实现体。

---

## 1. 背景与目标

复现 Spu7Nix 的 **obamify**（MIT 协议）：把「源图」（提供颜色）的像素重新排列，使其结构变成「目标图」的样子，输出一张结构像目标、颜色像源图的图片。

算法本质：给定两张 N×N 图，求一个**完美匹配（置换）**，最小化

```
cost(i, j) = w_i * [(R_i - R_j)^2 + (G_i - G_j)^2 + (B_i - B_j)^2]
           + (p * [(x_i - x_j)^2 + (y_i - y_j)^2])^2
```

- `i`：目标图格子序号（决定"这个位置该长什么样"）
- `j`：源图像素序号（决定"拿谁的颜色来填"）
- `w_i`：目标图重要性掩码（Day-1 全为 255，Day-3 换成自动生成）
- `p`：`proximity_importance`，原作默认 13

**Day-1 不做最优解**，只做最便宜的近似：按亮度排序后逐位配对（rank-based mapping）。它能在几毫秒内跑完，用来验证整条链路的工程骨架是否正确。

---

## 2. Day-1 范围

### 必做（验收即通过）
1. CLI 入口，读两张图，居中裁正方形，缩放到 `N×N`。
2. 亮度排序映射，输出结果 PNG。
3. 同时输出一张三联对比图（源 / 目标 / 结果），便于肉眼自检。
4. 通过第 9 节的全部不变量测试。

### 明确不做（不要写进代码，也不要"顺手加上"）
- ❌ 匈牙利算法（Kuhn–Munkres）
- ❌ 交换退火 / 遗传优化
- ❌ GUI（PySide6 / pygame / tkinter 都不要）
- ❌ 视频、GIF、逐帧动画
- ❌ 任何形式的 N×N×N×N 代价矩阵（128×128 时要 2 GB）
- ❌ 单元测试以外的测试框架、CI、覆盖率
- ❌ 新增第三方依赖（除第 3 节列出的）

### 可选（做完必做项、且有余力才做，不阻塞验收）
- `--frames DIR`：按 t ∈ [0,1] 生成 8~12 张中间帧（像素从原位置线性插值到目标位置），用来看"过程"的雏形。

---

## 3. 技术栈与依赖

| 项 | 选择 | 说明 |
|---|---|---|
| Python | 3.11+ | 不要用 3.9 以下的写法 |
| numpy | ≥1.26 | 唯一必需的计算库 |
| Pillow | ≥10.0 | 读图、缩放、保存 |
| tqdm | 可选 | 只在需要时用，CLI 无进度条也能跑 |

禁止引入：opencv、scipy、scikit-image、numba、torch（Day-3 才考虑 numba）。

安装：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install numpy pillow
```

---

## 4. 目录结构

```
pixel-permute/
├─ AGENTS.md                 # 给 AI IDE 的硬约束（第 11 节）
├─ README.md                 # 一句话 + 一条能跑通的命令
├─ pyproject.toml            # 可选；无则用 requirements.txt
├─ requirements.txt
├─ src/ppm/
│  ├─ __init__.py
│  ├─ io.py         # 读图、裁切、缩放、保存、拼对比图
│  ├─ color.py      # 亮度、RGB 差平方
│  ├─ mapping.py    # 排序映射（Day-1 唯一算法）
│  ├─ render.py     # 置换回填、中间帧（可选）
│  └─ cli.py        # argparse 入口
├─ tests/
│  └─ test_mapping.py
├─ assets/
│  ├─ source.jpg    # 自备
│  └─ target.jpg    # 自备（建议人脸，眼睛大致同高度）
└─ out/             # 运行产物，加进 .gitignore
```

包名统一 `ppm`（pixel permute），不要叫 `obamify`（避免和原作混淆，也避免后续改目标图时名字失真）。

---

## 5. 接口契约（先定签名，再写实现）

所有图像统一为 **`np.ndarray, shape=(N, N, 3), dtype=uint8`**，RGB 顺序。整条链路上不允许出现 PIL Image 与 ndarray 混用的情况：`io.py` 负责边界转换，其余模块只认 ndarray。

```python
# src/ppm/io.py
def load_rgb(path: str) -> np.ndarray: ...
    # 返回 (H, W, 3) uint8，忽略 EXIF 方向（Day-1 不处理旋转），alpha 丢弃

def crop_square(img: np.ndarray, x: float = 0.0, y: float = 0.0, scale: float = 1.0) -> np.ndarray:
    # x/y ∈ [-1, 1]：-1 全左/上，0 居中，1 全右/下；scale ≥ 1：>1 为放大裁切
    # 语义对齐原作 CropScale：先按 min(H, W)/scale 取边长，再按归一化偏移取左上角
    # 返回 (S, S, 3)

def resize(img: np.ndarray, side: int) -> np.ndarray:
    # PIL LANCZOS，返回 (side, side, 3) uint8

def save_rgb(img: np.ndarray, path: str) -> None: ...

def make_contact_sheet(source: np.ndarray, target: np.ndarray, result: np.ndarray, path: str) -> None:
    # 横向拼三张，每张之间留 8px 白边，顶部无文字（Pillow 画字要额外字体依赖，Day-1 不做）

# src/ppm/color.py
def luminance(img: np.ndarray) -> np.ndarray:
    # (H, W, 3) uint8 → (H, W) float64
    # 口径固定为 Rec.601：0.299R + 0.587G + 0.114B
    # 不要用 (R+G+B)/3 —— 与文档口径不一致会导致排序结果不可复核

# src/ppm/mapping.py
def rank_assignment(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    # 返回 assignment: (N*N,) int32
    # 语义：assignment[t] = s 表示"目标格子 t 取源图像素 s 的颜色"
    # 必须满足：assignment 是 0..N*N-1 的一个置换（无重复、无缺失）

def apply_assignment(source: np.ndarray, assignment: np.ndarray) -> np.ndarray:
    # (N, N, 3) + (N*N,) int32 → (N, N, 3) uint8

# src/ppm/cli.py
def main(argv: list[str] | None = None) -> int: ...
```

**`assignment` 是全局唯一契约**。Day-2 的交换退火、Day-4 的动画，都只替换 `rank_assignment` 的实现，`apply_assignment` 与渲染层一行不改。这条不写死，后面必然返工。

---

## 6. 算法规范（逐字实现）

### Step A · 载入与裁切
两图各自 `load_rgb` → `crop_square(x, y, scale)` → `resize(side)`。**必须先裁再缩放**，顺序反了会导致构图被拉伸。

### Step B · 亮度
各自算 `luminance`，`ravel()` 成 `(n,)`，`n = side * side`。

### Step C · 排序
```python
src_order = np.argsort(src_lum, kind="stable")   # 源图从暗到亮的像素下标
tgt_order = np.argsort(tgt_lum, kind="stable")   # 目标图从暗到亮的位置下标
```
`kind="stable"` 必须写。大量亮度相同的像素（纯色块、过曝区域）在非稳定排序下结果会随运行环境漂移，测试会偶发失败。

### Step D · 配对
"第 k 亮的源像素"去填"第 k 亮的目标位置"：

```python
n = side * side
assignment = np.empty(n, dtype=np.int32)
assignment[tgt_order] = src_order          # 注意是索引写入，不是 assignment = src_order
```

写成 `assignment = src_order` 是最常见的错法：那样等于"按源图位置顺序回填"，输出仍是源图本身，且不变量测试能过（因为仍是合法置换），肉眼才能发现。**必须写反例测试**（见 9.4）。

### Step E · 回填
```python
flat = source.reshape(-1, 3)               # (n, 3)
out = flat[assignment].reshape(side, side, 3)
```

### Step F · 输出
`out.png` + `contact.png`，必要时 `--frames`。

---

## 7. CLI 契约

```bash
python -m ppm.cli --source assets/source.jpg --target assets/target.jpg --out out/result.png
```

| 参数 | 类型/默认 | 说明 |
|---|---|---|
| `--source` / `-s` | 必填 | 源图（提供颜色） |
| `--target` / `-t` | 必填 | 目标图（提供结构） |
| `--side` | int, 128 | 网格边长 N；建议 64/128，>256 会明显变慢 |
| `--out` / `-o` | `out/result.png` | 结果路径，父目录自动创建 |
| `--contact` | bool, 开 | 是否输出三联对比图，`--no-contact` 关闭 |
| `--crop-x` / `--crop-y` | float, 0.0 | ∈[-1,1]，目标图与源图共用（Day-1 不做独立裁切） |
| `--zoom` | float, 1.0 | ≥1，两图共用 |
| `--seed` | 不使用 | 占位，Day-2 的退火要用，先别加参数 |
| `--frames` | 可选目录 | 可选功能，生成中间帧 |

退出码：`0` 成功；`2` 参数错误（argparse 默认）；`1` 运行时错误（文件不存在、格式不支持、`side < 8`）。

运行日志固定三行，便于对比不同版本：

```
[ppm] source=assets/source.jpg 3840x2160 -> crop 2160x2160 -> 128x128
[ppm] mapping=rank  n=16384  elapsed=41.2ms
[ppm] wrote out/result.png, out/contact.png
```

---

## 8. 错误处理

| 情况 | 行为 |
|---|---|
| 文件不存在 / 不是图片 | `SystemExit` 或 return 1，打印路径，不抛 traceback |
| 灰度图 / CMYK / 带 alpha | 统一 `convert("RGB")`，不报错 |
| `side < 8` 或 `side > 512` | 参数校验失败，返回 2 |
| `--zoom < 1.0` | 夹到 1.0，打一行 warning，不失败 |
| 输出目录不可写 | 返回 1，打印具体路径与 errno 文案 |

不要用 `try/except: pass`。不要为了"跑通"而静默降级。

---

## 9. 验收标准（全部可机器判定）

### 9.1 置换性（最强不变量）
```python
assert sorted(assignment.tolist()) == list(range(n))
```

### 9.2 像素多重集守恒
重排只是换位置，**颜色集合必须一个像素都不多不少**：
```python
src_flat = src.reshape(-1, 3)
out_flat = out.reshape(-1, 3)
assert np.array_equal(np.sort(src_flat, axis=0), np.sort(out_flat, axis=0))
```
注：这是在 `resize` 之后的同一分辨率上比，不是原图比（缩放会插值出新颜色）。

### 9.3 结构对齐
输出与目标图的灰度相关系数 `np.corrcoef` 应 **> 0.90**（128×128，普通照片对）。低于 0.85 说明配对方向写反了。

### 9.4 反例测试（必须有）
构造 `source` 与 `target` 为**同一张图**：此时 `apply_assignment` 的输出必须与输入**逐像素相等**（因为排完序再放回去就是原位）。任何"看起来对但其实没排序"的实现都会在这里露馅。

### 9.5 性能预算
| 项 | 预算 |
|---|---|
| 128×128 排序 + 回填 | < 100 ms |
| 单次 CLI 端到端（含 IO） | < 1 s |
| 峰值内存（128×128） | < 50 MB |

### 9.6 端到端
```bash
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg -o out/result.png
```
`out/result.png` 存在、尺寸 128×128、`out/contact.png` 宽为三倍加边距。肉眼判据：**结构像目标图、配色像源图**。

---

## 10. 任务拆解（建议按此顺序提交，每步可独立验证）

| # | 任务 | 交付 | 预估 |
|---|---|---|---|
| 1 | 工程骨架 + `io.py` | `load_rgb` / `crop_square` / `resize` / `save_rgb`，一张原图能原样存回 | 40 min |
| 2 | `color.py` + `mapping.py` | `luminance` / `rank_assignment` / `apply_assignment` | 40 min |
| 3 | `cli.py` 串联 | 能跑出 `result.png`，日志三行 | 30 min |
| 4 | `make_contact_sheet` | 三联对比图 | 20 min |
| 5 | `tests/test_mapping.py` | 9.1–9.4 四条测试 | 40 min |
| 6 | README + 参数边界 | 错误处理与参数校验 | 20 min |

提交信息建议：`feat(io): square crop + lanczos resize`、`feat(mapping): rank-based assignment`、`test(mapping): permutation + multiset invariants`。

---

## 11. AGENTS.md（放在项目根，供 Trae 直接读取）

```markdown
# 项目约束（Agent 必须遵守）

- 本项目是 obamify 的复现，Day-1 只做 rank-based 排序映射，不实现匈牙利/退火/GUI。
- 图像在全流程统一为 np.ndarray (N,N,3) uint8 RGB；PIL 只在 src/ppm/io.py 出现。
- 亮度口径固定 Rec.601：0.299R + 0.587G + 0.114B。不得改成均值。
- np.argsort 必须 kind="stable"。
- assignment 是唯一算法契约：(n,) int32，assignment[t] = s。所有算法只替换 rank_assignment。
- 禁止构造 N^4 代价矩阵，禁止用循环逐像素算代价。
- 依赖只允许 numpy + pillow（可选 tqdm）。新增依赖需在 PR 说明理由。
- 不做静默降级；错误必须带路径与原因返回非 0 退出码。
- 改动后必须能跑：pytest tests/ 全绿，且 128x128 端到端 < 1s。
```

---

## 12. Day-1 结束时应能回答的三个问题

1. 排序映射的视觉上限在哪？（结构像、但细节糊，尤其在目标图有高频纹理时）
2. 单张 128×128 的端到端耗时基线是多少？（Day-2 优化的对照组）
3. `assignment` 契约是否真的解耦？（换算法时 `render` 层是否零改动）

这三个答案就是 Day-2 开发文档的输入。
