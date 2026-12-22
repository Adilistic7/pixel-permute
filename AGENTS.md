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

## Day-2 追加约束
- cost 全程 int64；禁止 int32 或 float 累加（(13·d²)² 最大 1.76e11，int32 会溢出）。
- 空间项必须四次方：(P·d²)²，不得化简为 P²·d² 或 P·d²。
- 交换判据是两位置总代价严格下降：cost(i,aj)+cost(j,ai) < cost(i,ai)+cost(j,aj)。
- max_dist 从 SIDE 起步，×0.99 衰减；终止条件 max_dist<4 且单代 swaps<10。
- 热循环内禁止 Python 容器对象（为 Day-4 numba 化保留可能）。
- 所有随机数走 np.random.default_rng(seed)，禁止全局 np.random。
- apply_assignment / io.py / contact sheet 不得修改；只替换 rank_assignment 的实现入口。

## Day-3 追加约束
- 权重 w 为 (n,) int64，范围 [1, 255]；禁止 >255（会改变 C_max 与 int64 边界论证，等价于调小 P）。
- w[t] 只乘色差项；不得改为乘总代价；不得改 cost 公式与 swap_assignment 主循环结构/随机序列。
- 权重生成只允许 numpy + PIL；禁止 opencv/scipy/人脸模型；必须确定性（无随机数）。
- --weight-strength 0 必须逐位复现 Day-2 的同 seed 结果（全 255 回归，测试 9.2 必须绿）。
- 每图独立裁切：source 与 target 各自 (crop_x, crop_y, zoom)；未指定时回退共享 --crop-x/--crop-y/--zoom；仍先裁后缩放。
- 新增代码只允许放在 src/ppm/weights.py 与 CLI 组装处；不改 apply_assignment / io 既有函数签名 / 渲染层。
- 调权重与裁切参数在 32/64 上做，128 只出最终图。
- 总代价单调断言必须用同一份 w 计算（不能拿 uniform 的 total cost 断言 auto 的运行）。

## Day-4 追加约束
- 随机源统一为 splitmix64（uint64；state 初值 = seed & MASK；每提议消耗 3 个 u64，顺序 i→dx→dy；有界取值 r % m）。
  热路径禁止出现 np.random / default_rng。
- 调用 numba 内核时 state 必须传 np.uint64(...)：numba 按实参类型特化，传 Python int 会编译出 int64 版本并改变溢出语义。
- numba 内核只允许 @njit(cache=True)；禁止 parallel=True、禁止 objmode、禁止 Python 对象进内核；
  RNG 常量一律写成内联的 np.uint64(...) 字面量（用模块级 np.uint64 全局会被 numba 错误折叠）。
- 外层（gen 计数、max_dist ×0.99 衰减、终止判据 max_dist<4 且 swapped<10、max_gen、on_gen）留在 Python，语义与 Day-2 一致。
- numba 与 py 两引擎必须逐位一致（同 seed 同输入 array_equal，含代数与每代 swapped 计数）；内核任何改动都要先跑这条。
- on_gen(gen, assignment, swapped) 每代结束、终止判据之前调用一次；gen 从 1 起；回调拿到的是活缓冲区，持有必须 .copy()；快照首帧在循环前录（gen 0）。
- 快照上限 --max-snapshots 默认 1000；128×128 129 代 ≈ 8.5 MB。
- 动画只输出 GIF + PNG 序列（Pillow）；禁止引入 ffmpeg / imageio / opencv / GUI 库。
  例外：anim.py 允许 import PIL 做 GIF/PNG 编码（Day-1 的「PIL 只在 io.py」在动画层放开），io.py 仍不改。
- GIF 编码器会把与上一帧完全相同的帧合并（时长累加到前一帧），因此 --anim-frames 是请求帧数上限；
  验收以首末帧内容与总时长为准，不强制 GIF 内存帧数等于请求帧数。
- 不改 cost 公式、weights 语义、apply_assignment、io.py 既有签名；快照只在 CLI 组装处采集。
- 128×128 --engine auto --anim both 端到端 < 10 s；32×32 单测 < 60 s。

## Day-5 追加约束
- GUI 只用 PySide6（src/ppm/gui/）；禁止 tkinter / pygame / Tauri / 其它 GUI 库。
- 分层铁律：gui/ 只能 import io/weights/mapping/fast/anim 与标准库、PySide6、numpy；
  gui/ 内禁止出现 0.99、splitmix、default_rng、np.random、代价函数表达式；
  swap_assignment 只允许在 worker.py 的 SearchWorker.run() 里调用，主线程禁止调用。
- fast._swap_generation_nb 必须保持 @njit(cache=True, nogil=True)；app 启动先调 fast.warmup()。
- 进度估计用 mapping.expected_gens(side)（衰减律留在库里），gui/ 不得自己写衰减公式；
  max_dist 显示用 mapping.max_dist_at(side, gen)。
- on_gen 回调里：先检查 self._abort 并 raise SearchCancelled，再做 snapshot/preview；
  preview.emit 前必须 .copy()；采样 stride=4；快照上限 max_snapshots=1000。
- 取消 = 代间生效（不要往 numba 内核里塞中止检查）；取消后允许导出 PNG/run.json，禁用 GIF。
- 图像准备顺序必须与 CLI 一致：crop_square(x,y,zoom) → resize(side) → build_weights；参数变更后禁止复用旧缓存。
- ndarray→QImage：ascontiguousarray + stride=3*w + Format_RGB888 + img.copy()；画布禁止开 SmoothPixmapTransform。
- 动画播放只消费 anim.process_frames / anim.fly_frames；render_*_gif 必须继续调它们（不得分叉）。
- 测试一律在 QT_QPA_PLATFORM=offscreen 下跑（tests/conftest.py 设置）；必须包含 GUI/CLI 逐位对拍（10.1）与 nogil 心跳测试（10.3）。
- GUI 默认参数必须与 CLI 默认完全一致；GUI 与 CLI 同参同 seed 同 engine → assignment 逐位相同。
- 不引入 ffmpeg / imageio / opencv；不改 swap_assignment 签名、代价公式、PRNG、权重公式、io.py。
- 关窗 closeEvent 必须 cancel + wait(3000)；SEARCHING 状态禁用运行按钮。
- 补充（与文档的偏差，按更强约束处理）：
  - mapping.total_cost 保持 Day-2 既有签名 `(assignment, source, target, *, weights, proximity)`，不按 Day-5 文档重排参数；
    gui 侧不再直接调用它（Day-6 起统一走 metrics.evaluate），因此 10.2 的 `cost(` grep 判定自然通过。
  - mapping.expected_gens(side) 是 Day-5 新增的唯一算法侧函数（仅用于进度估计，不参与搜索）。

## Day-6 追加约束
- metrics.py 是唯一指标口径；cli.py 的 metrics.md 与 gui/worker.py 的 build_meta 必须调用 metrics.evaluate()，禁止各写一份。
- 指标定义不得改：σ_low = max(1.0, side/16)；low_align = pearson(L(res), L(tgt))；high_retain = pearson(H(res), H(src))；
  H = luma − L；mean_disp_norm = mean_disp/side；hi = w>=200，lo = w<100；PSNR 只展示不判定。
- optimal.py 仅实验/测试可用：side > 32 必须 raise；import scipy 只允许出现在 optimal.py 与 experiments/、tests/。
- 运行时依赖不变（numpy/pillow/numba/PySide6）；scipy、matplotlib 只在 [eval] extras。
- experiments/ 下禁止修改算法、禁止改默认参数；每次运行必须落 config（含 seed、engine）与 run_id 哈希；
  runs.csv 列顺序固定，elapsed_s 不参与复现比对。
- gap_abs = J_heur − J_opt 必须 >= 0；为负直接 fail，先查启发式与代价口径，不许改公式迁就。
- 每条实验结论必须能在 runs.csv 里找到对应数字；假设（H1–H5）只能写"实测支持/不支持"，禁预写结论。
- 不改 swap_assignment / rank_assignment / build_weights / apply_assignment / io / fast / anim 的语义与默认值；
  实验里"更好看"的参数只写进报告建议，不许改成默认值。
- run_all.py 端到端 < 10 min；两次运行除 elapsed_s 外逐字符一致。
- 补充（口径统一带来的最小改动，属实且必要）：
  - ab.py / abw.py 改为调 metrics.evaluate + metrics 的基元（pearson/low_band/high_band），abw 的低权区阈值随之
    从 Day-3 的 w<=160 统一为 metrics.LO_T = 100（只影响报告表格，不影响搜索）。
  - metrics.displacement_stats 返回 dict（Day-2 返回 tuple），test_swap.py 已同步取 `["mean_disp"]`。
