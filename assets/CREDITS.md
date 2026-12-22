# 演示素材来源与许可（assets/）

> 本文件只覆盖 `assets/` 下的演示图片；代码许可见仓库根目录的 [LICENSE](../LICENSE)（MIT）。
> 这些图片是**个人学习/研究用途**的示例输入，不随代码的 MIT 许可授权。

## `assets/source.jpg`（源图，提供颜色）

- 内容：城市航拍（黑白）
- 来源：微博用户 **@广顺园主**（原图右下角水印，已在本仓库版本中裁掉）
- 许可：未确认。仅作非商业的技术演示；若要再分发或商用，请自行向原作者取得授权，或换成 CC0 图片。
- 处理：700×589 → 裁掉底部 42 px 去水印 → 700×547（`run_all.py` 与 CLI 都会再缩放到 `--side`）。

## `assets/target.jpg`（目标图，提供结构）

- 内容：NBA 赛场转播截图（人物特写）
- 来源：电视转播画面截图，具体权利人未确认（NBA / 转播方）
- 许可：未确认。仅作非商业的技术演示；公开分发前建议替换为自有或 CC0 图片。

## 换图方法

两张图在算法里只作为演示输入，替换后重跑即可让所有图表与数字一致：

```bash
python experiments/run_all.py            # 52 次运行 → experiments/results/
python experiments/make_report_figs.py   # report/figs/fig1..fig4
python -m ppm.cli -s assets/source.jpg -t assets/target.jpg --anim both   # out/anim/*.gif
```

推荐可用来源：Unsplash / Pexels（免费可商用，注意保留出处页链接）、Wikimedia Commons（CC0 / CC BY-SA）、
或你自己拍摄的照片。替换后请更新本文件的"来源 / 许可"两栏。
