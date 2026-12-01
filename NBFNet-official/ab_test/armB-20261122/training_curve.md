# NBFNet 复刻训练曲线（FB15k-237, armB）

> 逐轮 valid MRR 全量公开，无挑选；选择规则 = valid 最高检查点；test 只在最终报一次。
> lr 日程：epoch 1-6 恒定 5e-3，6→20 余弦退火至 5e-4（平台期规则触发，见 TEST_PROTOCOL.md）。
> 崩溃与续训事件完整记录见 run_log.md；每轮检查点原子写入并归档（SHA256 见 archive/manifest.txt）。
> 标注 ✚ 的轮次 = 轮内评估失败（详见 run_log），由 eval_ckpt.py 独立进程确定性补测，数值与训练内评估同协议。

| epoch | 检查点 | valid MRR | lr | 完成时间 | 来源 |
|---|---|---|---|---|---|
| 1 | model_epoch_1.pth | 0.391609 | 5.0000e-03 | — | train_state |
| 2 | model_epoch_2.pth | 0.406353 | 5.0000e-03 | — | train_state |
| 3 | model_epoch_3.pth | 0.404357 | 5.0000e-03 | 2026-11-22 11:41:06 | train_state |
| 4 | model_epoch_4.pth | 0.415987 | 5.0000e-03 | 2026-11-23 08:02:50 | train_state |
| 5 | model_epoch_5.pth | 0.411248 | 5.0000e-03 | 2026-11-24 07:06:36 | train_state |
| 6 | model_epoch_6.pth | 0.412828 | 5.0000e-03 | 2026-11-24 16:39:59 | train_state |
| 7 | model_epoch_7.pth | 0.41399 | 5.0000e-03 | 2026-11-25 06:18:38 | train_state |
| 8 | model_epoch_8.pth | 0.413604 | 4.9436e-03 | 2026-11-25 15:11:56 | train_state |
| 9 | model_epoch_9.pth | 0.419108 | 4.7772e-03 | 2026-11-26 00:05:43 | train_state |
| 10 | model_epoch_10.pth | 0.417533 | 4.5091e-03 | 2026-11-26 08:59:10 | train_state |
| 11 | model_epoch_11.pth | 0.421726 | 4.1529e-03 | 2026-11-26 17:46:07 | train_state |
| 12 | model_epoch_12.pth | 0.417211 | 3.7262e-03 | 2026-11-27 02:37:59 | train_state |
| 13 | model_epoch_13.pth | 0.419396 | 3.2507e-03 | 2026-11-27 11:30:29 | train_state |
| 14 | model_epoch_14.pth | 0.420962 ✚ | 2.7500e-03 | 2026-11-27 20:20:33 | backfill(eval_ckpt) |
| 15 | model_epoch_15.pth | 0.418803 | 2.2493e-03 | 2026-11-28 08:21:58 | train_state |
| 16 | model_epoch_16.pth | 0.41998 | 1.7738e-03 | 2026-11-28 17:59:56 | train_state |
| 17 | model_epoch_17.pth | 0.419669 | 1.3471e-03 | 2026-11-29 11:13:02 | train_state |
| 18 | model_epoch_18.pth | 0.418303 | 9.9088e-04 | 2026-11-30 07:40:20 | train_state |
| 19 | model_epoch_19.pth | 0.417369 | 7.2282e-04 | 2026-11-30 16:34:46 | train_state |
| 20 | model_epoch_20.pth | 0.416653 | 5.5641e-04 | 2026-12-01 01:28:34 | train_state |
