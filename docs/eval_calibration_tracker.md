# 官方 `pi05_libero` 评估校准记录与后续待补项

> **硬件环境**：单卡 RTX 3090（24 GB）· 推理服务 `--memory-fraction 0.60 --max-batch-size 4 --fast-prefix` · 评测后端 `egl`（`workers=8`，`--no-videos`）  
> **官方权重路径（`xiaomu`）**：`/mnt/sda/xd/openpi_ws/openpi_cache/openpi-assets/checkpoints/pi05_libero`  
> **推荐启动入口**：[`scripts/run_eval_single_gpu.sh`](../scripts/run_eval_single_gpu.sh)

---

## 一、已完成官方基准校准项

| 类别 | 评估目标 | 参数摘要 | 结果 | 耗时 / 吞吐 | 输出目录（`xiaomu`） | 状态 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| 原版 LIBERO | `libero_spatial` (500 eps) | `replan_steps=5`, `seed=7` | **494 / 500 = 98.8%**（与官方 README `98.8%` 完全一致） | 14.8 min (`33.78 ep/min`) | `outputs/calib_official_spatial_500_v2` | 已完成 |
| 原版 LIBERO | `libero_object` (500 eps) | `replan_steps=5`, `seed=7` | **492 / 500 = 98.4%**（官方 README `98.2%`, `+0.2 pp`） | 20.7 min (`24.10 ep/min`) | `outputs/calib_official_libero_rest3` | 已完成 |
| 原版 LIBERO | `libero_goal` (500 eps) | `replan_steps=5`, `seed=7` | **488 / 500 = 97.6%**（官方 README `98.0%`, `-0.4 pp`） | 18.7 min (`26.78 ep/min`) | `outputs/calib_official_libero_rest3` | 已完成 |
| 原版 LIBERO | `libero_10` (500 eps) | `replan_steps=5`, `seed=7` | **464 / 500 = 92.8%**（官方 README `92.4%`, `+0.4 pp`） | 38.2 min (`13.10 ep/min`) | `outputs/calib_official_libero_rest3` | 已完成 |
| LIBERO-Plus | `libero_object` / Camera (`raw`, 396 eps) | `replan_steps=5`, `fast_max_token_len=80` | **341 / 396 = 86.11%**（Issue #65 参考 `84.09%`） | 18.2 min (`21.78 ep/min`) | `outputs/calib_official_lp_obj_cam_raw` | 已完成 |
| LIBERO-Plus | `libero_object` / Camera (`clean`, 396 eps) | `replan_steps=5`, `fast_max_token_len=80` | **361 / 396 = 91.16%**（Issue #65 参考 `92.17%`） | 16.6 min (`23.80 ep/min`) | `outputs/calib_official_lp_obj_cam_clean` | 已完成 |
| LIBERO-Plus | `libero_object` / Sensor Noise (`sample=14`, `clean`) | `replan_steps=5`, Numba 内核启用 | **14 / 14 = 100.0%**（单集仿真渲染提速 `12.5×`） | 53.4 s (`15.72 ep/min`) | `outputs/calib_official_lp_obj_noise14` | 已完成 |
| LIBERO-Plus | 全 4 套件 × 7 维冒烟 (`l1-plus`, 28 eps) | `replan_steps=10`, `clean`, `sample=1` | **23 / 28 = 82.14%** | 67.1 s (`25.05 ep/min`) | `outputs/smoke_l1_plus_replan10` | 已完成 |
| LIBERO-Plus | 全 4 套件 × 7 维抽样摸底 (`l2-dev`, 140 eps) | `replan_steps=10`, `clean`, `sample=5` | **123 / 140 = 87.86%** | 4.36 min (`32.08 ep/min`) | `outputs/calib_official_lp_l2_dev` | 已完成 |
| LIBERO-Plus | 全 4 套件 Camera 全量 (`l3-plus-cam`, 1,599 eps) | `replan_steps=5`, `clean`, `seed=7` | **1,185 / 1,599 = 74.11%**（`spatial 74.20%` · `object 90.66%` · `goal 79.17%` · `10 53.46%`） | 90.36 min (`17.70 ep/min`) | `outputs/calib_official_lp_cam_full_clean_r5` | 已完成 |
| 原版 LIBERO 视频抽检 | `libero_spatial` (`l1-libero --save-videos`, 50 eps) | `replan_steps=5`, `seed=7`, MP4 保存 | **50 / 50 = 100.0%**（生成 20 份有效 MP4，每分片保留末尾 trial，画面正常） | 2.00 min (`25.00 ep/min`) | `outputs/calib_official_video_spotcheck` | 已完成 |

---

## 二、后续待补官方对照清单

### 2.1 原版 LIBERO 其余 3 个套件（各 500 eps，合计 1,500 eps）

- [x] `libero_object`（500 eps：**98.4%**, 官方 README `98.2%`）
- [x] `libero_goal`（500 eps：**97.6%**, 官方 README `98.0%`）
- [x] `libero_10`（500 eps：**92.8%**, 官方 README `92.4%`）
- 四套件官方 `pi05_libero` 总校准均值：**1,938 / 2,000 = 96.90%**（官方 README 均值 **96.85%**，`+0.05 pp`；共享 3 套件池实际耗时 **69.75 min / 21.51 ep/min**）

### 2.2 LIBERO-Plus 其余 5 个扰动维度 + 剩余套件

目前官方 `pi05_libero` 已确认 `task_classification.json` 全量共 **10,030 条**（`spatial=2402 / object=2518 / goal=2591 / 10=2519`），已完成全 4 套件 **Camera Viewpoints（1,599 条）** 全量校准及 `libero_object` 下的 **Sensor Noise (14 条)**，以下其余条目尚未全量跑官方对照：

- [x] **Camera Viewpoints 全量**（全 4 套件共 **1,599 条**：**1,185 / 1,599 = 74.11%**，`calib_official_lp_cam_full_clean_r5`）
- [ ] **Objects Layout**（全 4 套件共 **1,525 条**）
- [ ] **Robot Initial States**（全 4 套件共 **1,550 条**）
- [ ] **Language Instructions**（全 4 套件共 **1,537 条**，`raw` 与 `clean` 按实验需要选择）
- [ ] **Light Conditions**（全 4 套件共 **1,142 条**）
- [ ] **Background Textures**（全 4 套件共 **1,076 条**）
- [ ] **Sensor Noise 全量**（全 4 套件共 **1,601 条**）

推荐按“漏斗”节奏执行：

1. **快速开发/抽样摸底**（L2，`140 eps`，`replan_steps=10`，预计约 4–6 分钟）：

```bash
bash scripts/run_eval_single_gpu.sh \
  --preset l2-dev \
  --checkpoint openpi_cache/openpi-assets/checkpoints/pi05_libero \
  --output-dir outputs/calib_official_lp_l2_dev
```

2. **正式补齐其余 5 维 + Sensor Noise（全 4 套件，严格 `replan_steps=5`）**：

```bash
bash scripts/run_eval_single_gpu.sh \
  --checkpoint openpi_cache/openpi-assets/checkpoints/pi05_libero \
  --output-dir outputs/calib_official_lp_rest5 \
  --benchmark libero_plus \
  --suites libero_spatial libero_object libero_goal libero_10 \
  --perturbations layout init language light background noise \
  --prompt-mode clean \
  --replan-steps 5
```

### 2.3 失败/成功回放视频抽检（观感核查）

- [x] 开启 `--save-videos` 抽查回放 MP4 录像（`calib_official_video_spotcheck`：50/50 成功，`224×224` 相机朝向、夹爪抓取与放置动作观感均正常）

```bash
bash scripts/run_eval_single_gpu.sh \
  --preset l1-libero \
  --save-videos \
  --checkpoint openpi_cache/openpi-assets/checkpoints/pi05_libero \
  --output-dir outputs/calib_official_video_spotcheck
```
