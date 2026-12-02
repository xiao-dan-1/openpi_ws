# 官方 `pi05_libero` 评估校准记录与后续待补项

> **硬件环境**：单卡 RTX 3090（24 GB）· 推理服务 `--memory-fraction 0.60 --max-batch-size 4 --fast-prefix` · 评测后端 `egl`（`workers=8`，`--no-videos`）  
> **官方权重路径（`xiaomu`）**：`/mnt/sda/xd/openpi_ws/openpi_cache/openpi-assets/checkpoints/pi05_libero`  
> **推荐启动入口**：[`scripts/run_eval_single_gpu.sh`](../scripts/run_eval_single_gpu.sh)

---

## 一、已完成官方基准校准项

| 类别 | 评估目标 | 参数摘要 | 结果 | 耗时 / 吞吐 | 输出目录（`xiaomu`） | 状态 |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| 原版 LIBERO | `libero_spatial` (500 eps) | `replan_steps=5`, `seed=7` | **494 / 500 = 98.8%**（与官方 README `98.8%` 完全一致） | 14.8 min (`33.78 ep/min`) | `outputs/calib_official_spatial_500_v2` | 已完成 |
| LIBERO-Plus | `libero_object` / Camera (`raw`, 396 eps) | `replan_steps=5`, `fast_max_token_len=80` | **341 / 396 = 86.11%**（Issue #65 参考 `84.09%`） | 18.2 min (`21.78 ep/min`) | `outputs/calib_official_lp_obj_cam_raw` | 已完成 |
| LIBERO-Plus | `libero_object` / Camera (`clean`, 396 eps) | `replan_steps=5`, `fast_max_token_len=80` | **361 / 396 = 91.16%**（Issue #65 参考 `92.17%`） | 16.6 min (`23.80 ep/min`) | `outputs/calib_official_lp_obj_cam_clean` | 已完成 |
| LIBERO-Plus | `libero_object` / Sensor Noise (`sample=14`, `clean`) | `replan_steps=5`, Numba 内核启用 | **14 / 14 = 100.0%**（单集仿真渲染提速 `12.5×`） | 53.4 s (`15.72 ep/min`) | `outputs/calib_official_lp_obj_noise14` | 已完成 |

---

## 二、后续待补官方对照清单

### 2.1 原版 LIBERO 其余 3 个套件（各 500 eps，合计 1,500 eps）

- [ ] `libero_object`（500 eps，官方 README 参考：`98.2%`）
- [ ] `libero_goal`（500 eps，官方 README 参考：`98.0%`）
- [ ] `libero_10`（500 eps，官方 README 参考：`92.4%`）

执行命令（三套件合并共享进程池，严密对齐 `replan_steps=5`）：

```bash
bash scripts/run_eval_single_gpu.sh \
  --checkpoint openpi_cache/openpi-assets/checkpoints/pi05_libero \
  --output-dir outputs/calib_official_libero_rest3 \
  --benchmark libero \
  --suites libero_object libero_goal libero_10 \
  --trials 50 \
  --replan-steps 5
```

### 2.2 LIBERO-Plus 其余 5 个扰动维度 + 剩余套件

目前官方 `pi05_libero` 仅验证了 `libero_object` 下的 **Camera Viewpoints** 全量及 **Sensor Noise** 14 条抽样；以下维度与套件尚未跑官方对照：

- [ ] **Objects Layout**（物体布局偏移）
- [ ] **Robot Initial States**（机械臂初始构型偏移）
- [ ] **Language Instructions**（语言指令改写偏移，`raw` 与 `clean` 按实验需要选择）
- [ ] **Light Conditions**（光照条件偏移）
- [ ] **Background Textures**（背景纹理偏移）
- [ ] **Sensor Noise 全量** + **`libero_spatial` / `libero_goal` / `libero_10` 的 Camera 全量**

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

- [ ] 开启 `--save-videos` 抽查少量失败与成功样本的 MP4 录像（例如 L1 冒烟），核对相机视角、渲染画面与动作轨迹观感：

```bash
bash scripts/run_eval_single_gpu.sh \
  --preset l1-libero \
  --save-videos \
  --checkpoint openpi_cache/openpi-assets/checkpoints/pi05_libero \
  --output-dir outputs/calib_official_video_spotcheck
```
