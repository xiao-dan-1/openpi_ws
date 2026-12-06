---
name: multi-host-ops
description: >-
  Use this skill when the user wants to inspect host health (GPU, disk, git status), sync code or large assets
  (checkpoints/, datasets/, openpi_cache/, runs/) between the hosts g16, g24 and msi, or launch/monitor single-GPU
  serving and LIBERO / LIBERO-Plus evaluation on g24. 适用于：多主机巡检、跨机同步代码/权重/数据、g24 远程评测与监控。
---

# 多主机运维 SOP（g16 / g24 / msi）

先读根目录 `AGENTS.md` 的主机表；先识别当前主机，不要猜。

## 1. 路径映射

| 主机 | 仓库路径 |
| :--- | :--- |
| g16（本机 WSL） | `/home/xiaodan/openpi_ws` |
| g24 | `~/data/openpi_ws` |
| msi | `/home/xiaodan/openpi_ws` |

## 2. 只读巡检

```bash
ssh g24 'hostname; df -h / ~/data; git -C ~/data/openpi_ws status -sb; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader'
ssh msi 'hostname; df -h / /data; git -C ~/openpi_ws status -sb; nvidia-smi || true'
```

在目标 Linux 主机上看 GPU 进程：`python3 -m pipeline.ops.gpu_watch --once --details`。
g24 的 `/` 剩余空间 < 2G 时停止写入类操作并汇报。

## 3. 代码同步（仅 Git）

1. 源主机提交并 `git push`。
2. 目标主机：`git fetch && git status -sb`。
3. 工作区干净且可快进时 `git pull --ff-only`；脏或分叉则停手汇报，不要强制覆盖。

## 4. 大文件同步（rsync）

1. 必须先 `rsync -avh --progress --dry-run SRC/ DEST/` 预览并确认。
2. g24 目标必须在 `~/data/openpi_ws/...`，绝不写到 `g24:~`；msi 目标放 `/data/...` 或仓库目录。
3. 不同步 `.git`。

## 5. g24 远程评测

1. 先 `scripts/run_eval_single_gpu.sh --checkpoint <dir> --output-dir <dir> --preset <preset> --dry-run` 检查命令与缓存目录均在 `~/data/openpi_ws` 下。
2. 正式运行放后台（如 `nohup`/`tmux`），日志写到 `~/data/openpi_ws/logs/`，用 `tail` 与 `gpu_watch --once` 监控。
3. 结束后核对 `<output-dir>/result.json` 的 `status` 为 `PASS`，脚本审计输出 `mujoco_instability_hits=0`。

## 6. 检查清单

- [ ] 已确认当前主机与仓库路径
- [ ] 同步前已 `git fetch` / `--dry-run`
- [ ] g24 缓存与产物均在 `~/data` 下，`/` 未被写入
- [ ] 评测结果已验证（PASS 且无 mujoco 不稳定告警）
