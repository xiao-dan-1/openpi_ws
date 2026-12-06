# openpi_ws 多主机协作约定

本仓库会在多台主机上使用。开始任何依赖路径、GPU、磁盘或 SSH 目标的操作前，必须先确认当前所在主机，不得猜测。

## 1. 识别当前主机

1. 若仓库根目录存在 `HOST.local.md`（已 gitignore，见 `HOST.local.example.md`），优先以其为准。
2. 否则执行 `hostname`，按下表匹配：

| 别名 | `hostname` | 系统 / 硬件 | 仓库路径 | 本地数据与工具 | 默认角色 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `g16`（本机） | Win: `DESKTOP-07V6HSE`；WSL2: `rosbot` | WSL2 Ubuntu-24.04；GPU RTX 4070 Ti SUPER 16GB；WSL 16C / 4.8 GiB RAM | `/home/xiaodan/openpi_ws`（Windows UNC: `\\wsl.localhost\Ubuntu-24.04\home\xiaodan\openpi_ws`） | `datasets/{libero,q5}`、`openpi_cache/` | 开发、轻量验证、代码编辑 |
| `g24` | `kemove-MS-7D25` | Linux；GPU RTX 3090 Ti 24GB；20C / 31 GiB RAM | `~/data/openpi_ws`（不是 `~/openpi_ws`） | `checkpoints/pi05_libero`、`openpi_cache/`、`tools/{libero-env,libero-plus-env,libero-plus}`、`.venv` | 训练、推理服务、LIBERO / LIBERO-Plus 评测 |
| `msi` | `msi` | Linux；GPU RTX 2070 Mobile；12C / 14 GiB RAM | `/home/xiaodan/openpi_ws` | `tools/{libero-env,osmesa,python}`；`datasets/` 为空 | 备用 / 辅助 |

SSH 别名与表中别名一致（`ssh g24`、`ssh msi`）；连接参数只存各机 `~/.ssh/config`，本仓库不记录 IP、端口、密码、密钥。

> 表中硬件与磁盘数据为 2026-12 实测快照，可能随时间变化；关键操作前请重新核对。

## 2. 各主机硬性红线

### g24
- 根分区 `/` 曾实测仅剩约 5.6G（98%），**禁止**向 `~`、`/tmp`、`/var` 写入大文件、临时目录或缓存。
- 数据盘为 `~/data`（→ `/home/kemove/B294A4C794A48F81/xiaodan`，NTFS / `fuseblk`）：权限显示为 777，不要依赖细粒度 `chmod` / `chown` 或符号链接语义。
- `TMPDIR`、`XDG_CACHE_HOME`、`CUDA_CACHE_PATH`、`JAX_COMPILATION_CACHE_DIR`、`HF_HOME`、`OPENPI_DATA_HOME` 必须落在 `~/data/openpi_ws` 下（`scripts/run_eval_single_gpu.sh` 已按此处理）。

### g16（本机 WSL2）
- WSL2 内存仅约 4.8 GiB，不要在此加载大模型权重或高并发评测；重负载转 `g24`。
- Windows 侧 `git` 访问 UNC 路径可能报 `dubious ownership`：优先在 WSL 内执行 git。

### msi
- 实测时 `nvidia-smi` 报 `Driver/library version mismatch`：跑 GPU 任务前先确认 `nvidia-smi` 正常。
- 大文件放 `/data`（约 907G 空闲），不要堆在 `/`。

## 3. 跨机同步

- **代码**只经 Git（`origin`）同步：切换主机开工前先 `git fetch && git status -sb`；仅用 `git pull --ff-only`，工作区不干净或已分叉时停手汇报。禁止用 `rsync` 同步 `.git`。
- **大文件**（`datasets/`、`checkpoints/`、`openpi_cache/`、`runs/`，均已 gitignore）用 `rsync -avh --progress`，先 `--dry-run` 预览；目标路径必须落在各机数据盘/仓库目录（见上表）。
- 密钥与令牌放 `.env`（已 gitignore），禁止提交。

## 4. 常用入口

- 单卡评测：`scripts/run_eval_single_gpu.sh --dry-run ...` 先预览，再正式运行。
- GPU 监控：`python3 -m pipeline.ops.gpu_watch --once --details`（须在目标 Linux 主机上运行）。
- 跨机运维 SOP：见 `.agents/skills/multi-host-ops/SKILL.md`（按需加载）。
