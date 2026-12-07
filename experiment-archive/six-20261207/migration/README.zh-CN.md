# 六节机器人换机恢复

迁移包包含固定训练源码 `8e85edbaa0f53c8800cde0512c35ba453ed0e246`、训练用 URDF、三个完整检查点、原始启动配置、环境版本和逐文件 SHA-256。新容器与 GPU 服务器使用同一流程。

## 准备环境

目标环境采用 Linux x86_64、Python 3.12（含 venv）、GCC/G++、CUDA Toolkit 12.9 和支持 GPU 的宿主机 NVIDIA 驱动。RTX 5090 运行时会自动设置计算能力 12.0。包内锁定 PyTorch 2.8.0+cu129 及原训练 Python 依赖。CUDA Toolkit 和 NVIDIA 驱动由运行平台提供。

在 Release 比对 ZIP 的 SHA-256，解压后进入迁移包目录。

```bash
python3.12 restore.py verify
python3.12 restore.py install
```

离线安装时，先解包保存的 wheelhouse，再指定其 `wheels/` 目录。

```bash
python3.12 restore.py install --offline-wheels /data/serpworm-wheelhouse/wheels
```

## 核验与启动

在临时目录运行一次完整的 4096 × 48 更新。此命令从 A1991 加载两个优化器，编译并强制使用 `fused_cuda`，校验 A1992 的样本计数和新检查点。临时输出可以留作迁移验收。

```bash
python3.12 restore.py smoke --out /data/serpworm-runs/migration-smoke
```

可用 `--cuda-home` 指定 CUDA 12.9 安装目录，或用 `--python` 复用已安装锁定版本的虚拟环境。绝对路径仅用于选择新机器上的安装和输出位置。

| 文件 | 用途 |
| --- | --- |
| `checkpoints/A1200-net-yaw/new-A1200.pt` | 下一轮跨摩擦、跨运动状态训练的起点，累计 235,929,600 步 |
| `checkpoints/A1400-old-course/ckpt_r1400.pt` | 相同 A1200 起点、多训 200 轮的旧课程对照，累计 275,251,200 步 |
| `checkpoints/A1991-stopped/ckpt_r1991.pt` | 上一轮长训停点，累计 391,446,528 步。用原课程可接续至 A2200 |

新课程以 A1200 为起点，在单独源码分支实现并使用独立输出目录。复用 A1400 时，比对起点哈希、更新预算、日程、后端和评测协议，并将其标记为上一轮延长直行的旧课程对照。

如果专门恢复旧主线，使用以下命令。旧课程还剩 209 轮。

```bash
python3.12 restore.py resume-old --out /data/serpworm-runs/old-course-from-A1991
```

检查点包含模型、PPO 和世界模型优化器、训练计数和配置。恢复脚本会在新输出目录记录实际 GPU，原始配置继续归档。物理现场与随机流在恢复时重建。

## 历史证据

历史权重、源轨迹及机械渲染网格可按需取用。验收报告、代表性视频、归档权重和原始评测数据的入口在 [六节训练档案](https://github.com/wunaishijunzhijun/serpworm-rl/tree/codex/six-training-archive-20261207/experiment-archive/six-20261207) 和 [GitHub Release](https://github.com/wunaishijunzhijun/serpworm-rl/releases/tag/six-training-20261207)。
