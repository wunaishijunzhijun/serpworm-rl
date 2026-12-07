# 六节机器人训练归档 · 2026-12-07

此目录保存六节仿真训练的配置、巡检、独立验收和对照视频。权重、原始评测轨迹及运行 CAD 位于 [six-training-20261207 Release](https://github.com/wunaishijunzhijun/serpworm-rl/releases/tag/six-training-20261207)。权重包内有分文件 SHA-256，Release 附件的校验值见 [release-assets.json](release-assets.json)。

- [A700 → A1200 净偏航验收](A700-net-yaw-A1200/evaluation/A1200-净偏航验收.md)
- [70、100、130 档逐场指标](A700-net-yaw-A1200/evaluation/matched-directions.csv)
- [转向、回中、停车和管道逐场指标](A700-net-yaw-A1200/evaluation/regression-cases.csv)
- [权重角色与校验值](checkpoint-manifest.json)
- [对照视频目录](videos)
- [独立摩擦复测](A700-net-yaw-A1200/independent-holdout/verified-comparison.json)
- [千轮续训及换机恢复](A1200-to-A2200.md)
- [A1991 停训配对验收](A1200-long-window-A2200/evaluation-r1991/A1991-停训验收.md)
- [六节机器人换机操作手册](migration/README.zh-CN.md)
- [RTX 5090 恢复实跑校验](migration/5090-proof.json)

换机优先下载 [六节迁移包](https://github.com/wunaishijunzhijun/serpworm-rl/releases/download/six-training-20261207/serpworm-six-portable-20261207.zip)。包内含固定源码、训练 URDF 和三个完整检查点。新课程用净偏航 A1200，上一轮延长直行课程的 200 轮对照用 A1400，需要继续旧主线时用 A1991。只需在新机重建 Python/CUDA 环境并运行包内校验。

新净偏航 A1200 完成了 500 轮，新增 98,304,000 个环境步。70 mm/s 静止起步首两米最大横偏在低摩擦从 108.15 降到 5.66 mm，名义硬地从 275.50 降到 71.11 mm，高摩擦从 51.65 增到 114.59 mm。稳定步态接管同样存在高摩擦退化。所有三地的 70 档起步和接管均两米到达。新旧策略标准管 36 秒均通过 8/15，新净偏航 A1200 的 45 秒通过率为 15/15。

两份 A1200 同源于 A700。历史原奖励 A1200 来自在原进程继续训练的主线，新净偏航支在 A700 恢复后重新初始化环境和随机流。配对回放初态一致，训练样本轨迹存在差异。

新增 27 个同态工况，覆盖 0.50、0.74、0.87 三档轮地摩擦，70、100、130 mm/s，以及静止起步和两个接管相位。70 档静止起步在三地的首两米最大横偏分别为 29.6 → 20.2 mm、16.9 → 86.0 mm、59.9 → 147.0 mm。0.87 的两种 70 档混合步态接管也都退化。原先 0.68 名义地面的收益无法推广到相邻摩擦档。转向反拨中的正向 0.20 rad/s 指令仍存在过冲，净偏航新权重约为 0.255–0.260 rad/s。

源码与研究分支保存在同仓库的 `codex/a700-net-yaw`、`codex/backup-six-v91-20261207`、`codex/backup-six-fused-cuda-20261207` 和其余六节备份分支。包含模型和两份优化器的检查点供续训，使用各自源码和启动配置。
