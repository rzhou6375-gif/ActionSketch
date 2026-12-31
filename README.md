# 动作补偿实验交接与 4090 评测输入

这条工具分支只处理 `h100_f8d9769377a6404e8dabfe747e2d59c5_w8p8_retry1`。上传目标是魔搭公开**模型仓** [zhourun/Actionsketch](https://www.modelscope.cn/models/zhourun/Actionsketch/files)。原始权重和配套记录可能带有训练路径。请勿将密钥写进仓库、日志或命令历史。

[逐文件清单](files.tsv) 对照训练目录与魔搭路径。表中最多 815 个源文件，含条件项，不含上传工具生成的索引。`{max_steps}` 取各个 Slow 完成记录里的实际步数。

## 给上传方

在能直连 GitHub 和魔搭的登录机上进入原 ActionSketch 仓库根目录，确认旧上传进程已退出后，**只在一台机器上执行一次**。无需换分支、更新训练目录、申请 GPU 或停止训练。此命令从原仓库路径推导账号和本次 bi-nas 根目录。若仓库不在原目录，在 Python 前显式指定不带标签后缀的 `WORK_ROOT`，或在 `upload` 后加 `--run-dir` 指向实际含 `contract.json`、`packs/` 和 `slow/` 的运行目录。

```bash
p=$(mktemp) && git fetch -q origin tools/eval-transfer && git show FETCH_HEAD:eval.pyz >"$p" && env -u WORK_ROOT baselines/.venv_train/bin/python -u "$p" upload
```

出现 `ModelScope write token (hidden)` 时粘贴有写权限的令牌并回车。非交互任务用平台密钥变量 `MODELSCOPE_API_TOKEN`。工具使用已有 Python 环境，内含 Hub 客户端，最多 6 路并发，传输进程不使用环境里的 HTTP 代理。

1. 在核心 Slow 与快层产物就绪时跑一次。工具优先传 packs 和已有的完整 Slow，再传完整 Stage 2。即使 CSDW 还没结束，也可以交接 Stage 2。
2. CSDW 收尾且生成 `train_only_manifest.json` 后，用**同一条命令**再跑一次。已有匹配文件会复用，远端同名冲突会报错，不强制覆盖。
3. `HANDOFF OK all` 表示本次可交接的组已成功。若显示 `STAGE2 ONLY`，仍需第二次上传。`FAILED` 或 `Incomplete groups` 表示相关组不完整，补齐后重跑。可在 `upload` 后加 `--only packs`、`--only slow` 或 `--only fast` 单独处理。将 `upload` 换成 `list` 可在本地检查源文件。

## 要上传与恢复的内容

| 组 | 原始内容 | 数量与时机 |
| --- | --- | --- |
| 核心 Slow | `slow/<task>/{cmd_42,motion_42}/checkpoints/steps_{max_steps}_pytorch_model.pt` 及各自的 `TRAINING_COMPLETE.json` | 12 个 MG12 任务加 RC24，共 26 份权重和 26 份完成记录 |
| CSDW | 每个 `slow/<task>/csdw_42/` 下同样的最终权重与记录 | 完成后另补 13 组。若原协议关闭 RC24 CSDW 则只补 12 组 |
| 评测输入 | `packs/<task>/manifest.json` 和 `fit_stats_singletask.json` | 13 组共 26 份，包括 RC24，必须来自本次训练 |
| Fast | `fast_final.pt`、Dynamic 的 `fast_peak_0..8.pt` 与 `fast_soup.pt`、`STAGE2_COMPLETE.json` | 209 个 final、117 个 peak、13 个 soup、209 个完成记录 |
| A2C2 | `a2c2/final.pt` 及 `peak_0..8.pt` | 13 个 final 和 117 个 peak |
| 诊断和运行记录 | 各任务的 `qfixed.json`、`diag_parity.json`，运行根目录的 `contract.json`、`assets_provenance.json` | 26 份诊断与 2 份运行记录 |
| 条件产物 | SPINDLE 离线的 `Panda.pt`、`Sawyer.pt`、`PandaOmron.pt`，已有完整 1200 回合的 `base_replay.json` | 仅交接已生成且符合原配置的文件 |
| 最终记录 | `train_only_manifest.json` | 全部训练收尾后再补 |

Slow 保持 `slow/` 前缀。其余内容放在 `fast/<运行标签>/`，按组发布 `PACKS_INDEX.json`、可选的 `REPLAY_INDEX.json`、独立的 `SPINDLE_SAWYER_INDEX.json`、阶段性 `STAGE2_INDEX.json` 或最终 `FAST_INDEX.json`。每个索引仅在该组完成后发布。

**不用搬运** `features/`、`wrist.npy`、`anchor.h5`、`rgb.npy`、`fit_256.hdf5`、临时文件、优化器与中间断点、训练日志或队列。原训练盘上的断点、队列和完成记录仍要保留，魔搭这套文件用于评测，不能替代训练恢复目录。

## 4090 直连下载

使用 Python 3.10+，在 4090 上获取本分支的 `eval.pyz`，用评测虚拟环境的 Python 运行。以下命令假定当前目录是目标数据根目录，下载到 `baselines_work/<运行标签>/`。也可以用 `--run-dir` 指定完整目标目录。

```bash
python -u eval.pyz status
python -u eval.pyz download
```

下载公开文件无需写令牌。已有 `follow26` 进程存活时，由它继续处理核心 26 份，工具处理其余组。缺组时可用 `download --only packs`、`download --only slow`、`download --only fast`。早期下载后，等最终索引发布再执行同一下载命令。下载完成不代表仿真环境或正式评测已经通过。

## 原实验续训

旧训练已退出且两台训练节点均能看到**同一份原运行目录**时，在原训练代码目录使用同一个 `WORK_ROOT` 和标签。当前 `main` 的 `h100.sh train` 已指定该标签、双机模式及先快层后 CSDW。只有确认是同一实验迁盘后才使用换盘开关。

```bash
account_dir="${PWD%/Code/Research/ModelArch/ActionSketch}" && WORK_ROOT="/mnt/bn/bi-nas/${account_dir##*/}/Data/Research/ZHOURU1/work_h100" AS_BASELINE_ALLOW_RELOCATED_DATA=1 AS_BASELINE_COSCHEDULE_CSDW=0 bash h100.sh train
```

这里的上传工具不负责启动或停止训练。续训通过原有完成记录跳过有效任务。被中断的任务只有在已有可用断点时才能从断点继续。

Sawyer 的离线权重通过单独的索引补传，兼容已发布的两个旧索引。PickPlace_D0 和 NutAssembly_D0 使用 Sawyer。主评测的 SPINDLE 在线校准仍按原协议独立生成。
