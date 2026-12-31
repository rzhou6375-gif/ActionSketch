# Slow checkpoint transfer

This standalone branch transfers the final seed-42 Slow checkpoints for the H100 run identified by `TAG` in [slow.py](slow.py). It does not start training, switch branches, change the training environment, or remove experiments.

**The target is the public [ModelScope model zhourun/Actionsketch](https://www.modelscope.cn/models/zhourun/Actionsketch), branch master.** Every uploaded file is public. Use only for weights you are authorized to publish.

## Run

Use Python 3.10+ with requests, filelock, urllib3 and tqdm. The launch environment used by the baseline project supplies these dependencies. Run just one uploader at a time. The source is the run directory that contains `slow/` and `contract.json`.

```bash
python -u slow.pyz list --run-dir /path/to/run
python -u slow.pyz upload --run-dir /path/to/run
python -u slow.pyz download --run-dir /path/to/local/run
```

Upload uses six workers by default. Each worker streams one weight at a time using its own client. Only repository commits are serialized. If the shared source or network slows down, use `upload --workers 4` or another value from 1 through 6. The setting does not split a single file or change download behavior.

From the original training checkout root on the login host, omit `--run-dir` to use the same account and workload layout as the H100 launcher. The download default is `./baselines_work/<TAG>`. Add `--task HammerCleanup_D1` to operate on a single task.

The list action is offline. Upload asks for a ModelScope write token without terminal echo. In a noninteractive session, inject `MODELSCOPE_API_TOKEN` through a secret manager. Keep credentials out of the command line, repository and logs. Public downloads need no write credential.

## File selection

The ordinary plan has 13 tasks with `cmd_42`, `motion_42` and `csdw_42` for each task. The running contract may disable RC24 CSDW. Each completed pair goes directly to the following two paths.

```text
slow/<task>/<kind>_42/checkpoints/steps_<max_steps>_pytorch_model.pt
slow/<task>/<kind>_42/TRAINING_COMPLETE.json
```

The upload checks the SDK-computed LFS size and SHA-256 against the training receipt before sending a weight. It verifies the corresponding remote metadata before sending its completion record. A matching file is reused. A differing file blocks that pair. No Fast features, temporary checkpoints, optimizer states, data packs or logs are selected. Rerun after another set of checkpoints completes or a transfer is interrupted. An interrupted individual file may need to restart.

`READY` lists the available exports, `PENDING` means no completion record was found, and `INVALID` identifies a record or weight that did not pass the local checks. The upload summary reports both verified and planned counts. Completing all currently available exports does not mean all training has finished.

## Build and test

[build.py](build.py) verifies the official [modelscope-hub 0.7.3](https://pypi.org/project/modelscope-hub/0.7.3/) wheel digest before packaging it. The archive includes the upstream Apache 2.0 license. It defers the optional cryptography imports in the SDK's agent identity module until that feature is requested. The checkpoint path uses ordinary access-token authentication.

```bash
python build.py /path/to/modelscope_hub-0.7.3-py3-none-any.whl
python test_transfer.py
```

The offline test uses synthetic checkpoints and simulates the network side of upload and download. It verifies six overlapping LFS transfers, serialized commits and recovery after a failed transfer or missing completion record.
