# Stage 2 export

This branch contains a standalone transfer tool for one RC24 + MG12 H100 training run. It never starts training, loads a PyTorch checkpoint, or changes the source run. The destination is the **public ModelScope model** `zhourun/Actionsketch`, under `fast/<TAG>/` on `master`. Uploaded weights and provenance records can include original filesystem paths. Do not use this tool for private artifacts.

Use Python 3.10+ with the same dependencies as the Slow transfer utility. Use one uploader only, after the whole train-only run has finished. The default is six concurrent transfers. `--workers` selects one to six. On the source host, set `WORK_ROOT` to the base work directory before the tag suffix, or specify the actual directory containing `results/` and `contract.json` using `--run-dir`.

```bash
python -u fast.pyz list --run-dir /path/to/completed/run
python -u fast.pyz upload --run-dir /path/to/completed/run
python -u fast.pyz status
python -u fast.pyz download --run-dir /path/to/evaluation/run
```

The list command works offline and gives the exact transfer size. Interactive upload prompts for a write token without echo. For noninteractive jobs, inject `MODELSCOPE_API_TOKEN` using the platform's secret manager. Downloads need no token. With no explicit destination, download uses `./baselines_work/<TAG>/`. Download accepts `--task rc24` or one MG12 task for a partial restore.

The full default four-candidate roster consists of 209 Fast final weights, 117 Fast peaks, 13 soups, 13 A2C2 finals and 117 A2C2 peaks. It includes 209 Stage 2 completion receipts, 26 diagnostic JSON files and three run records. Two offline spindle weights are included if declared in the training manifest. Slow checkpoints, training logs, data packs, feature caches, temporary files, queue files and credentials are excluded. Evaluation still needs the matching Slow checkpoints, pack metadata, evaluation dependencies and assets.

Each group is committed after its blobs arrive. Valid training digests can be reused without a second NAS pass. A file without a usable digest is read once into memory by its worker. The remote index is published last. Wait for `UPLOAD COMPLETE` before downloading. Matching files are skipped on rerun. Conflicting files are never intentionally overwritten. Write only from the immutable completed run. A training digest cannot detect changes that preserve metadata. If a transfer is interrupted, rerun the same command. Individual unfinished files may need retransmission.

## Rebuild

```bash
python build.py /path/to/modelscope_hub-0.7.3-py3-none-any.whl
python test_transfer.py
```

The zipapp includes the same ModelScope Hub 0.7.3 SDK and license as the Slow transfer utility. The build defers optional agent identity imports. The offline test substitutes the remote API with synthetic data and exercises six concurrent workers, partial failure, repeated transfer, byte-for-byte restore, one-task download and conflict handling.
