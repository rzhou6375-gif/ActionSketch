import ast
from pathlib import Path, PurePosixPath
import re


def test_resume_migration_is_exact_and_identical_for_both_entries():
    repo = Path(__file__).resolve().parents[1]
    shell = (repo / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
    inline = shell.split("<<'RESUME_CONTRACT_PY'\n", 1)[1].split("\nRESUME_CONTRACT_PY", 1)[0]
    prepare = (repo / "baselines/scripts/cluster.py").read_text(encoding="utf-8")
    for source in (inline, prepare):
        tree = ast.parse(source)
        match = next(node for node in tree.body if getattr(node, "name", "") == "matches_resume_data")
        scope = {"re": re}
        exec(compile(ast.Module(body=[match], type_ignores=[]), "<resume>", "exec"), scope)
        accepts = scope["matches_resume_data"]
        old = "/mnt/bn/pistis/acct/DATASET/ZHOURU1/work_h100/baselines_data"
        base = PurePosixPath("/mnt/bn/bi-nas/acct/Data/Research/ZHOURU1")
        data = base / "work_h100/baselines_data"
        run = base / "work_h100_retry/baselines_work/retry"
        assert accepts(old, data, run)
        assert accepts(str(data), data, run)
        assert not accepts(old.replace("acct", "other"), data, run)
        assert not accepts(old + "/extra", data, run)
        assert not accepts(old, data / "extra", run)
        assert not accepts(old, data, run.with_name("other"))
        assert not accepts(str(data), PurePosixPath(old), run)
