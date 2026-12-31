import ast
import os
from pathlib import Path


def test_resume_migration_requires_explicit_consent_and_compatible_inputs(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    shell = (repo / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
    inline = shell.split("<<'RESUME_CONTRACT_PY'\n", 1)[1].split("\nRESUME_CONTRACT_PY", 1)[0]
    prepare = (repo / "baselines/scripts/cluster.py").read_text(encoding="utf-8")
    data = tmp_path / "new volume" / "inputs"
    data.mkdir(parents=True)
    contract = dict(data_dir=str(tmp_path / "old" / "assets"), local_only="True", smoke="False",
                    rc_mode="rc24", rc_action_mode="12d")
    for source in (inline, prepare):
        match = next(node for node in ast.parse(source).body if getattr(node, "name", "") == "matches_resume_data")
        scope = {"os": os, "Path": Path}
        exec(compile(ast.Module(body=[match], type_ignores=[]), "<resume>", "exec"), scope)
        accepts = scope["matches_resume_data"]
        monkeypatch.delenv("AS_BASELINE_ALLOW_RELOCATED_DATA", raising=False)
        assert accepts(dict(contract, data_dir=str(data)), data)
        assert not accepts(contract, data)
        monkeypatch.setenv("AS_BASELINE_ALLOW_RELOCATED_DATA", "1")
        assert accepts(contract, data)
        assert not accepts(contract, data / "missing")
        for key in contract:
            assert not accepts(dict(contract, **{key: "invalid"}), data)
