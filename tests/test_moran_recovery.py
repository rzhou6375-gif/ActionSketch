import argparse
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_pipeline as p
from planner.dccm_objective import DCCMConfig

ROOT = Path(__file__).resolve().parents[1]


def test_dccm_writer_round_trip(tmp_path):
    preset = ROOT / "configs/planner_calvin_ft_v1_ep2.json"
    tr = json.loads(preset.read_text(encoding="utf-8"))["training"]
    keys = ("epochs", "global_batch", "micro_batch", "world_size", "warmup_steps", "min_lr", "train_seed")
    rc = {k: tr[k] for k in keys}
    rc.update(gas=tr["gradient_accumulation"], peak_lr=tr["learning_rate"],
              preset_sha256=p.sha256_file(preset), state_dropout=0., dccm=DCCMConfig().to_contract(),
              radial_beta_a=1., radial_beta_b=1., allow_tf32=False, deterministic=False,
              compile_blocks_effective=False, reduce_dtype="fp32")

    def accepts():
        (tmp_path / "RUN-CONTRACT.json").write_text(json.dumps({"contract": rc}), encoding="utf-8")
        return p._planner_run_matches_normative_contract(
            tmp_path, preset_path=preset, lr=5e-5, min_lr=1e-6, tseed=509)

    assert accepts()
    dc = rc["dccm"]
    dc["coupling_budget"] = dc["coupling_budget_lambda"] + 0.1
    assert not accepts()
    del dc["coupling_budget"]
    dc["coupling_budget_lambda"] += 0.1
    assert not accepts()
    del dc["coupling_budget_lambda"]
    assert not accepts()


def test_cache_rejects_legacy_or_drift():
    pc = {"grip_hard_decode": "p64_ge_0p5", "row_sig_sha256": "a"*64,
          "n_windows": 17, "parity_verified_exact_zero": True}
    b = {"ref_grip_hard_decode": "p64_ge_0p5", "ref_row_sig_sha256": "a"*64}
    ud = {"uD_build_contract": b, "n_windows": 17}
    p._check_stage2_decode_contract(pc, ud, 17)
    for key, val in (("grip_hard_decode", "argmax"), ("parity_verified_exact_zero", False),
                     ("n_windows", 16), ("row_sig_sha256", "c"*64)):
        with pytest.raises(ValueError):
            p._check_stage2_decode_contract({**pc, key: val}, ud, 17)
    for key in b:
        bad = dict(b)
        del bad[key]
        with pytest.raises(ValueError):
            p._check_stage2_decode_contract(pc, dict(ud, uD_build_contract=bad), 17)


def pipeline(root, n_gpu):
    obj = object.__new__(p.ActionSketchH100Pipeline)
    obj.state = {"stage0": {"stage0_fingerprint": "a"*64, "n_total_windows": 910913},
                 "stage1": {"upstream_stage0_fp": "a"*64, "locked_planner_ckpt": str(root),
                            "locked_planner_weights_sha256": "f"*64},
                 "stage2": {"stage1_assets_dir": str(root), "planner_cache_dir": str(root)}}
    obj.slot_size = n_gpu
    obj.args = SimpleNamespace(eval_deferred=True, prune_af_intermediate=False,
                               af_deterministic_train=1, planner_min_avg_len=4.55, planner_max_avg_len=5.)
    obj.repo_dir = obj.runs_dir = obj.data_cache_dir = obj.archive_dir = root
    return obj


@pytest.mark.parametrize("n_gpu", [1, 8])
def test_eval_only_will_not_archive_or_train_on_drift(tmp_path, n_gpu, monkeypatch):
    pipe = pipeline(tmp_path, n_gpu)
    monkeypatch.setattr(p, "_archive_path_safe", lambda *a, **k: pytest.fail("archive on eval"))
    for stage in (1, 2):
        state = pipe.state[f"stage{stage}"]
        for stamp in ("a"*64, "c"*64):
            state["upstream_stage0_fp"] = stamp
            with pytest.raises(RuntimeError, match="Deferred eval"):
                getattr(pipe, f"run_stage{stage}")()


def test_g_copy_does_not_publish_partial_files(tmp_path, monkeypatch):
    src, dest = tmp_path / "src.pt", tmp_path / "g.pt"
    src.write_bytes(b"new")
    dest.write_bytes(b"keep")
    expected = p.sha256_file(src)
    with pytest.raises(RuntimeError):
        p._copy_verified_atomically(src, dest, "b"*64)
    assert dest.read_bytes() == b"keep"

    def fail_copy(src, tmp):
        tmp.write_bytes(b"x")
        raise OSError("injected copy interruption")

    with monkeypatch.context() as m:
        m.setattr(p.shutil, "copyfile", fail_copy)
        with pytest.raises(OSError):
            p._copy_verified_atomically(src, dest, expected)
    assert dest.read_bytes() == b"keep" and not list(tmp_path.glob(".promote-*"))
    p._copy_verified_atomically(src, dest, expected)
    assert p._verified_g_files([dest], {dest.name: expected})
    dest.write_bytes(b"damaged")
    assert not p._verified_g_files([dest], {dest.name: expected})


def test_af_cli_and_resume_use_same_arguments(tmp_path, monkeypatch):
    tree = ast.parse((ROOT / "scripts/train_af.py").read_text(encoding="utf-8-sig"))
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    cli = argparse.ArgumentParser()
    env = dict(ap=cli, ODE_GRIDS_V8={"k4_front": ()}, DEFAULT_V1_EP2_CKPT="",
               DEFAULT_DINOV3_DIR="", DEFAULT_CALVIN_STATS_PATH="", DEFAULT_HOLDOUT_JSON_PATH=None)
    for stmt in main.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if ast.unparse(stmt.value.func) == "ap.add_argument":
                exec(compile(ast.Module(body=[stmt], type_ignores=[]), "<actual AF CLI>", "exec"), env)
    pipe = pipeline(tmp_path, 8)
    monkeypatch.setattr(p, "_find_latest_valid_af_ckpt", lambda *a, **kw: None)
    for spec in p.build_stage3_core_portfolio():
        job = pipe._build_af_train_job(spec, run_dir=tmp_path, expected_final_step=spec["total_steps"],
                                       master_port=29661, priority=1)
        args = vars(cli.parse_args(job["cmd"][1:]))
        assert p._af_args_match_spec(args, spec, expected_det=True)
        for key, val in (("warmup_steps", 11), ("grad_clip", .1), ("beta2", .8), ("seed", 12),
                         ("sigma_a_scale", .5), ("dino_train_precision", "tf32"), ("split", "train"),
                         ("weight_decay", .2), ("batch_size", 15), ("dual_horizon_10_5", 0)):
            assert not p._af_args_match_spec(dict(args, **{key: val}), spec, expected_det=True), key


def test_eval_only_reuses_original_candidate_subset(tmp_path, monkeypatch):
    monkeypatch.delenv("AF_STAGE3_CANDIDATES", raising=False)
    pipe = pipeline(tmp_path, 1)
    pipe.args.af_target_mean3 = 4.77
    pipe.args.allow_stage3_best_on_miss = False
    name = p.TRAIN_ONLY_STAGE3_NAMES[0]
    pipe.state["stage3"] = dict(deferred_eval_completed=True, done=True,
                                candidates=[dict(name=name)], trained_candidate_names=[name])
    class ReachedScores(Exception):
        pass

    def scores(specs, **kwargs):
        assert [s["name"] for s in specs] == [name]
        raise ReachedScores

    pipe._run_stage3_candidates_batch = scores
    with pytest.raises(ReachedScores):
        pipe.run_stage3()


def test_eval_only_stage4_and_g_handoff(tmp_path, monkeypatch):
    pipe = pipeline(tmp_path, 1)
    pipe.args.allow_p5only_fallback = False
    pipe.work_dir = pipe.logs_dir = tmp_path
    pipe.state_path = tmp_path / "pipeline_state.json"
    pipe._save_and_report = pipe._log_wandb_summary = lambda *a, **kw: None
    pipe._compute_verified_delivery_status = lambda *a: "INCOMPLETE"
    pipe._run_monitored = lambda *a, **kw: pytest.fail("unexpected training")
    monkeypatch.setattr(p, "_archive_path_safe", lambda *a, **k: pytest.fail("unexpected archive"))
    af = tmp_path / "af.pt"
    af.write_bytes(b"AF")
    name = "af_v3_ep3"
    pipe.state["stage0"]["n_total_windows"] = 893016
    pipe.state["stage1"]["locked_eval_dir"] = str(tmp_path)
    pipe.state["stage3"] = dict(locked_af_ckpt=str(af), locked_af_ckpt_sha256=p.sha256_file(af),
                                locked_name=name, locked_seed_scores={str(i): 4.7 for i in p.SEEDS_3},
                                locked_eval_dirs={str(i): str(tmp_path) for i in p.SEEDS_3})
    pipe.state["stage4"] = dict(step4a=[], step4b=[])
    pipe.state["stage5"] = {}
    seen = []
    delivered = []

    def evaluate(reqs, batch_label, on_req_done):
        for req in reqs:
            seen.append((batch_label, req["seed"]))
            on_req_done(req["key"], req, (4.7, 4700, {}, [], {}))

    pipe._eval_af_batch_parallel = evaluate
    pipe._finalize_stage5_report_and_delivery = lambda **kw: delivered.append(kw)
    pipe.run_stage4()
    assert pipe.state["stage4"]["locked_p0p5"]["refine_p0"] == 1
    assert len(pipe.state["stage4"]["step4c_seeds"]) == 9
    assert sum(label == "stage4a" for label, _ in seen) == 6 * len(p.SEEDS_3)
    assert sum(label == "stage4b" for label, _ in seen) == 8 * len(p.SEEDS_3)
    broken = Path(pipe.state["stage4"]["step4c_eval_dirs"][str(p.SEEDS_9[-1])])
    broken.mkdir(parents=True, exist_ok=True)
    (broken / "SIM_SUMMARY.json").write_text("{", encoding="utf-8")
    seen.clear()
    pipe.run_stage4()
    assert ("stage4c", p.SEEDS_9[-1]) in seen
    cfg = dict(p.TRAIN_ONLY_GRIPPER_P0P5_CFG)
    steps = [6976, 10464, 13952]
    summary = tmp_path / "g.json"
    doc = dict(checkpoints={f"step_{s:06d}": {"step": s} for s in steps}, world_size=8,
               u3_online=True, use_proprio_width=False, af_ode_contract=cfg, alpha_aug_mode="online_range")
    summary.write_text(json.dumps(doc), encoding="utf-8")
    items = []
    for step in steps:
        ck = tmp_path / f"gripper_v2_step_{step:06d}.pt"
        ck.write_bytes(str(step).encode())
        items.append(dict(path=str(ck), name=ck.name, sha256=p.sha256_file(ck)))
    source = dict(af_ckpt_sha256=p.sha256_file(af), summary_path=str(summary), train_world_size=8,
                  expected_save_steps=steps, p0p5_cfg=cfg, checkpoints=items)
    pipe.state["stage5_train_only_grippers"] = {name: source}
    pipe.run_stage5()
    assert len(delivered) == 1 and len(delivered[0]["final_9"]) == 9
    assert pipe.state["stage5"]["train_world_size"] == 8
    promoted = tmp_path / "stage5_gripper_v2" / "checkpoints" / items[-1]["name"]
    promoted.write_bytes(b"short")
    pipe.run_stage5()
    assert p.sha256_file(promoted) == items[-1]["sha256"]
    promoted.write_bytes(b"short")
    items[-1]["sha256"] = "c"*64
    with pytest.raises(RuntimeError, match="Deferred evaluation requires"):
        pipe.run_stage5()
    assert len(delivered) == 2
    pipe.state["stage5"]["upstream_s5_fp"] = "9"*64
    with pytest.raises(RuntimeError, match="Preserve G"):
        pipe.run_stage5()


def test_completed_g_child_survives_controller_interruption(tmp_path):
    steps = [6976, 10464, 13952]
    files = [tmp_path / f"gripper_v2_step_{i:06d}.pt" for i in steps]
    for f in files:
        f.write_bytes(f.name.encode())
    ode = dict(p.TRAIN_ONLY_GRIPPER_P0P5_CFG)
    summary = tmp_path / "summary.json"
    doc = dict(checkpoints={f"step_{s:06d}": {"step": s} for s in steps}, world_size=8,
               u3_online=True, use_proprio_width=False, af_ode_contract=ode, alpha_aug_mode="online_range",
               af_weights_sha256="d"*64, af_checkpoint_file_sha256="a"*64,
               trained_file_sha256={f.name:p.sha256_file(f) for f in files})
    summary.write_text(json.dumps(doc), encoding="utf-8")
    assert p._g_writer_record(summary, "a"*64, steps, 8, ode, files)
    assert not p._g_writer_record(summary, "d"*64, steps, 8, ode, files)
    assert not p._g_writer_record(summary, "a"*64, steps, 1, ode, files)
    files[-1].write_bytes(b"truncated")
    assert not p._g_writer_record(summary, "a"*64, steps, 8, ode, files)


def test_dual_training_selector_and_commands():
    source = (ROOT / "scripts/run_pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    calls = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name not in ("_run_stage3_candidates_batch", "run_stage3"):
            continue
        for c in ast.walk(fn):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr in (
                "_af_eval_expected_identity", "_build_af_eval_job"
            ):
                cfg = {k.arg: ast.literal_eval(k.value) for k in c.keywords if k.arg in (
                    "refine_p0", "refine_p5", "res_alpha_p0", "res_alpha_p5",
                    "noise_scale_a_p0", "noise_scale_a_p5", "noise_scale_f"
                )}
                calls.append((c.lineno, cfg))
    assert len({line for line, _ in calls}) == 4
    for _, cfg in calls:
        assert cfg == dict(refine_p0=1, refine_p5=1, res_alpha_p0=.35, res_alpha_p5=1.,
                           noise_scale_a_p0=1., noise_scale_a_p5=1., noise_scale_f=1.)
    assert p.STAGE3_SELECTION_RULE_VERSION == 5
    assert "ALLOW_P5ONLY_FALLBACK:-0" in (ROOT / "scripts/run_pipeline.sh").read_text(encoding="utf-8")
