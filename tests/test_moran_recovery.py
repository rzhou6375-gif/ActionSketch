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

    def fail_copy(src, tmp, digest):
        tmp.write(b"x")
        raise OSError("injected copy interruption")

    with monkeypatch.context() as m:
        m.setattr(p, "_copy_with_digest", fail_copy)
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


def test_gripper_delivery_reuses_only_new_matching_files(tmp_path, monkeypatch):
    path = tmp_path / "step.pt"
    path.write_bytes(b"trained")
    info = path.stat()
    sha = p.sha256_file(path)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(dict(
        trained_file_sha256={path.name: sha}, af_checkpoint_file_sha256="a" * 64,
        trained_file_stat={path.name: [info.st_size, info.st_mtime_ns]},
    )))
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    monkeypatch.setattr(p, "sha256_file", lambda _: "rechecked")

    def delivery(parent="a", new=True):
        return p._gripper_delivery_files([path], summary, parent * 64, just_trained=new)[0]["sha256"]

    assert delivery() == sha
    assert delivery("b") == delivery(new=False) == "rechecked"
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "0")
    assert delivery() == "rechecked"
    monkeypatch.setenv("ACTIONSKETCH_FAST_VERIFY", "1")
    path.write_bytes(b"different size")
    assert delivery() == "rechecked"
    for malformed in ("{", "[]", '{"trained_file_stat":null}'):
        summary.write_text(malformed)
        assert delivery() == "rechecked"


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


def test_planner_contract_status_distinguishes_modes(tmp_path):
    preset = ROOT / "configs/planner_calvin_ft_v1_ep2.json"
    ok, reason = p._planner_contract_status(tmp_path, preset_path=preset, lr=5e-5, min_lr=1e-6, tseed=509)
    assert (not ok) and reason == "missing_contract"
    (tmp_path / "RUN-CONTRACT.json").write_text("{bad json", encoding="utf-8")
    ok, reason = p._planner_contract_status(tmp_path, preset_path=preset, lr=5e-5, min_lr=1e-6, tseed=509)
    assert (not ok) and reason == "read_or_schema_error"
    tr = json.loads(preset.read_text(encoding="utf-8"))["training"]
    keys = ("epochs", "global_batch", "micro_batch", "world_size", "warmup_steps", "min_lr", "train_seed")
    rc = {k: tr[k] for k in keys}
    rc.update(gas=tr["gradient_accumulation"], peak_lr=tr["learning_rate"],
              preset_sha256=p.sha256_file(preset), state_dropout=0.0, dccm=DCCMConfig().to_contract(),
              radial_beta_a=1.0, radial_beta_b=1.0, allow_tf32=False, deterministic=False,
              compile_blocks_effective=False, reduce_dtype="fp32")
    (tmp_path / "RUN-CONTRACT.json").write_text(json.dumps({"contract": rc}), encoding="utf-8")
    assert p._planner_contract_status(tmp_path, preset_path=preset, lr=5e-5, min_lr=1e-6, tseed=509) == (True, "ok")
    assert p._planner_contract_status(tmp_path, preset_path=preset, lr=1e-4, min_lr=1e-6, tseed=509) == (False, "scientific_drift")
    rc_dup = json.loads(json.dumps(rc))
    rc_dup["dccm"]["coupling_budget"] = 0.99
    (tmp_path / "RUN-CONTRACT.json").write_text(json.dumps({"contract": rc_dup}), encoding="utf-8")
    assert p._planner_contract_status(tmp_path, preset_path=preset, lr=5e-5, min_lr=1e-6, tseed=509) == (False, "read_or_schema_error")


def test_stage2_strict_validates_payload_bytes_and_lineage(tmp_path):
    pipe = pipeline(tmp_path, 8)
    pc_dir = tmp_path / "planner_cache"
    s2_dir = tmp_path / "stage2_ttok"
    ud_dir = s2_dir / "uD_cache_calvin"
    pc_dir.mkdir(parents=True)
    ud_dir.mkdir(parents=True)
    req_files = ("filled_mask.npy", "row_sig_u64.npy", "arg_bins6.npy", "g_D_hard.npy", "p_open.npy", "wte_weight.pt")
    fshas = {}
    for fn in req_files:
        fp = pc_dir / fn
        fp.write_bytes(f"payload_{fn}".encode("utf-8"))
        fshas[fn] = p.sha256_file(fp)
    ttok_p = s2_dir / "ttok_frozen.pt"
    ttok_p.write_bytes(b"ttok_bytes")
    ud_p = ud_dir / "u_D.npy"
    ud_p.write_bytes(b"ud_bytes")
    planner_sha = "1" * 64
    s0_fp = "2" * 64
    etok_sha = "3" * 64
    ttok_w_sha = "4" * 64
    fm = {
        "planner_ckpt": {
            "weights": [{"name": "model.safetensors", "sha256": planner_sha}],
        }
    }
    pc_doc = {
        "grip_hard_decode": "p64_ge_0p5",
        "row_sig_sha256": fshas["row_sig_u64.npy"],
        "n_windows": 17,
        "parity_verified_exact_zero": True,
        "file_sha256": fshas,
        "frontend_manifest": fm,
        "full_action_stats": {
            "scope": "full_100pct",
            "n_windows": 17,
            "s_a_unclipped_full": [0.2] * 6,
            "sigma_a_unclipped_full": [0.1] * 6,
            "snr_ref_unclipped_full": 2.0,
        },
    }
    tr_doc = {
        "ttok_file_sha256": p.sha256_file(ttok_p),
        "e_tok_sha256": etok_sha,
        "weights_sha256": ttok_w_sha,
        "kernels": [4],
        "winner_num_kernels": 4,
        "eval_windows": 17,
        "eval_is_full_population": True,
        "eval_scope": "full_100pct_all_windows",
        "k4_dyn20_mean_r2_exact": 0.7,
        "k4_dyn20_mean_r2": 0.7,
        "k4_mean_r2": 0.8,
        "ttok_train_contract": {
            "force_ttok_k": 4,
            "kernels": [4],
            "eval_windows": 17,
            "eval_scope": "full_100pct_all_windows",
            "train_scope": "full_100pct_unique_frames_t0_union_t10",
            "epochs": 3,
            "compile_dino": False,
            "deterministic": True,
            "lr": 3e-3,
            "seed": 2026,
            "batch_per_gpu": 64,
            "world_size": 8,
        },
    }
    ud_doc = {
        "uD_build_contract": {
            "ref_grip_hard_decode": "p64_ge_0p5",
            "ref_row_sig_sha256": fshas["row_sig_u64.npy"],
        },
        "n_windows": 17,
        "frontend_manifest": fm,
        "e_tok_sha256": etok_sha,
        "ttok_weights_sha256": ttok_w_sha,
        "uD_parity_verified": True,
        "uD_parity_b1_max_abs_diff": 1e-4,
        "u_D_sha256": p.sha256_file(ud_p),
        "empirical_full": {"scope": "full_100pct", "is_full_population": True, "n_windows": 17},
    }
    pipe.args.allow_non_8gpu = False
    (pc_dir / "cache_manifest.json").write_text(json.dumps(pc_doc), encoding="utf-8")
    (s2_dir / "ttok_eval_report.json").write_text(json.dumps(tr_doc), encoding="utf-8")
    (ud_dir / "uD_cache_manifest.json").write_text(json.dumps(ud_doc), encoding="utf-8")
    _, _, _, fp1 = pipe._validate_stage2_artifacts_strict(17, s0_fp, planner_sha)
    assert len(fp1) == 64

    with pytest.raises(ValueError, match="locked Stage 1 Planner"):
        pipe._validate_stage2_artifacts_strict(17, s0_fp, "9" * 64)

    (pc_dir / "arg_bins6.npy").write_bytes(b"TAMPERED_BYTE")
    with pytest.raises(ValueError, match="payload SHA mismatch"):
        pipe._validate_stage2_artifacts_strict(17, s0_fp, planner_sha)
    (pc_dir / "arg_bins6.npy").write_bytes(b"payload_arg_bins6.npy")

    (pc_dir / "row_sig_u64.npy").write_bytes(b"SWAPPED_ROWS")
    with pytest.raises(ValueError, match="payload SHA mismatch"):
        pipe._validate_stage2_artifacts_strict(17, s0_fp, planner_sha)
    (pc_dir / "row_sig_u64.npy").write_bytes(b"payload_row_sig_u64.npy")

    bad_ud = dict(ud_doc, e_tok_sha256="9" * 64)
    (ud_dir / "uD_cache_manifest.json").write_text(json.dumps(bad_ud), encoding="utf-8")
    with pytest.raises(ValueError, match="e_tok_sha256 mismatch"):
        pipe._validate_stage2_artifacts_strict(17, s0_fp, planner_sha)


def test_work_root_rebase_and_deferred_precondition_no_mutation(tmp_path):
    st = {
        "work_dir": "/old/mount/work_a",
        "stage1": {"locked_planner_ckpt": "/old/mount/work_a/runs/stage1/ep2"},
        "stage3": {"candidates": [{"ckpt_path": "/old/mount/work_a/runs/stage3/c.pt"}]},
        "unrelated": "/old/mount/work_a_other/file.txt",
    }
    rb = p._rebase_state_paths(st, "/old/mount/work_a", "/new/mnt/work_b")
    assert rb["work_dir"] == "/new/mnt/work_b"
    assert rb["stage1"]["locked_planner_ckpt"] == "/new/mnt/work_b/runs/stage1/ep2"
    assert rb["stage3"]["candidates"][0]["ckpt_path"] == "/new/mnt/work_b/runs/stage3/c.pt"
    assert rb["unrelated"] == "/old/mount/work_a_other/file.txt"

    pipe = pipeline(tmp_path, 1)
    pipe.state_path = tmp_path / "pipeline_state.json"
    pipe.state = {"train_only_no_egl": True, "stage0": {"done": False}, "stage1": {"done": False}, "stage2": {"done": False}}
    pipe.state_path.write_text(json.dumps(pipe.state), encoding="utf-8")
    with pytest.raises(RuntimeError, match="preconditions failed"):
        pipe._run_primary()
    assert json.loads(pipe.state_path.read_text(encoding="utf-8"))["train_only_no_egl"] is True


def test_eval_identity_checks_all_extended_fields_and_stage3_case(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_STAGE3_CANDIDATES", "AF_V3_EP3")
    assert [sp["name"] for sp in p.build_stage3_core_portfolio()] == ["af_v3_ep3"]
    monkeypatch.delenv("AF_STAGE3_CANDIDATES", raising=False)

    af_p = tmp_path / "af.pt"
    af_p.write_bytes(b"af_bytes")
    pipe = pipeline(tmp_path, 1)
    pipe.repo_dir = ROOT
    exp_id = pipe._af_eval_expected_identity(
        af_ckpt=af_p, seed=202606, refine_p0=1, refine_p5=1,
        res_alpha_p0=0.35, res_alpha_p5=1.0,
        noise_scale_f=1.0, noise_scale_a_p0=1.0, noise_scale_a_p5=1.0,
    )
    summary = {
        "num_chains": 1000,
        "avg_len": 4.75,
        "total_completed": 4750,
        "seed": 202606,
        "seed_derivation_version": "bijective63_v2",
        "eval_source_files_sha256": exp_id["eval_source_files_sha256"],
        "model_meta": {"checkpoint": str(af_p.resolve()), "checkpoint_file_sha256": exp_id["checkpoint_file_sha256"]},
        "eval_config": {
            "use_ema": True,
            "action_step_fp64": True,
            "p0_zero_noise": False,
            "effective_noise_scale_a_p0": 1.0,
            "refine_p0": True,
            "refine_p5": True,
            "gripper_dp_only": False,
            "ode_grid": "k4_front",
            "ode_solver": "euler",
            "res_alpha_p0": 0.35,
            "res_alpha_p5": 1.0,
            "noise_scale_f": 1.0,
            "noise_scale_a_p0": 1.0,
            "noise_scale_a_p5": 1.0,
            "sdpa_backend_eval": "math",
            "compile_ode": False,
            "compile_dino": False,
            "compile_planner": False,
            "antithetic_samples": 1,
            "antithetic_weight": 0.5,
            "stale_vision": False,
            "freeze_future_ode": False,
            "disable_action_live_kv": False,
            "disable_action_future_read": False,
            "soft_gate_mode": "off",
            "action_lambda_override": None,
            "gripper_phase_mode": "p5_only",
        },
    }
    assert p._validate_eval_summary_1000(summary, "ok", expected_identity=exp_id) == (4.75, 4750)
    for k, bad_v in (
        ("sdpa_backend_eval", "default"),
        ("compile_ode", True),
        ("antithetic_samples", 2),
        ("antithetic_weight", 0.3),
        ("stale_vision", True),
        ("freeze_future_ode", True),
        ("disable_action_live_kv", True),
        ("disable_action_future_read", True),
        ("soft_gate_mode", "dual_trigger_outer_prot"),
        ("action_lambda_override", 0.75),
        ("gripper_phase_mode", "p0_p5"),
    ):
        bad_s = json.loads(json.dumps(summary))
        bad_s["eval_config"][k] = bad_v
        with pytest.raises(ValueError):
            p._validate_eval_summary_1000(bad_s, f"bad_{k}", expected_identity=exp_id)
    bad_src = json.loads(json.dumps(summary))
    bad_src["eval_source_files_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="eval_source_files_sha256"):
        p._validate_eval_summary_1000(bad_src, "bad_eval_src", expected_identity=exp_id)


def test_paired_bootstrap_rescue_harm_and_shared_steps(tmp_path):
    seq_sha = "a" * 64

    def _mk_eval(d, comps, step_offset):
        d.mkdir(parents=True)
        (d / "SIM_SUMMARY.json").write_text(
            json.dumps({"run_id": "r1", "sequences_sha256": seq_sha, "num_chains": 1000, "avg_len": sum(comps) / 1000.0, "total_completed": sum(comps)}),
            encoding="utf-8",
        )
        chains = []
        for i, c in enumerate(comps):
            trs = [{"subtask_idx": si, "success": True, "steps": 20 + step_offset} for si in range(c)]
            chains.append({"chain_index": i, "completed": c, "task_results": trs})
        (d / "run_r1_worker_0.json").write_text(
            json.dumps({"run_id": "r1", "sequences_sha256": seq_sha, "chains": chains}),
            encoding="utf-8",
        )

    ref_comps = [4] * 1000
    cand_comps = [4] * 1000
    cand_comps[0] = 5
    cand_comps[1] = 5
    cand_comps[2] = 3
    _mk_eval(tmp_path / "ref", ref_comps, 0)
    _mk_eval(tmp_path / "cand", cand_comps, -3)
    res = p.compute_paired_bootstrap_across_seeds(
        {"26": str(tmp_path / "cand")},
        {"26": str(tmp_path / "ref")},
        [26],
        n_boot=200,
    )
    assert res["rescued_subtasks_all_seeds"] == 2
    assert res["harmed_subtasks_all_seeds"] == 1
    assert res["seed_chain_pairs_rescued_tied_harmed"] == [2, 997, 1]
    assert res["shared_success_subtask_pairs"] == 3999
    assert res["shared_success_mean_step_delta"] == -3.0


def test_schema_train_eval_decouple_ckpt_io_orphan_and_gripper_contract(tmp_path, monkeypatch):
    from actionsketch import ckpt_io
    from actionsketch import gripper as gr
    from actionsketch import schema as sc

    assert "scripts/eval_calvin.py" not in sc.TRAIN_SOURCE_FILES_V8
    assert "scripts/eval_calvin.py" in sc.EVAL_SOURCE_FILES_V8
    tr_shas = sc.compute_source_files_sha256_v8(ROOT / "scripts")
    ev_shas = sc.compute_eval_source_files_sha256_v8(ROOT / "scripts")
    assert isinstance(tr_shas, dict) and "scripts/eval_calvin.py" not in tr_shas
    assert isinstance(ev_shas, dict) and "scripts/eval_calvin.py" in ev_shas
    assert all(isinstance(v, str) and len(v) == 64 for v in tr_shas.values())
    assert all(isinstance(v, str) and len(v) == 64 for v in ev_shas.values())

    assert sc.is_accepted_completed_af_source_sha256_v8(tr_shas, ROOT / "scripts")
    assert sc.is_accepted_completed_af_source_sha256_v8(sc.FROZEN_PREDECESSOR_V31_SOURCE_SHAS_V8[0], ROOT / "scripts")
    assert not sc.is_accepted_completed_af_source_sha256_v8({"actionsketch/schema.py": "0" * 64}, ROOT / "scripts")

    c_ok = gr.build_af_ode_contract_v3_online_for_gripper(
        ode_grid="k4_front", ode_solver="euler", res_alpha_p0=0.35, res_alpha_p5=1.0,
        noise_scale_f=1.0, noise_scale_a_p0=1.0, noise_scale_a_p5=1.0,
        refine_p0=True, refine_p5=True, antithetic_samples=1, use_ema=True, ttok_weights_sha256="abc",
    )
    for drop_k in ("res_alpha_p0_range", "res_alpha_p5_range", "noise_scale_a_support"):
        c_bad = dict(c_ok)
        del c_bad[drop_k]
        assert not gr.af_ode_contract_v2_matches(c_bad, c_ok)

    cache_root = tmp_path / "cache"
    entries_root = cache_root / "entries"
    meta_root = cache_root / "meta"
    locks_root = cache_root / ".locks"
    entries_root.mkdir(parents=True)
    meta_root.mkdir(parents=True)
    locks_root.mkdir(parents=True)
    key_h = "0123456789abcdef0123"
    orphan_dir = entries_root / f"orphan_{key_h}"
    orphan_dir.mkdir()
    (orphan_dir / "payload.pt").write_bytes(b"0" * 4096)
    (meta_root / f"{key_h}.ready.json").write_text(
        json.dumps({"src": str(tmp_path / "deleted_nas_src.pt"), "entry": orphan_dir.name, "size": 4096}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        ckpt_io.shutil,
        "disk_usage",
        lambda _p: type("_DU", (), {"total": 10 << 30, "used": 9 << 30, "free": 1 << 30})(),
    )
    ckpt_io._evict_lru_if_needed(cache_root, needed_bytes=0, active_key="")
    assert not orphan_dir.exists()

    orphan_dir2 = entries_root / f"orphan2_{key_h}"
    orphan_dir2.mkdir()
    (orphan_dir2 / "payload.pt").write_bytes(b"1" * 4096)
    (meta_root / f"{key_h}.ready.json").write_text(
        json.dumps({"src": str(tmp_path / "deleted_nas_src2.pt"), "entry": orphan_dir2.name, "size": 4096}),
        encoding="utf-8",
    )
    removed, freed = ckpt_io.prune_unpinned_cache(cache_dir=cache_root)
    assert removed == 1 and freed >= 4096 and (not orphan_dir2.exists())


def test_eval_calvin_buffer_check_motion_diag_and_planner_only_bypass():
    import numpy as np
    import torch
    from scripts import eval_calvin as ec
    from scripts import train_gripper as tg
    from actionsketch.gripper import AFv8GripperConfig, AFv8GripperRefiner
    from actionsketch.model import AFv8Config, AFv8PairedBridgeFlowModel

    af = AFv8PairedBridgeFlowModel(
        AFv8Config(d_action=64, d_attn=64, num_heads=4, head_dim=16, num_layers=1, ffn_future=128, ffn_action=128)
    ).eval()
    sd = {k: v.clone() for k, v in af.state_dict().items()}
    ec._verify_ckpt_buffers(af, sd, "AF")
    tg._verify_ckpt_buffers(af, sd, "AF")
    g_mod = AFv8GripperRefiner(AFv8GripperConfig(d_model=64, num_heads=4, head_dim=16, num_layers=1, ffn_dim=128)).eval()
    g_sd = {k: v.clone() for k, v in g_mod.state_dict().items()}
    ec._verify_ckpt_buffers(g_mod, g_sd, "Gripper")
    tg._verify_ckpt_buffers(g_mod, g_sd, "Gripper")
    sd_bad = dict(sd)
    sd_bad["sigma_a_vec"] = sd["sigma_a_vec"] + 0.5
    with pytest.raises(ValueError, match="diverged"):
        ec._verify_ckpt_buffers(af, sd_bad, "AF")
    sd_miss = dict(sd)
    del sd_miss["sigma_a_vec"]
    with pytest.raises(KeyError, match="missing persisted buffer"):
        ec._verify_ckpt_buffers(af, sd_miss, "AF")

    acc = ec._init_motion_diag_accum()
    b1 = np.array([0.8, -0.6, 0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    ode_pre = np.array([1.2, -0.4, -0.1, 0.0, 0.0, 0.0], dtype=np.float64)
    alp_pre = np.array([1.1, -0.5, -0.05, 0.0, 0.0, 0.0], dtype=np.float64)
    sent = np.clip(alp_pre, -1.0, 1.0)
    ec._accum_motion_step(acc, "p5_exec", b1, ode_pre, alp_pre, sent, eef_disp=0.012)
    assert acc["p5_exec"]["n_steps"] == 1
    assert acc["p5_exec"]["n_clamp_sat_6"][0] == 1
    assert acc["p5_exec"]["n_sign_rev_6"][2] == 1
    assert abs(acc["p5_exec"]["sum_shrink_sent_6"][1] - (0.5 - 0.6)) < 1e-12
    assert abs(acc["p5_exec"]["eef_disp_sum"] - 0.012) < 1e-12


def test_stage5_matched_dp_only_runs_when_decode_sweep_wins(tmp_path, monkeypatch):
    pipe = pipeline(tmp_path, 1)
    pipe.args.allow_p5only_fallback = False
    pipe.work_dir = pipe.logs_dir = tmp_path
    pipe.state_path = tmp_path / "pipeline_state.json"
    pipe._save_and_report = pipe._log_wandb_summary = lambda *a, **kw: None
    pipe._compute_verified_delivery_status = lambda *a: "INCOMPLETE"
    pipe._run_monitored = lambda *a, **kw: pytest.fail("unexpected training")
    af = tmp_path / "af.pt"
    af.write_bytes(b"AF")
    name = "af_v3_ep3"
    pipe.state["stage0"]["n_total_windows"] = 893016
    pipe.state["stage1"]["locked_eval_dir"] = str(tmp_path)
    pipe.state["stage3"] = dict(locked_af_ckpt=str(af), locked_af_ckpt_sha256=p.sha256_file(af), locked_name=name)
    pipe.state["stage4"] = dict(
        locked_p0p5=dict(p.TRAIN_ONLY_GRIPPER_P0P5_CFG),
        top3_seeds=list(p.SEEDS_3),
        step4c_eval_dirs={str(s): str(tmp_path) for s in p.SEEDS_9},
    )
    pipe.state["stage5"] = {}
    steps = [6976, 10464, 13952]
    summary = tmp_path / "g.json"
    cfg = dict(p.TRAIN_ONLY_GRIPPER_P0P5_CFG)
    doc = dict(checkpoints={f"step_{s:06d}": {"step": s} for s in steps}, world_size=8,
               u3_online=True, use_proprio_width=False, af_ode_contract=cfg, alpha_aug_mode="online_range")
    summary.write_text(json.dumps(doc), encoding="utf-8")
    items = []
    for step in steps:
        ck = tmp_path / f"gripper_v2_step_{step:06d}.pt"
        ck.write_bytes(str(step).encode())
        items.append(dict(path=str(ck), name=ck.name, sha256=p.sha256_file(ck)))
    pipe.state["stage5_train_only_grippers"] = {
        name: dict(af_ckpt_sha256=p.sha256_file(af), summary_path=str(summary), train_world_size=8,
                   expected_save_steps=steps, p0p5_cfg=cfg, checkpoints=items)
    }
    batches = []
    delivered = []

    def fake_eval(reqs, batch_label, on_req_done):
        batches.append((batch_label, [(r.get("gripper_dp_only", False), r.get("gripper_dp_margin"), r.get("gripper_tau_g")) for r in reqs]))
        for r in reqs:
            sc = 4800 if (not r.get("gripper_dp_only") and abs(float(r.get("gripper_dp_margin", 0.5)) - 0.25) < 1e-6) else 4700
            on_req_done(r["key"], r, (sc / 1000.0, sc, {}, [], {}))

    pipe._eval_af_batch_parallel = fake_eval
    pipe._finalize_stage5_report_and_delivery = lambda **kw: delivered.append(kw)
    pipe.run_stage5()
    matched = [b for b in batches if b[0] == "stage5_ctrl_matched"]
    assert len(matched) == 1
    assert matched[0][1] == [(True, 0.25, 4.0)] * 9
    assert pipe.state["stage5"]["best_g_fixed_m0p5_t4"]["dp_margin"] == 0.5
    assert pipe.state["stage5"]["dp_only_matched_top3"]["dp_margin"] == 0.25
    assert pipe.state["stage5"]["dp_only_matched_9seed"]["dp_margin"] == 0.25
    assert len(pipe.state["stage5"]["dp_only_matched_9seed"]["seed_completed"]) == 9
    assert delivered[0]["win_dm"] == 0.25 and delivered[0]["win_tg"] == 4.0


def test_train_gripper_imports_and_stage5_child_recovery_world_size(tmp_path):
    from scripts import train_gripper as tg

    assert callable(tg.af_ode_contract_v2_matches)
    pipe = pipeline(tmp_path, 8)
    pipe.args.eval_deferred = False
    pipe.args.allow_p5only_fallback = False
    pipe.work_dir = pipe.logs_dir = tmp_path
    pipe.state_path = tmp_path / "pipeline_state.json"
    pipe._save_and_report = pipe._log_wandb_summary = lambda *a, **kw: None
    pipe._compute_verified_delivery_status = lambda *a: "INCOMPLETE"
    pipe._run_monitored = lambda *a, **kw: pytest.fail("unexpected training on valid child writer record")
    af = tmp_path / "af.pt"
    af.write_bytes(b"AF_BYTES")
    pipe.state["stage0"]["n_total_windows"] = 893016
    pipe.state["stage1"]["locked_eval_dir"] = str(tmp_path)
    pipe.state["stage3"] = dict(locked_af_ckpt=str(af), locked_af_ckpt_sha256=p.sha256_file(af), locked_name="af_v3_ep3")
    pipe.state["stage4"] = dict(
        locked_p0p5=dict(p.TRAIN_ONLY_GRIPPER_P0P5_CFG),
        top3_seeds=list(p.SEEDS_3),
        step4c_eval_dirs={str(s): str(tmp_path) for s in p.SEEDS_9},
    )
    pipe.state["stage5"] = {}
    g_dir = tmp_path / "stage5_gripper_v2"
    (g_dir / "checkpoints").mkdir(parents=True)
    steps = [6976, 10464, 13952]
    fshas = {}
    for st in steps:
        cp = g_dir / "checkpoints" / f"gripper_v2_step_{st:06d}.pt"
        cp.write_bytes(f"g_{st}".encode("utf-8"))
        fshas[cp.name] = p.sha256_file(cp)
    cfg = dict(p.TRAIN_ONLY_GRIPPER_P0P5_CFG)
    doc = dict(
        checkpoints={f"step_{st:06d}": {"step": st} for st in steps},
        world_size=8,
        u3_online=True,
        use_proprio_width=False,
        af_ode_contract=cfg,
        alpha_aug_mode="online_range",
        af_checkpoint_file_sha256=p.sha256_file(af),
        trained_file_sha256=fshas,
    )
    (g_dir / "gripper_v2_diag_summary.json").write_text(json.dumps(doc), encoding="utf-8")
    delivered = []
    pipe._eval_af_batch_parallel = lambda reqs, batch_label, on_req_done: [
        on_req_done(r["key"], r, (4.7, 4700, {}, [], {})) for r in reqs
    ]
    pipe._finalize_stage5_report_and_delivery = lambda **kw: delivered.append(kw)
    pipe.run_stage5()
    assert pipe.state["stage5"]["train_world_size"] == 8
    assert len(delivered) == 1
