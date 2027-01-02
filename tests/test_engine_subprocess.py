"""omol._run_engines: the engine steps of gbw_analysis in a child process (core/engine_worker.py)."""

import importlib.util
import json
import logging
import os
import shutil
import stat
import sys

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="needs numba")

FIXTURE = os.path.join(os.path.dirname(__file__), "test_files", "charge_engine", "XeCl4_step2_0_1")


def _folder(path):
    for f in ("orca.inp", "orca.wfx"):
        shutil.copy(os.path.join(FIXTURE, f), path / f)
    return str(path)


def _logger(folder):
    from qtaim_gen.source.core.omol import setup_logger

    return setup_logger(folder)


def _timings(folder):
    with open(os.path.join(folder, "timings.json")) as f:
        return json.load(f)


def _log(folder):
    for h in logging.getLogger(f"gbw_analysis-{folder}").handlers:
        h.flush()
    with open(os.path.join(folder, "gbw_analysis.log")) as f:
        return f.read()


def test_child_process_writes_what_the_in_process_run_writes(tmp_path):
    from qtaim_gen.source.core.omol import _run_engines

    (tmp_path / "child").mkdir()
    (tmp_path / "inproc").mkdir()
    child, inproc = _folder(tmp_path / "child"), _folder(tmp_path / "inproc")
    for folder, sub in ((child, True), (inproc, False)):
        _run_engines(folder, n_threads=2, logger=_logger(folder), qtaim_engine=True, charge_engine=True,
                     engine_subprocess=sub)
    for folder in (child, inproc):
        t = _timings(folder)
        assert all(t.get(k, 0) > 0 for k in ("qtaim_engine", "charge_engine", "surface_engine")), t
    assert "engine child finished" in _log(child)
    assert "engine child" not in _log(inproc)
    with open(os.path.join(child, "CPprop.txt")) as a, open(os.path.join(inproc, "CPprop.txt")) as b:
        assert a.read() == b.read()
    names = sorted(n for n in os.listdir(inproc) if n.endswith(".json") and n != "timings.json")
    assert "hirshfeld.json" in names and "other_alie.json" in names, names
    for name in names:
        with open(os.path.join(child, name)) as a, open(os.path.join(inproc, name)) as b:
            got, want = json.load(a), json.load(b)
        if name == "provenance.json":
            # the engines' run records carry their stage timings
            for prov in (got, want):
                for rec in prov["engines"].values():
                    rec.pop("timings_s", None)
                    for surf in (rec.get("surfaces") or {}).values():
                        surf.pop("timings_s", None)
        assert got == want, name


def test_engines_share_one_wfx_parse_and_leave_it_unchanged(tmp_path, monkeypatch):
    import numpy as np
    from qtaim_gen.source.core import charge_engine, omol

    folder = _folder(tmp_path)
    path = os.path.join(folder, "orca.wfx")
    real, calls, used = charge_engine.read_wfx, [], []
    load = omol._load_wfx
    monkeypatch.setattr(charge_engine, "read_wfx", lambda p: calls.append(p) or real(p))
    monkeypatch.setattr(omol, "_load_wfx", lambda p, basis=True: used.append(load(p, basis)) or used[-1])
    omol._run_engines(folder, n_threads=1, logger=_logger(folder), qtaim_engine=True, charge_engine=True,
                      full_set=1, engine_subprocess=False)
    assert all(_timings(folder).get(k, 0) > 0 for k in ("qtaim_engine", "charge_engine", "surface_engine"))
    assert calls == [path]
    assert omol._loaded_wfx.value is None, "released after the engines"
    wfx, basis = used[-1]
    assert all(u[0] is wfx for u in used) and basis is not None
    fresh = real(path)
    for got, want in ((wfx, fresh), (basis, charge_engine.prepare_basis(fresh))):
        assert got.keys() == want.keys()
        for k in want:
            if isinstance(want[k], np.ndarray):
                assert np.array_equal(got[k], want[k]), k
            else:
                assert got[k] == want[k], k
    # a rewritten file is parsed again
    load(path)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    load(path)
    assert calls == [path, path, path]
    omol._release_wfx()


def test_killed_child_is_logged_and_drops_stale_engine_timings(tmp_path, monkeypatch):
    # an earlier run's engine timings, here and in generator/, must not vouch for what a
    # killed child half-wrote; timings of other steps stay
    from qtaim_gen.source.core import omol

    folder = _folder(tmp_path)
    os.makedirs(tmp_path / "generator")
    old = {"other_geometry": 0.2, "qtaim_engine": 5.0, "charge_engine": 3.0, "surface_engine": 4.0}
    for path in (tmp_path / "timings.json", tmp_path / "generator" / "timings.json"):
        path.write_text(json.dumps(old))
    fake = tmp_path / "python_killed"
    fake.write_text("#!/bin/sh\necho dying >&2\nkill -9 $$\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sys, "executable", str(fake))
    omol._run_engines(folder, n_threads=1, logger=_logger(folder), qtaim_engine=True, charge_engine=True)
    log = _log(folder)
    assert "engine child exited with status -9" in log and "dying" in log
    for path in (tmp_path / "timings.json", tmp_path / "generator" / "timings.json"):
        assert json.loads(path.read_text()) == {"other_geometry": 0.2}, path


def test_step_failure_is_reported(tmp_path):
    from qtaim_gen.source.core.omol import _run_engines

    folder = str(tmp_path)
    shutil.copy(os.path.join(FIXTURE, "orca.inp"), tmp_path / "orca.inp")
    with open(tmp_path / "orca.wfx", "w") as f:
        f.write("not a wavefunction\n")
    _run_engines(folder, n_threads=1, logger=_logger(folder), qtaim_engine=True)
    log = _log(folder)
    assert "qtaim_engine failed" in log and "engine child: a step failed" in log
    assert not os.path.exists(os.path.join(folder, "timings.json"))


def test_no_engine_flag_launches_nothing(tmp_path, monkeypatch):
    # Multiwfn mode: gbw_analysis calls _run_engines with both flags off
    from qtaim_gen.source.core import omol

    def boom(*a, **k):
        raise AssertionError("no child process in Multiwfn mode")

    monkeypatch.setattr(omol.subprocess, "run", boom)
    omol._run_engines(str(tmp_path), n_threads=1, logger=_logger(str(tmp_path)))


def test_in_process_engines_still_send_ddec6_to_a_child(tmp_path, monkeypatch):
    from qtaim_gen.source.core import omol

    ran, cmds = [], []

    class Done:
        returncode, stderr = 0, ""

    monkeypatch.setattr(omol, "_run_qtaim_engine", lambda *a, **k: ran.append("qtaim"))
    monkeypatch.setattr(omol, "_run_charge_engine", lambda *a, **k: ran.append("charge"))
    monkeypatch.setattr(omol, "_run_surface_engine", lambda *a, **k: ran.append("surface"))
    monkeypatch.setattr(omol, "_run_ddec6", lambda *a, **k: ran.append("ddec6 in process"))
    monkeypatch.setattr(omol.subprocess, "run", lambda cmd, **kw: cmds.append(cmd) or Done())
    omol._run_engines(str(tmp_path), n_threads=1, logger=_logger(str(tmp_path)), qtaim_engine=True,
                      charge_engine=True, ddec6=True, engine_subprocess=False)
    assert ran == ["qtaim", "charge", "surface"]
    assert len(cmds) == 1 and cmds[0][-1] == "--ddec6" and "--qtaim" not in cmds[0] and "--charge" not in cmds[0]


def test_child_command_carries_flags_and_environment(tmp_path, monkeypatch):
    from qtaim_gen.source.core import omol

    seen = {}

    class Done:
        returncode, stderr = 0, ""

    def fake_run(cmd, env, cwd, **kw):
        seen.update(cmd=cmd, env=env, cwd=cwd)
        return Done()

    monkeypatch.setattr(omol.subprocess, "run", fake_run)
    monkeypatch.setenv("NUMBA_NUM_THREADS", "3")
    monkeypatch.chdir(tmp_path)
    os.makedirs("job")
    omol._run_engines("job", n_threads=8, logger=_logger(str(tmp_path / "job")), restart=True, full_set=1,
                      qtaim_engine=True, charge_engine=True)
    job = str(tmp_path / "job")
    assert seen["cmd"][1:4] == ["-m", "qtaim_gen.source.core.engine_worker", job]
    assert seen["cmd"][4:] == ["--n_threads", "8", "--full_set", "1", "--qtaim", "--charge", "--restart"]
    assert seen["cwd"] == job
    env = seen["env"]
    assert env["NUMBA_NUM_THREADS"] == "3" and env["PYTHONSAFEPATH"] == "1"
    assert env["OPENBLAS_NUM_THREADS"] == "1"


def test_worker_passes_restart_and_full_set_to_the_engines(monkeypatch):
    from qtaim_gen.source.core import engine_worker, omol

    calls = []

    def record(name, ok=True):
        def run(folder, **kw):
            calls.append((name, folder, kw.get("restart"), kw.get("full_set"), kw.get("n_threads")))
            return ok
        return run

    monkeypatch.setattr(omol, "_run_qtaim_engine", record("qtaim"))
    monkeypatch.setattr(omol, "_run_charge_engine", record("charge", ok=False))
    monkeypatch.setattr(omol, "_run_surface_engine", record("surface"))
    monkeypatch.setattr(omol, "setup_logger", lambda folder: logging.getLogger("engine_worker_test"))
    rc = engine_worker.main(["/x", "--qtaim", "--charge", "--n_threads", "6", "--full_set", "1", "--restart"])
    assert rc == engine_worker.STEP_FAILED
    assert calls == [("qtaim", "/x", True, None, 6), ("charge", "/x", True, 1, 6), ("surface", "/x", True, 1, 6)]


def test_restart_skips_a_completed_qtaim_run(tmp_path):
    from qtaim_gen.source.core.omol import _run_engines

    folder = _folder(tmp_path)
    _run_engines(folder, n_threads=2, logger=_logger(folder), qtaim_engine=True)
    _run_engines(folder, n_threads=2, logger=_logger(folder), qtaim_engine=True, restart=True)
    log = _log(folder)
    assert "qtaim_engine: completed run found - skipping" in log
    assert log.count("engine child finished") == 2


def test_child_ignores_a_qtaim_gen_package_in_the_job_folder(tmp_path):
    # python -m would otherwise import it ahead of PYTHONPATH (needs Python 3.11 for
    # PYTHONSAFEPATH; cwd=folder alone is exactly the case it guards)
    from qtaim_gen.source.core.omol import _run_engines

    if sys.version_info < (3, 11):
        pytest.skip("PYTHONSAFEPATH needs Python 3.11")
    folder = _folder(tmp_path)
    os.makedirs(tmp_path / "qtaim_gen")
    (tmp_path / "qtaim_gen" / "__init__.py").write_text("raise ImportError('wrong checkout')\n")
    _run_engines(folder, n_threads=2, logger=_logger(folder), qtaim_engine=True)
    log = _log(folder)
    assert "engine child finished" in log and "wrong checkout" not in log
    assert _timings(folder)["qtaim_engine"] > 0


@pytest.mark.parametrize("type_runner,executor,subprocess_engines", [
    (None, "HighThroughputExecutor", False),
    ("local", "HighThroughputExecutor", False),
    ("local_threads", "ThreadPoolExecutor", True),
])
def test_runner_local_modes(tmp_path, monkeypatch, capsys, type_runner, executor, subprocess_engines):
    """local: worker processes with the engines in the worker; local_threads: threads of one
    process with an engine child per folder. A folder whose worker died fails alone."""
    pytest.importorskip("parsl")
    from qtaim_gen.source.scripts import full_runner_parsl_alcf as runner

    seen = {"tasks": []}

    class Lost:
        def result(self):
            raise RuntimeError("worker lost")

    class Ok:
        def result(self):
            return {"status": "ok"}

    def fake_task(folder, **kw):
        seen["tasks"].append((folder, kw["engine_subprocess"], kw["n_threads"]))
        return Lost() if folder == "a" else Ok()

    from qtaim_gen.source.utils import parsl_configs

    monkeypatch.setattr(parsl_configs.os, "sched_getaffinity", lambda pid: set(range(64)))
    monkeypatch.setattr(runner.parsl, "load", lambda config: seen.update(config=config))
    monkeypatch.setattr(runner.parsl, "clear", lambda *a, **k: None)
    monkeypatch.setattr(runner.parsl, "dfk", lambda: None)
    monkeypatch.setattr(runner.signal, "signal", lambda *a, **k: None)
    monkeypatch.setattr(runner, "get_folders_from_file", lambda *a, **kw: ["a", "b"])
    monkeypatch.setattr(runner, "run_folder_task_alcf", fake_task)
    jobs = tmp_path / "jobs.txt"
    jobs.write_text("a\nb\n")
    args = ["--job_file", str(jobs), "--root_omol_results", str(tmp_path / "res"), "--root_omol_inputs",
            str(tmp_path), "--n_threads", "8", "--charge_engine"]
    assert runner.main(args + (["--type_runner", type_runner] if type_runner else [])) == 1
    ex = seen["config"].executors[0]
    assert type(ex).__name__ == executor
    if executor == "HighThroughputExecutor":
        assert ex.max_workers_per_node == 8 and ex.cpu_affinity == "block"
        assert "NUMBA_NUM_THREADS=1" in ex.provider.worker_init and "OPENBLAS_NUM_THREADS=1" in ex.provider.worker_init
    assert seen["tasks"] == [("a", subprocess_engines, 1), ("b", subprocess_engines, 1)]
    assert "a failed in its worker: RuntimeError: worker lost" in capsys.readouterr().out


def test_engine_killed_in_process_leaves_no_stale_records(tmp_path, monkeypatch):
    """Records of an earlier run are dropped before the engine recomputes, so a worker killed
    mid-engine leaves nothing that vouches for half-written outputs; permanent skips stay."""
    from qtaim_gen.source.core import cp_search, omol
    from qtaim_gen.source.utils import provenance

    folder = _folder(tmp_path)
    for base in (folder, os.path.join(folder, "generator")):
        os.makedirs(base, exist_ok=True)
        with open(os.path.join(base, "timings.json"), "w") as f:
            json.dump({"qtaim_engine": 5.0, "other_geometry": 0.2}, f)
    provenance.record_routines(folder, ["qtaim"], "qtaim_engine", 1, spec={})
    omol._record_skipped(folder, {"other_esp": {"reason": "kept", "by": "surface_engine"}}, _logger(folder))

    class Killed(BaseException):
        pass

    def die(*a, **k):
        raise Killed

    monkeypatch.setattr(cp_search, "analyze", die)
    with pytest.raises(Killed):
        omol._run_qtaim_engine(folder, n_threads=1, logger=_logger(folder))
    omol._release_wfx()
    for base in (folder, os.path.join(folder, "generator")):
        with open(os.path.join(base, "timings.json")) as f:
            assert json.load(f) == {"other_geometry": 0.2}, base
    prov = provenance.load(folder)
    assert "qtaim" not in (prov.get("routines") or {})
    assert "other_esp" in provenance.skipped(prov)


def test_local_process_config_caps_workers_at_available_cpus(monkeypatch, capsys):
    pytest.importorskip("parsl")
    from qtaim_gen.source.utils import parsl_configs

    monkeypatch.setattr(parsl_configs.os, "sched_getaffinity", lambda pid: set(range(4)))
    ex = parsl_configs.local_process_config(n_workers=8, threads_per_worker=1).executors[0]
    assert ex.max_workers_per_node == 4
    assert "8 workers requested, 4 CPUs available; using 4" in capsys.readouterr().out
    ex = parsl_configs.local_process_config(n_workers=4, threads_per_worker=2).executors[0]
    assert ex.max_workers_per_node == 4 and "oversubscribed" in capsys.readouterr().out


def test_local_process_config_sets_the_device_for_the_workers(monkeypatch):
    """--device: QTAIM_GEN_DEVICE in the workers' environment and, for a CUDA device, one
    accelerator slot per worker (parsl spreads them over the node's GPUs); without it the
    numba route, whatever the submitting shell has set."""
    pytest.importorskip("parsl")
    from qtaim_gen.source.utils import parsl_configs

    monkeypatch.setattr(parsl_configs.os, "sched_getaffinity", lambda pid: set(range(8)))
    ex = parsl_configs.local_process_config(n_workers=8, device="cuda").executors[0]
    assert ex.available_accelerators == [str(i) for i in range(8)] and ex.max_workers_per_node == 8
    assert "export QTAIM_GEN_DEVICE=cuda;" in ex.provider.worker_init
    ex = parsl_configs.local_process_config(n_workers=8).executors[0]
    assert list(ex.available_accelerators) == [] and "unset QTAIM_GEN_DEVICE;" in ex.provider.worker_init
    ex = parsl_configs.local_process_config(n_workers=8, device="cpu").executors[0]
    assert list(ex.available_accelerators) == [] and "export QTAIM_GEN_DEVICE=cpu;" in ex.provider.worker_init
