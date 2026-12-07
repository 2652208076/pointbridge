"""低配档位：线程上限要真的生效、时间膨胀要真的空转、参数要能从档位补出来。"""
import time

import pytest

from pointbridge import budget


def test_profiles_are_ordered_low_to_fast():
    low, bal, fast = budget.PROFILES["low"], budget.PROFILES["balanced"], budget.PROFILES["fast"]
    assert low["proc_max_dim"] < bal["proc_max_dim"]
    assert low["max_frames"] <= bal["max_frames"]
    assert low["threads"] < bal["threads"]
    assert budget.PROFILES["fast"]["threads"] == 0          # 0 = 不设上限
    # 低配档也要补点：不补点的密度 57 /m² 只够预览，不能当默认交付
    assert low["dense"] is True and bal["dense"] is True


def test_apply_early_sets_thread_ceiling_before_imports(monkeypatch):
    for k in budget._THREAD_ENV:
        monkeypatch.delenv(k, raising=False)
    b = budget.apply_early(profile="low")
    assert b["threads"] == 2
    for k in budget._THREAD_ENV:
        assert budget.ACTIVE["env"][k] == "2"
    assert budget.PROFILES["low"]["threads"] == 2


def test_pin_cores_returns_effective_count():
    n = budget.pin_cores(2)
    assert n in (0, 2)          # 权限受限的环境可以是 0，但不该是别的数


def test_activate_fills_defaults_and_respects_explicit_densify(monkeypatch):
    class Args:
        profile = "low"
        threads = None
        dilate = None
        no_gpu = False
        fps = None
        max_frames = None
        proc_max_dim = None
        nfeatures = None
        workers = None
        no_densify = False
        densify = False

    a = Args()
    b = budget.activate(a)
    assert (a.fps, a.max_frames, a.proc_max_dim) == (1.0, 40, 640)
    assert a.workers == 1 and a.no_densify is False
    assert a.densify is False                 # 没显式传，但档位本来就开着补点
    assert b["dilate"] == 2.0

    a3 = Args()
    a3.no_densify = True        # 想要纯预览可以显式关掉补点
    budget.activate(a3)
    assert a3.no_densify is True

    a2 = Args()
    a2.densify = True
    budget.activate(a2)
    assert a2.no_densify is False


def test_pace_sleeps_only_when_dilated(monkeypatch):
    calls = []
    monkeypatch.setattr(time, "sleep", lambda s: calls.append(s))
    p = budget.Pace(0)
    p.tick()
    assert calls == [] and p.summary()["ticks"] == 0

    q = budget.Pace(1.5)
    q.tick()
    q.tick("world")
    assert calls == [1.5, 1.5]
    assert q.summary() == {"dilate_s": 1.5, "ticks": 2, "slept_s": 3.0}


def test_scan_argv_picks_up_the_cheap_switches():
    got = budget.scan_argv(["run", "a.mp4", "job", "--low", "--dilate", "3",
                            "--threads=6", "--no-gpu"])
    assert got["profile"] == "low"
    assert got["dilate"] == 3.0 and got["threads"] == 6 and got["no_gpu"] is True


def test_describe_says_what_was_capped():
    b = budget.apply_early(profile="low")
    text = budget.describe(b)
    assert "profile=low" in text and "640" in text and "2 线程" in text


def test_batch_workers_follow_the_profile():
    assert budget.PROFILES["low"]["workers"] == 1
    assert budget.PROFILES["balanced"]["workers"] == 2
