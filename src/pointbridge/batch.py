"""批量：一次喂一批视频，并发跑、失败隔离、断点续跑、出汇总。

工程上真正的瓶颈往往不是单个作业的精度，而是"三十段素材怎么在一小时内跑完，
中间挂了一个不能重来"。三个阶段都在磁盘上有落点（manifest 里每个 stage 的
ok 标记），所以续跑是天然的：已经 ok 的作业直接跳过，失败的作业下次再来。
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .pipeline import STAGE_ORDER, _load_manifest, run
from .util import jdump, log, now_iso


def _done_job(job: Path) -> bool:
    m = _load_manifest(job)
    return all((m["stages"].get(s) or {}).get("ok") for s in STAGE_ORDER)


def _one(payload: dict) -> dict:
    """子进程入口：一个作业，异常也要变成结果而不是把整批拖死。"""
    import cv2
    cv2.setNumThreads(int(payload.pop("threads", 1)))
    video, job, kw, resume = payload["video"], payload["job"], payload["kwargs"], payload["resume"]
    t0 = time.time()
    out = {"video": video, "job": job, "ok": False, "skipped": False,
           "error": None, "wall_s": 0.0}
    try:
        if resume and _done_job(Path(job)):
            m = _load_manifest(Path(job))
            out.update({"ok": True, "skipped": True,
                        "total_s": round(float(m.get("total_ms") or 0) / 1000, 2),
                        "summary": m.get("summary") or {}})
        else:
            s = run(video, job, **kw)
            out.update({"ok": True, "total_s": s.get("total_s"), "summary": s})
    except Exception as e:                              # 隔离：一个作业失败不影响整批
        out["error"] = f"{type(e).__name__}: {e}"
        log(f"batch: {job} failed: {out['error']}", level="error")
    out["wall_s"] = round(time.time() - t0, 2)
    return out


def batch(items: list[dict], *, workers: int = 4, resume: bool = True,
          out_dir: str | Path | None = None, **kwargs) -> dict:
    """items: [{"video": path, "job": dir}]；kwargs 原样传给 run()。"""
    if not items:
        raise ValueError("batch needs at least one item")
    workers = max(1, min(int(workers), len(items), os.cpu_count() or 1))
    threads = max(1, (os.cpu_count() or 2) // workers)
    payloads = [{"video": it["video"], "job": it["job"], "kwargs": kwargs,
                 "resume": resume, "threads": threads} for it in items]
    t0 = time.time()
    results: list[dict] = []
    if workers == 1:
        for p in payloads:
            results.append(_one(dict(p)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, dict(p)) for p in payloads]
            for f in as_completed(futs):
                results.append(f.result())
    wall = round(time.time() - t0, 2)
    order = {it["job"]: i for i, it in enumerate(items)}
    results.sort(key=lambda r: order.get(r["job"], 1e9))
    serial = round(sum(r.get("total_s") or r["wall_s"] for r in results), 2)
    ok = [r for r in results if r["ok"]]
    report = {
        "created": now_iso(), "workers": workers, "threads_per_job": threads,
        "jobs": len(results), "succeeded": len(ok),
        "failed": [r["job"] for r in results if not r["ok"]],
        "skipped": [r["job"] for r in results if r.get("skipped")],
        "wall_s": wall, "serial_s": serial,
        "speedup": round(serial / wall, 2) if wall > 0 else None,
        "results": results,
    }
    root = Path(out_dir).expanduser().resolve() if out_dir else \
        Path(items[0]["job"]).resolve().parent
    root.mkdir(parents=True, exist_ok=True)
    jdump(root / "batch.json", report)
    (root / "batch.md").write_text(_markdown(report), encoding="utf-8")
    log(f"batch: {len(ok)}/{len(results)} ok in {wall}s "
        f"(serial estimate {serial}s, x{report['speedup']}), {len(report['skipped'])} skipped")
    return {**report, "batch_json": str(root / "batch.json"),
            "batch_md": str(root / "batch.md")}


def _markdown(r: dict) -> str:
    rows = ["| 作业 | 帧 | 点 | 密度 | verdict | 耗时 (s) | 状态 |",
            "|---|---|---|---|---|---|---|"]
    for x in r["results"]:
        s = x.get("summary") or {}
        state = "跳过（已完成）" if x.get("skipped") else ("完成" if x["ok"] else "失败")
        rows.append(f"| {Path(x['job']).name} | {s.get('frames') or '-'} | {s.get('points') or '-'} | "
                    f"{s.get('density_ppm2') or '-'} | {s.get('verdict') or '-'} | "
                    f"{x.get('total_s') or x['wall_s']} | {state} |")
    head = [f"# 批量结果（{r['jobs']} 个作业，{r['workers']} 并发）", "",
            f"- 成功 {r['succeeded']}，失败 {len(r['failed'])}，跳过 {len(r['skipped'])}",
            f"- 墙钟 {r['wall_s']} s，串行估算 {r['serial_s']} s，加速 ×{r['speedup']}",
            f"- 每个作业限 {r['threads_per_job']} 个线程（避免多进程抢线程超订）", ""]
    fails = [f"- `{x['job']}`：{x['error']}" for x in r["results"] if not x["ok"]]
    tail = (["", "## 失败详情", *fails] if fails else [])
    return "\n".join(head + rows + tail) + "\n"
