"""Trains the Node2Vec. Run it with:  python -m network_intelligence.training

    round 1   every pair of p and q from the paper, walking busy corridors more often or all corridors alike
    round 2   the three best of them with shorter or longer vectors, narrower windows, or without returns
    round 3   the winner on all training days, ten times from different starts, and the ten put together

Each candidate sits the same exam (exam.py): five times a fifth of the corridors is hidden and has to be guessed.
The test week is never opened. Every result is saved at once, so a stopped training goes on where it was.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import exam, settings, warehouse
from . import node2vec as nv
from .cpp import library
from .kriging import Kriging, Smooth, company_distance, road_distance

PAPER = (0.25, 0.5, 1.0, 2.0, 4.0)  # the values of p and q tried by Grover & Leskovec
FOLDS, STARTS = 5, 10
RUNS = settings.REPORTS / "node2vec_runs.jsonl"
KEY = ["p", "q", "weight", "size", "window", "epochs", "returns"]
TARGETS = {
    "road": lambda d: np.log(d.drive_min / d.map_min).to_numpy(),
    "hub": lambda d: np.log((d.wait_min + d.unload_min).clip(lower=1)).to_numpy(),
}


class Exam:
    """The five folds, prepared once and shared by every candidate."""

    def __init__(self, legs: pd.DataFrame, hubs: pd.DataFrame, folds: int = FOLDS):
        self.hubs = sorted(set(legs.origin) | set(legs.destination))
        index = pd.Series(range(len(self.hubs)), self.hubs)
        place = hubs.set_index("hub").reindex(self.hubs)
        self.map = road_distance(place.lat.to_numpy(float), place.lon.to_numpy(float))
        fold = exam.hide(legs, FOLDS, settings.SEED)  # always five, so that a rehearsal hides the same corridors
        self.shown = [legs[fold != f] for f in range(folds)]
        self.hidden = [legs[fold == f] for f in range(folds)]
        self.papers = {}
        for f in range(folds):
            for name, target in TARGETS.items():
                smooth = Smooth().fit(self.shown[f], target(self.shown[f]))
                known = exam.corridor_means(self.shown[f], target(self.shown[f]) - smooth.predict(self.shown[f]), index)
                asked, truth, times, _ = exam.corridor_means(
                    self.hidden[f], target(self.hidden[f]) - smooth.predict(self.hidden[f]), index
                )
                weight = 1 / (np.var(known[1]) / 2 + known[3] / times)  # a corridor seen once is a less certain truth
                self.papers[f, name] = known, asked, truth, weight

    def mark(self, fold: int, distances: dict[str, np.ndarray]) -> dict[str, float]:
        """Share of the hidden corridors' slowness explained: 1 is perfect, 0 is no better than not knowing."""
        out = {}
        for name in TARGETS:
            known, asked, truth, weight = self.papers[fold, name]
            guess = Kriging(distances).fit(*known, steps=25).predict(asked)
            out[name] = float(1 - np.sum(weight * (truth - guess) ** 2) / np.sum(weight * truth**2))
        return out

    def sit(self, how: nv.Settings, fold: int) -> dict:
        began = time.time()
        z, loss = nv.train(self.shown[fold], replace(how, seed=100 + fold))
        z = z.reindex(self.hubs).to_numpy()
        row = asdict(how) | {"fold": fold, "loss": loss.round(4).tolist()}
        row |= self.mark(fold, {"company": company_distance(z)})
        row["links"] = exam.link_auc(z, self.hubs, self.shown[fold], self.hidden[fold])
        return row | {"seconds": round(time.time() - began, 1)}


def saved() -> pd.DataFrame:
    rows = [json.loads(line) for line in RUNS.read_text().splitlines()] if RUNS.exists() else []
    table = pd.DataFrame(rows, columns=[*asdict(nv.Settings()), "fold", "loss", "road", "hub", "links", "seconds"])
    return table.assign(score=(table.road.astype(float) + table.hub.astype(float)) / 2)


def ranking(runs: pd.DataFrame, folds: int = FOLDS) -> pd.DataFrame:
    table = runs.groupby(KEY).agg(
        score=("score", "mean"), error=("score", lambda s: s.std() / len(s) ** 0.5), road=("road", "mean"),
        hub=("hub", "mean"), links=("links", "mean"), folds=("fold", "size"),
    )  # fmt: skip
    return table[table.folds == folds].sort_values("score", ascending=False).reset_index()


def as_settings(row, base: nv.Settings) -> nv.Settings:
    return replace(base, **{k: type(getattr(base, k))(getattr(row, k)) for k in KEY})


# ---------------------------------------------------------------- the page that says how far it is
PAGE = """<!doctype html><meta charset="utf-8"><title>Is it trained yet?</title>{refresh}
<style>body{{font:17px/1.6 Archivo,Segoe UI,sans-serif;color:#24244a;background:#fbfaf7;max-width:760px;margin:48px auto;padding:0 24px}}
h1{{font-size:44px;line-height:1.1;margin:0 0 8px}}.bar{{height:14px;border-radius:7px;background:#e6e5ee;overflow:hidden;margin:26px 0 8px}}
.bar i{{display:block;height:100%;background:{colour};width:{percent:.1f}%}}table{{border-collapse:collapse;margin:14px 0 6px}}
td,th{{padding:7px 12px;text-align:center;font-size:15px;font-weight:400}}td{{border:2px solid #fbfaf7}}small{{color:#6b6b86}}h2{{font-size:20px;margin:38px 0 4px}}</style>
<h1>{title}</h1><p>{line}</p><div class="bar"><i></i></div><small>{detail}</small>{grid}"""


def grid_html(runs: pd.DataFrame) -> str:
    done = runs[(runs["size"] == 64) & (runs.window == 10) & runs.returns.astype(bool)]  # round 1
    if done.empty:
        return ""
    best, worst = done.groupby(KEY).score.mean().max(), done.groupby(KEY).score.mean().min()
    out = ["<h2>How well each walk guesses the corridors it never saw</h2>"
           "<small>A small p makes the walk turn back often. A small q makes it wander far from home. Darker is better.</small>"]  # fmt: skip
    for weight, words in (("trucks", "Busy corridors walked more often"), ("even", "Every corridor walked alike")):
        table = done[done.weight == weight].pivot_table(index="p", columns="q", values="score")
        if table.empty:
            continue
        rows = "".join(
            f"<tr><th>p = {p:g}</th>" + "".join(
                "<td></td>" if np.isnan(v) else
                f'<td style="background:rgba(100,116,229,{0.08 + 0.72 * (v - worst) / max(best - worst, 1e-9):.2f})">{v:.1%}</td>'
                for v in row
            ) + "</tr>"
            for p, row in zip(table.index, table.to_numpy(float))
        )  # fmt: skip
        out.append(
            f"<p>{words}</p><table><tr><th></th>{''.join(f'<th>q = {q:g}</th>' for q in table.columns)}</tr>{rows}</table>"
        )
    return "".join(out)


class Progress:
    def __init__(self, page: Path | None, total: int, already: int):
        self.page, self.total, self.done, self.first = page, total, already, already
        self.began, self.written = time.time(), 0.0

    def step(self, what: str, force: bool = False):
        self.done += not force
        if self.page is None or (time.time() - self.written < 15 and not force):
            return
        self.written = time.time()
        speed = (self.done - self.first + 3) / (time.time() - self.began + 1e-9)  # + 3: six more are half done
        left = (self.total - self.done) / speed / 60 if self.done - self.first >= 6 else None
        detail = f"{self.done} of {self.total} runs. " + (f"About {max(left, 1):.0f} minutes to go. " if left else "")
        self.write("Not yet.", what, detail + "This page refreshes itself. Keep the laptop awake and plugged in.")

    def write(self, title, line, detail, finished=False):
        if self.page is not None:
            with contextlib.suppress(OSError):  # another program may be holding the page: next time, then
                self.page.write_text(PAGE.format(
                    refresh="" if finished else '<meta http-equiv="refresh" content="15">', title=title, line=line, detail=detail,
                    colour="#2b9b88" if finished else "#6474e5", percent=100 if finished else 100 * self.done / self.total,
                    grid=grid_html(saved())), encoding="utf-8")  # fmt: skip


# ---------------------------------------------------------------- the workers
_paper: Exam | None = None  # every worker process prepares the exam once


def _prepare(folds: int):
    global _paper
    be_polite()
    threadpool_limits(1)
    _paper = Exam(*tables(), folds)


def _sit(how: nv.Settings, fold: int) -> dict:
    return _paper.sit(how, fold)


def _final(name: str, fold: int, how: nv.Settings, starts: int) -> dict:
    """The last comparison: what do hub averages, the map, the network, and map and network together explain?"""
    near = {"map": _paper.map} if "map" in name else {}
    if "network" in name:
        near["company"] = company_distance(
            together([nv.train(_paper.shown[fold], replace(how, seed=1 + s))[0] for s in range(starts)])
            .reindex(_paper.hubs).to_numpy()
        )  # fmt: skip
    return {"with": name, "fold": fold} | _paper.mark(fold, near)


def together(vectors: list[pd.DataFrame]) -> pd.DataFrame:
    """Vectors from several starts side by side: their cosine similarity is the average of the similarities."""
    out = pd.concat(vectors, axis=1, keys=range(len(vectors))) / len(vectors) ** 0.5
    out.columns = [f"s{s}_{z}" for s, z in out.columns]
    return out


def be_polite():
    """Stay out of the way of whatever else the computer is doing."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    else:
        os.nice(5)


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    with warehouse.connect() as db:
        legs = db.execute("select * from legs where split = 'train' order by leg_id").df()
        return legs, db.execute("select * from hubs").df()


# ---------------------------------------------------------------- the three rounds
def train(page: Path | None = None, workers: int = 6, epochs: int = 2, grid=PAPER, folds=FOLDS, starts=STARTS) -> dict:
    settings.REPORTS.mkdir(parents=True, exist_ok=True)
    legs, _ = tables()
    library("node2vec")  # build the C++ before the workers all want it at once
    base = nv.Settings(epochs=epochs)
    first = [replace(base, p=p, q=q, weight=w) for w in ("trucks", "even") for p in grid for q in grid]
    changes = ({"size": 32}, {"size": 128}, {"window": 5}, {"window": 3}, {"returns": False})
    second = min(3, len(first)) * len(changes)
    progress = Progress(page, (len(first) + second + 4) * folds + starts, len(saved()))
    progress.step("Hiding the corridors for the exam.", force=True)

    with ProcessPoolExecutor(workers, initializer=_prepare, initargs=(folds,)) as pool:

        def sit_all(candidates, what):
            ran = {(*(getattr(r, k) for k in KEY), r.fold) for r in saved().itertuples()}
            todo = [(c, f) for f in range(folds) for c in candidates if (*(getattr(c, k) for k in KEY), f) not in ran]
            with RUNS.open("a") as out:
                for job in as_completed([pool.submit(_sit, c, f) for c, f in todo]):
                    out.write(json.dumps(job.result()) + "\n")
                    out.flush()
                    progress.step(what)

        sit_all(first, "Round 1 of 3: which way of walking tells the hubs apart best?")
        from_round_1 = [c for c in (as_settings(r, base) for r in ranking(saved(), folds).itertuples()) if c in first]
        best = from_round_1[:3]
        sit_all(
            [replace(b, **c) for b in best for c in changes],
            "Round 2 of 3: longer or shorter memory for the best three?",
        )

        winner = as_settings(next(ranking(saved(), folds).itertuples()), base)
        what = "Round 3 of 3: the winner, trained from ten different starts on every training day."
        progress.step(what, force=True)
        finals = [pool.submit(nv.train, legs, replace(winner, epochs=2 * epochs, seed=1 + s)) for s in range(starts)]
        names = ("hub averages", "the map", "the network", "map and network")
        last = [pool.submit(_final, n, f, winner, starts) for n in reversed(names) for f in range(folds)]
        for job in as_completed(finals + last):
            job.result()
            progress.step(what)
        vectors, losses = zip(*[job.result() for job in finals])
        marks = pd.DataFrame([job.result() for job in last])

    together(list(vectors)).to_parquet(settings.ARTIFACTS / "node2vec.parquet")
    table = ranking(saved(), folds)
    result = {
        "winner": asdict(winner),
        "score": table.iloc[0][["score", "error", "road", "hub", "links"]].to_dict(),
        "compared": marks.sort_values(["with", "fold"]).to_dict("records"),
        "runs": len(saved()),
        "hours_of_one_core": round(float(saved().seconds.sum()) / 3600, 2),
        "loss_by_start": [x.round(4).tolist() for x in losses],
    }
    (settings.REPORTS / "node2vec_training.json").write_text(json.dumps(result, indent=1))
    progress.write("Yes, it has trained.", "Go back to our chat and say yes. I'll take it from there.",
                   f"{len(saved())} runs. Winner: p = {winner.p:g}, q = {winner.q:g}, {winner.size} numbers per hub.", True)  # fmt: skip
    return result


if __name__ == "__main__":
    # The workers inherit this. Without it each one reserves a gigabyte for threads it never uses.
    os.environ |= {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    quick = "--quick" in sys.argv  # a rehearsal of two minutes, to see that everything works
    where = os.environ.get("TRAINING_PAGE")
    small = {"epochs": 1, "grid": (0.5,), "folds": 2, "starts": 3} if quick else {}
    done = train(Path(where) if where else None, int(os.environ.get("TRAINING_WORKERS", "6")), **small)
    print(json.dumps({k: v for k, v in done.items() if k != "loss_by_start"}, indent=1))
