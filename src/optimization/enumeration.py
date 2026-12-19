import hashlib
import multiprocessing as mp
import os
import pickle
import signal
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from itertools import chain, combinations, islice
from math import comb
from pathlib import Path
from typing import TextIO

import numpy as np

from .problem import Problem
from .update import max_variance

TOL = 1e-9  # м: комбинация считается лучше порога, только если её СКП меньше порога больше чем на TOL
BATCH = 20_000  # комбинаций, формируемых за один шаг внутри задачи
SINGLE_TASK_LIMIT = 2_000_000  # при меньшем числе сочетаний перебор идёт одной задачей
MIN_TASKS = 2_000  # иначе задачи нарезаются по префиксу так, чтобы их было не меньше


@dataclass(frozen=True)
class EnumerationResult:
    """Итог потокового перебора: лучшие варианты, счётчики «лучше порога» и гистограмма СКП по всем сочетаниям."""
    count: int
    total: int
    processed: int
    best: list[tuple[float, list[int]]]
    thresholds: dict[str, float]
    better: dict[str, int]
    histogram: np.ndarray
    edges: np.ndarray
    seconds: float
    complete: bool
    workers: int

    def place(self, label: str) -> int:
        """Место порога среди всех просмотренных сочетаний: 1 + число сочетаний строго лучше."""
        return self.better[label] + 1

    def share_better(self, label: str) -> float:
        """Доля просмотренных сочетаний строго лучше порога."""
        return self.better[label] / self.processed if self.processed else 0.0

    def count_better(self, value: float) -> tuple[int, int]:
        """Нижняя и верхняя границы числа сочетаний с СКП меньше `value` для любого значения (по гистограмме)."""
        if value <= self.edges[0]:
            return 0, 0
        if value >= self.edges[-1]:
            return self.processed, self.processed
        i = int(np.searchsorted(self.edges, value, side="right")) - 1
        return int(self.histogram[:i].sum()), int(self.histogram[: i + 1].sum())


def _prefix_length(m: int, k: int, single_task_limit: int, min_tasks: int) -> int:
    """Длина префикса, по которому перебор нарезается на задачи (0 — одна задача)."""
    if comb(m, k) <= single_task_limit:
        return 0
    for length in range(1, k):
        if comb(m - (k - length), length) >= min_tasks:
            return length
    return k - 1


_STATE: dict = {}


def _init(Q0: np.ndarray, G: np.ndarray, w: float, counter, edges: np.ndarray, thresholds: np.ndarray, m: int, k: int, length: int, top: int) -> None:
    _STATE.update(
        problem=Problem([], G, Q0, w), counter=counter, edges=edges, thresholds=thresholds, m=m, k=k, length=length, top=top,
    )


def _init_worker(*args) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C обрабатывает только главный процесс
    _init(*args)


def _evaluate(p: Problem, idx: np.ndarray) -> np.ndarray:
    chunk = max(50, 2_000_000 // (p.Q0.shape[0] * idx.shape[1]))
    return np.sqrt(np.concatenate([p.variance_batch(idx[i : i + chunk]) for i in range(0, len(idx), chunk)]))


def _run_task(task: tuple[int, tuple[int, ...]]) -> tuple[int, int, np.ndarray, np.ndarray, list[tuple[float, tuple[int, ...]]]]:
    """Перебирает все сочетания с заданным префиксом; возвращает номер задачи, число сочетаний, гистограмму, счётчики и лучшие."""
    index, prefix = task
    s = _STATE
    p, m, k, length, top = s["problem"], s["m"], s["k"], s["length"], s["top"]
    edges, thresholds = s["edges"], s["thresholds"]
    hist = np.zeros(len(edges) - 1, dtype=np.int64)
    better = np.zeros(len(thresholds), dtype=np.int64)
    best: list[tuple[float, tuple[int, ...]]] = []
    processed = 0
    start = prefix[-1] + 1 if prefix else 0
    suffix_iter = combinations(range(start, m), k - length)
    head = np.array(prefix, dtype=np.int64)
    while True:
        flat = np.fromiter(chain.from_iterable(islice(suffix_iter, BATCH)), dtype=np.int64)
        if flat.size == 0:
            break
        suffix = flat.reshape(-1, k - length)
        idx = np.hstack([np.broadcast_to(head, (len(suffix), length)), suffix]) if length else suffix
        sigma = _evaluate(p, idx)
        hist += np.histogram(np.clip(sigma, edges[0], edges[-1]), bins=edges)[0]
        if len(thresholds):
            better += (sigma[:, None] < thresholds[None, :] - TOL).sum(axis=0)
        keep = np.argpartition(sigma, top - 1)[:top] if len(sigma) > top else np.arange(len(sigma))
        best = sorted([*best, *((float(sigma[i]), tuple(int(c) for c in idx[i])) for i in keep)])[:top]
        processed += len(sigma)
        with s["counter"].get_lock():
            s["counter"].value += len(sigma)
    return index, processed, hist, better, best


class Progress:
    """Текстовый индикатор: доля, скорость, оставшееся время и лучшая СКП на данный момент."""

    def __init__(self, total: int, stream: TextIO | None = None, width: int = 28, min_interval: float = 0.5) -> None:
        self.total, self.stream, self.width, self.min_interval = total, stream or sys.stderr, width, min_interval
        self.started = time.perf_counter()
        self.last = 0.0

    @staticmethod
    def duration(seconds: float) -> str:
        days, rest = divmod(int(seconds), 86400)
        hours, rest = divmod(rest, 3600)
        minutes, secs = divmod(rest, 60)
        if days:
            return f"{days} д {hours} ч"
        if hours:
            return f"{hours} ч {minutes} мин"
        return f"{minutes} мин {secs} с" if minutes else f"{secs} с"

    def line(self, done: int, fresh: int, best: float | None) -> str:
        share = done / self.total if self.total else 1.0
        filled = int(self.width * share)
        elapsed = time.perf_counter() - self.started
        speed = fresh / elapsed if elapsed > 0 else 0.0
        eta = f", осталось {self.duration((self.total - done) / speed)}" if speed > 0 and done < self.total else ""
        best_text = f", лучшая СКП {best:.5f} м" if best is not None else ""
        return f"[{'█' * filled}{'░' * (self.width - filled)}] {share:6.2%}  {done:,}/{self.total:,}  {speed:,.0f}/с{eta}{best_text}".replace(",", " ")

    def update(self, done: int, fresh: int, best: float | None, force: bool = False) -> None:
        now = time.perf_counter()
        if force or now - self.last >= self.min_interval:
            self.last = now
            self.stream.write("\r" + self.line(done, fresh, best) + "   ")
            self.stream.flush()

    def close(self) -> None:
        self.stream.write("\n")
        self.stream.flush()


def _fingerprint(p: Problem, count: int) -> str:
    digest = hashlib.sha1(repr(p.sides).encode())
    digest.update(np.ascontiguousarray(p.Q0).tobytes())
    digest.update(np.ascontiguousarray(p.G).tobytes())
    digest.update(f"{p.w}|{count}".encode())
    return digest.hexdigest()


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(state, f)
    os.replace(tmp, path)


def enumerate_combinations(
    p: Problem, count: int, thresholds: Mapping[str, float] | None = None, workers: int | None = None, top: int = 10,
    bins: int = 4000, checkpoint: str | Path | None = None, checkpoint_every: float = 60.0,
    progress: bool = True, stream: TextIO | None = None, should_stop: Callable[[], bool] | None = None,
    single_task_limit: int = SINGLE_TASK_LIMIT, min_tasks: int = MIN_TASKS,
) -> EnumerationResult:
    """Потоковый перебор всех сочетаний из `count` допустимых сторон без хранения их в памяти.

    Перебор нарезается на задачи по префиксу и раздаётся процессам (`workers`, по умолчанию все ядра). Накапливаются:
    лучшие `top` вариантов, точные числа сочетаний строго лучше каждого порога из `thresholds` (метка → СКП, м) и
    гистограмма СКП по всем сочетаниям (для любых порогов после расчёта: `count_better`). Если задан `checkpoint`,
    состояние сохраняется каждые `checkpoint_every` секунд, и после остановки (Ctrl+C или `should_stop`) перебор можно
    продолжить тем же вызовом; пороги и задача при этом должны совпадать.
    """
    p.check_count(count)
    m = len(p.sides)
    thresholds = dict(thresholds or {})
    labels, values = list(thresholds), np.array(list(thresholds.values()), dtype=float)
    total = comb(m, count)
    length = _prefix_length(m, count, single_task_limit, min_tasks)
    prefixes = list(combinations(range(m - (count - length)), length))
    lower, upper = p.sigma(range(m)), max_variance(p.Q0) ** 0.5
    edges = np.linspace(lower, max(upper, lower * (1 + 1e-9)), bins + 1)
    workers = max(1, workers or os.cpu_count() or 1)

    ctx = mp.get_context("spawn")
    counter = ctx.Value("q", 0)
    state = {
        "fingerprint": _fingerprint(p, count), "labels": labels, "values": values.tolist(), "done": set(), "processed": 0,
        "hist": np.zeros(bins, dtype=np.int64), "better": np.zeros(len(labels), dtype=np.int64), "best": [], "seconds": 0.0,
    }
    path = Path(checkpoint) if checkpoint else None
    if path and path.exists():
        with path.open("rb") as f:
            saved = pickle.load(f)
        if saved["fingerprint"] != state["fingerprint"] or saved["labels"] != labels or not np.allclose(saved["values"], values):
            raise ValueError(f"Контрольная точка {path} относится к другой задаче или другим порогам")
        state = saved

    init_args = (p.Q0, p.G, p.w, counter, edges, values, m, count, length, top)
    todo = [(i, prefix) for i, prefix in enumerate(prefixes) if i not in state["done"]]
    base, run_started = state["processed"], time.perf_counter()
    bar = Progress(total, stream) if progress else None
    last_save = time.perf_counter()

    def merge(result) -> None:
        index, processed, hist, better, best = result
        state["done"].add(index)
        state["processed"] += processed
        state["hist"] += hist
        state["better"] += better
        state["best"] = sorted([*state["best"], *best])[:top]

    def show(force: bool = False) -> None:
        if bar:
            bar.update(base + counter.value, counter.value, state["best"][0][0] if state["best"] else None, force)

    def stopped() -> bool:
        return bool(should_stop and should_stop())

    pool = None
    pending: set = set()
    try:
        if workers == 1:
            _init(*init_args)
            for task in todo:
                if stopped():
                    break
                merge(_run_task(task))
                show()
                if path and time.perf_counter() - last_save >= checkpoint_every:
                    _save(path, {**state, "seconds": state["seconds"] + time.perf_counter() - run_started})
                    last_save = time.perf_counter()
        else:
            for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                os.environ[variable] = "1"  # процессы-потомки наследуют: по одному потоку BLAS на процесс, без перегрузки ядер
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=init_args)
            queue = iter(todo)
            while True:
                while len(pending) < workers * 4 and not stopped() and (task := next(queue, None)) is not None:
                    pending.add(pool.submit(_run_task, task))
                if not pending:
                    break
                finished, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    merge(future.result())
                show()
                if path and time.perf_counter() - last_save >= checkpoint_every:
                    _save(path, {**state, "seconds": state["seconds"] + time.perf_counter() - run_started})
                    last_save = time.perf_counter()
    except KeyboardInterrupt:
        if bar:
            bar.stream.write("\nПрервано: дожидаюсь завершения запущенных задач...\n")
        for future in pending:
            if not future.cancel():
                merge(future.result())
    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)
    seconds = state["seconds"] + time.perf_counter() - run_started
    if path:
        _save(path, {**state, "seconds": seconds})
    if bar:
        show(force=True)
        bar.close()

    complete = len(state["done"]) == len(prefixes)
    return EnumerationResult(
        count, total, state["processed"], [(sigma, sorted(idx)) for sigma, idx in state["best"]], thresholds,
        {label: int(n) for label, n in zip(labels, state["better"])}, state["hist"], edges, seconds, complete, workers,
    )


def format_enumeration(result: EnumerationResult, p: Problem) -> list[str]:
    """Строки для вывода: ход перебора, лучшие варианты и сравнение с заданными решениями."""
    done = result.processed / result.total if result.total else 1.0
    lines = [
        f"Перебор {result.count} сторон: просмотрено {result.processed:,} из {result.total:,} ({done:.1%}) "
        f"за {Progress.duration(result.seconds)}, процессов: {result.workers}".replace(",", " ")
    ]
    if not result.complete:
        lines.append("  перебор не завершён: счётчики относятся только к просмотренной части сочетаний")
    lines.append("Лучшие варианты:")
    for place, (sigma, idx) in enumerate(result.best, start=1):
        lines.append(f"  {place:>2}. {sigma:.6f} м  " + ", ".join(f"{a}-{b}" for a, b in sorted(p.sides[c] for c in idx)))
    if result.thresholds:
        lines.append("Сравнение с решениями (сколько комбинаций строго лучше):")
        for label, value in result.thresholds.items():
            lines.append(
                f"  {label:<28}{value:.6f} м: лучше {result.better[label]:,} комбинаций ({result.share_better(label):.6%}), "
                f"место {result.place(label):,}".replace(",", " ")
            )
    return lines
