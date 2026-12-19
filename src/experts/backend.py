from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np

from src.network import Network
from src.optimization import (
    Distribution, Sampling, SelectionStrategy, compare_strategies, default_strategies, sigma_distribution,
)
from src.precision import Accuracy, azimuth_scheme, polyline_scheme, predict_precision

from .evaluation import OptimizerRun
from .model import Side


class NetworkBackend:
    """Расчёты по сети: решение эксперта оценивается полным предрасчётом точности, оптимизатор — стратегиями проекта.

    Сторона эксперта, на которой азимут уже измерен (`net.azimuths`), нового вклада не даёт и не дублируется.
    Оптимизатор и случайные расстановки используют допустимые стороны (зоны обрушений, минимальная длина), а решение
    эксперта оценивается без этих ограничений: нарушения видны по числу новых сторон и по проверке файлов экспертов.
    Распределения расстановок считаются один раз на вариант и сохраняются (для рейтинга и для графика).
    """

    def __init__(
        self, net: Network, accuracy: Accuracy,
        strategies: Mapping[str, str | SelectionStrategy] | None = None, sampling: Sampling | None = None,
    ) -> None:
        self.net, self.accuracy = net, accuracy
        self.strategies = strategies or default_strategies()
        self.sampling = sampling
        self.measured = {tuple(sorted(s)) for s in net.azimuths}
        self.baseline = self._max_sigma(list(net.azimuths))
        self._distributions: dict[int, Distribution | None] = {}

    def _max_sigma(self, azimuths: Sequence[Side]) -> float:
        net = replace(self.net, azimuths=list(azimuths))
        return float(predict_precision(net, polyline_scheme(net) + azimuth_scheme(net), self.accuracy).sigma_p.max())

    def expert_sigma(self, sides: Sequence[Side]) -> tuple[float, int]:
        new = list(dict.fromkeys(tuple(sorted(s)) for s in sides if tuple(sorted(s)) not in self.measured))
        return self._max_sigma([*self.net.azimuths, *new]), len(new)

    def optimizers(self, count: int) -> list[OptimizerRun]:
        observations = polyline_scheme(self.net) + azimuth_scheme(self.net)
        runs = compare_strategies(self.net, observations, self.accuracy, count, self.strategies)
        return [OptimizerRun(r.label, r.selection.max_sigma, r.selection.sides, r.seconds) for r in runs]

    def distribution(self, count: int) -> Distribution | None:
        """Распределение наибольшей СКП по расстановкам `count` сторон; None без выборки или при нехватке сторон."""
        if self.sampling is None:
            return None
        if count not in self._distributions:
            observations = polyline_scheme(self.net) + azimuth_scheme(self.net)
            try:
                self._distributions[count] = sigma_distribution(self.net, observations, self.accuracy, count, self.sampling)
            except ValueError:
                self._distributions[count] = None
        return self._distributions[count]

    def random_sigmas(self, count: int) -> np.ndarray | None:
        distribution = self.distribution(count)
        return None if distribution is None else distribution.sigmas
