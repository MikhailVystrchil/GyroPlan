from dataclasses import dataclass

STATUSES = ("студент", "инженер", "ктн", "дтн")
COUNTS = (5, 10, 15)

Side = tuple[int, int]


@dataclass(frozen=True)
class Expert:
    """Оценка одного эксперта: данные о нём и выбранные стороны для каждого числа гиросторон (пустой кортеж — не давал)."""
    file: str
    name: str
    specialty: str
    status: str
    comment: str
    sides: dict[int, tuple[Side, ...]]

    def gave(self, count: int) -> bool:
        return bool(self.sides.get(count))


@dataclass(frozen=True)
class Issue:
    """Замечание к файлу эксперта: ошибка (данные использовать нельзя) или предупреждение."""
    file: str
    level: str  # "error" | "warning"
    message: str

    def __str__(self) -> str:
        return f"{self.file}: {self.message}"


@dataclass(frozen=True)
class ExpertsData:
    """Результат чтения папки: корректные эксперты, все замечания и число найденных файлов."""
    experts: list[Expert]
    issues: list[Issue]
    files: int

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors
