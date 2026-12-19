import re
import tomllib
from collections import Counter
from collections.abc import Collection
from pathlib import Path

from .model import COUNTS, STATUSES, Expert, ExpertsData, Issue, Side

FIELDS = {"name", "specialty", "status", "comment", "sides"}
PAIR = re.compile(r"(\d+)\s*[-–—]\s*(\d+)")
SEPARATORS = re.compile(r"[\s,;]+")


def parse_sides(text: str) -> tuple[list[Side], list[str]]:
    """Пары номеров «59-60» из текста (разделители — пробелы, запятые, точки с запятой) и нераспознанные фрагменты."""
    pairs = [(int(a), int(b)) for a, b in PAIR.findall(text)]
    garbage = [token for token in SEPARATORS.split(PAIR.sub(" ", text)) if token]
    return pairs, garbage


def _check_variant(
    count: int, text: object, edges: Collection[Side] | None, placeable: Collection[Side] | None,
) -> tuple[tuple[Side, ...], list[tuple[str, str]]]:
    """Стороны одного варианта и список (уровень, сообщение)."""
    prefix = f"вариант на {count} сторон: "
    if not isinstance(text, str):
        return (), [("error", prefix + 'ожидается строка вида """59-60 43-44""", а не ' + type(text).__name__)]
    pairs, garbage = parse_sides(text)
    problems: list[tuple[str, str]] = []
    if garbage:
        problems.append(("error", prefix + "не распознано: " + ", ".join(garbage) + " (сторона пишется как 59-60)"))
    if not pairs and not garbage:
        return (), []
    sides = [tuple(sorted(pair)) for pair in pairs]
    for a, b in sides:
        if a == b:
            problems.append(("error", prefix + f"сторона {a}-{b} соединяет пункт с самим собой"))
    repeated = sorted(side for side, n in Counter(sides).items() if n > 1)
    if repeated:
        problems.append(("error", prefix + "повторяются стороны " + ", ".join(f"{a}-{b}" for a, b in repeated)))
    unique = sorted(set(sides))
    if len(unique) != count and not garbage:
        problems.append(("error", prefix + f"указано {len(unique)} разных сторон, нужно {count}"))
    if edges is not None:
        missing = [s for s in unique if s not in edges]
        if missing:
            problems.append(("error", prefix + "в сети нет сторон " + ", ".join(f"{a}-{b}" for a, b in missing)))
        if placeable is not None:
            blocked = [s for s in unique if s in edges and s not in placeable]
            if blocked:
                problems.append((
                    "warning",
                    prefix + "новые азимуты на сторонах " + ", ".join(f"{a}-{b}" for a, b in blocked)
                    + " недопустимы (зона обрушений, короче минимума или азимут уже измерен)",
                ))
    return tuple(unique), problems


def read_expert(
    path: Path, edges: Collection[Side] | None = None, placeable: Collection[Side] | None = None,
) -> tuple[Expert | None, list[Issue]]:
    """Читает и проверяет файл эксперта; эксперт возвращается, только если в файле нет ошибок."""
    issues: list[Issue] = []

    def report(level: str, message: str) -> None:
        issues.append(Issue(path.name, level, message))

    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        report("error", f"некорректный TOML: {error}")
        return None, issues
    except (OSError, UnicodeDecodeError) as error:
        report("error", f"файл не прочитан (нужна кодировка UTF-8): {error}")
        return None, issues

    for key in sorted(set(raw) - FIELDS):
        report("warning", f"неизвестное поле «{key}» игнорируется")
    text_fields: dict[str, str] = {}
    for key in ("name", "specialty", "status", "comment"):
        value = raw.get(key, "")
        if not isinstance(value, str):
            report("error", f"поле «{key}» должно быть строкой")
            value = ""
        text_fields[key] = value.strip()
    for key in ("name", "specialty"):
        if not text_fields[key]:
            report("error", f"не заполнено поле «{key}»")
    status = text_fields["status"].lower()
    if status not in STATUSES:
        report("error", f"статус «{text_fields['status']}» недопустим, нужен один из: {', '.join(STATUSES)}")
    surname = text_fields["name"].split()[0].lower() if text_fields["name"] else ""
    if surname and path.stem.split("_")[0].lower() != surname:
        report("warning", f"имя файла не совпадает с фамилией «{surname}»")

    section = raw.get("sides", {})
    if not isinstance(section, dict):
        report("error", "секция [sides] должна быть таблицей с ключами 5, 10, 15")
        section = {}
    for key in sorted(set(section) - {str(c) for c in COUNTS}):
        report("error", f"в [sides] недопустимый ключ «{key}», нужны: {', '.join(map(str, COUNTS))}")
    sides: dict[int, tuple[Side, ...]] = {}
    for count in COUNTS:
        sides[count], problems = _check_variant(count, section.get(str(count), ""), edges, placeable)
        for level, message in problems:
            report(level, message)
    if not any(sides.values()):
        report("warning", "ни один вариант не заполнен")

    if any(issue.level == "error" for issue in issues):
        return None, issues
    expert = Expert(path.stem, text_fields["name"], text_fields["specialty"], status, text_fields["comment"], sides)
    return expert, issues


def load_experts(
    folder: Path, edges: Collection[Side] | None = None, placeable: Collection[Side] | None = None,
) -> ExpertsData:
    """Читает все `*.toml` папки, кроме файлов с именем, начинающимся с «_» (шаблон), и проверяет их."""
    if not folder.is_dir():
        return ExpertsData([], [Issue(folder.name, "error", "папка с оценками экспертов не найдена")], 0)
    paths = sorted(p for p in folder.glob("*.toml") if not p.name.startswith("_"))
    if not paths:
        return ExpertsData([], [Issue(folder.name, "error", "в папке нет файлов экспертов")], 0)
    experts: list[Expert] = []
    issues: list[Issue] = []
    seen: dict[str, str] = {}
    for path in paths:
        expert, found = read_expert(path, edges, placeable)
        issues += found
        if expert is None:
            continue
        key = " ".join(expert.name.lower().split())
        if key in seen:
            issues.append(Issue(path.name, "error", f"эксперт «{expert.name}» уже есть в файле {seen[key]}"))
            continue
        seen[key] = path.name
        experts.append(expert)
    return ExpertsData(experts, issues, len(paths))
