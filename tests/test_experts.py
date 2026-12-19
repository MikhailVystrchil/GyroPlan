from pathlib import Path

import pytest

from src.experts import COUNTS, STATUSES, format_stats, load_experts, parse_sides, read_expert, summarize

EDGES = {(a, a + 1) for a in range(1, 30)}
PLACEABLE = EDGES - {(25, 26)}


def sides_text(n, start=1):
    return " ".join(f"{a}-{a + 1}" for a in range(start, start + n))


def write(folder: Path, stem: str, name="Иванов Иван Иванович", status="инженер", specialty="Маркшейдерское дело",
          s5=None, s10=None, s15=None, extra="") -> Path:
    s5 = sides_text(5) if s5 is None else s5
    path = folder / f"{stem}.toml"
    path.write_text(
        f'name = "{name}"\nspecialty = "{specialty}"\nstatus = "{status}"\n{extra}\n[sides]\n'
        f'5 = """{s5}"""\n10 = """{sides_text(10) if s10 is None else s10}"""\n15 = """{s15 or ""}"""\n',
        encoding="utf-8",
    )
    return path


def messages(issues, level=None):
    return [i.message for i in issues if level is None or i.level == level]


def test_parse_sides_accepts_all_separators_and_dashes():
    text = "59-60, 43–44;77 — 78\n 54-55\t27-28"
    assert parse_sides(text) == ([(59, 60), (43, 44), (77, 78), (54, 55), (27, 28)], [])
    assert parse_sides("59-60 61 7-x") == ([(59, 60)], ["61", "7-x"])
    assert parse_sides("  \n ") == ([], [])


def test_valid_expert(tmp_path):
    expert, issues = read_expert(write(tmp_path, "Иванов"), EDGES, PLACEABLE)
    assert expert and not issues
    assert expert.status == "инженер" and len(expert.sides[5]) == 5 and len(expert.sides[10]) == 10 and expert.sides[15] == ()
    assert expert.gave(5) and not expert.gave(15)


def test_pairs_are_normalized(tmp_path):
    expert, _ = read_expert(write(tmp_path, "Иванов", s5="3-2 5-4 1-2 7-6 9-8"), EDGES, PLACEABLE)
    assert expert.sides[5] == ((1, 2), (2, 3), (4, 5), (6, 7), (8, 9))


def test_wrong_count_duplicates_and_garbage(tmp_path):
    _, issues = read_expert(write(tmp_path, "Иванов", s5="1-2 2-3 3-4"), EDGES)
    assert any("указано 3 разных сторон, нужно 5" in m for m in messages(issues, "error"))
    _, issues = read_expert(write(tmp_path, "Иванов", s5="1-2 2-1 3-4 4-5 5-6 6-7"), EDGES)
    assert any("повторяются" in m for m in messages(issues, "error"))
    _, issues = read_expert(write(tmp_path, "Иванов", s5="1-2 2-3 3-4 4-5 5 6"), EDGES)
    assert any("не распознано: 5, 6" in m for m in messages(issues, "error"))
    _, issues = read_expert(write(tmp_path, "Иванов", s5="1-1 2-3 3-4 4-5 5-6"), EDGES)
    assert any("с самим собой" in m for m in messages(issues, "error"))


def test_missing_sides_are_errors_and_blocked_sides_warnings(tmp_path):
    expert, issues = read_expert(write(tmp_path, "Иванов", s5="1-2 2-3 3-4 4-5 40-41"), EDGES, PLACEABLE)
    assert expert is None and any("в сети нет сторон 40-41" in m for m in messages(issues, "error"))
    expert, issues = read_expert(write(tmp_path, "Иванов", s5="1-2 2-3 3-4 4-5 25-26"), EDGES, PLACEABLE)
    assert expert and any("25-26" in m and "недопустимы" in m for m in messages(issues, "warning"))


def test_structure_errors(tmp_path):
    bad_toml = tmp_path / "Плохой.toml"
    bad_toml.write_text("name = ", encoding="utf-8")
    assert read_expert(bad_toml)[0] is None
    assert any("некорректный TOML" in m for m in messages(read_expert(bad_toml)[1]))
    _, issues = read_expert(write(tmp_path, "Иванов", status="доцент"))
    assert any("статус" in m for m in messages(issues, "error"))
    _, issues = read_expert(write(tmp_path, "Иванов", name="", specialty=""))
    assert len([m for m in messages(issues, "error") if "не заполнено" in m]) == 2
    path = tmp_path / "Петров.toml"
    path.write_text('name = "Петров П."\nspecialty = "М"\nstatus = "студент"\n[sides]\n7 = "1-2"\n5 = [[1, 2]]\n', encoding="utf-8")
    _, issues = read_expert(path)
    assert any("недопустимый ключ «7»" in m for m in messages(issues, "error"))
    assert any("ожидается строка" in m for m in messages(issues, "error"))


def test_warnings_for_file_name_unknown_field_and_empty(tmp_path):
    path = tmp_path / "Сидоров.toml"
    path.write_text('name = "Петров Пётр"\nspecialty = "М"\nstatus = "КТН"\nrating = 5\n', encoding="utf-8")
    expert, issues = read_expert(path)
    assert expert and expert.status == "ктн"
    warnings = messages(issues, "warning")
    assert any("не совпадает с фамилией" in m for m in warnings)
    assert any("неизвестное поле «rating»" in m for m in warnings)
    assert any("ни один вариант не заполнен" in m for m in warnings)


def test_folder_level_checks(tmp_path):
    assert load_experts(tmp_path / "нет").errors[0].message.startswith("папка")
    assert "нет файлов" in load_experts(tmp_path).errors[0].message
    (tmp_path / "_шаблон.toml").write_text("мусор", encoding="utf-8")
    assert "нет файлов" in load_experts(tmp_path).errors[0].message
    write(tmp_path, "Иванов")
    write(tmp_path, "Иванов_2")
    data = load_experts(tmp_path, EDGES, PLACEABLE)
    assert data.files == 2 and len(data.experts) == 1 and not data.ok
    assert any("уже есть в файле Иванов.toml" in i.message for i in data.errors)


def tally(given):
    """Число экспертов по всем статусам из STATUSES (нули для отсутствующих)."""
    return {status: given.get(status, 0) for status in STATUSES}


def test_statistics(tmp_path):
    write(tmp_path, "Иванов", status="студент", s5="1-2 2-3 3-4 4-5 5-6", s10="")
    write(tmp_path, "Петров", name="Петров Пётр", status="инженер", s5="1-2 2-3 3-4 4-5 6-7", s10=sides_text(10))
    write(tmp_path, "Сидоров", name="Сидоров Сидор", status="ктн", specialty="Геодезия", s5="1-2 2-3 3-4 4-5 6-7", s10="", s15=sides_text(15))
    data = load_experts(tmp_path, EDGES)
    assert data.ok
    stats = summarize(data.experts, top=3)
    assert stats.total == 3 and stats.by_status == tally({"студент": 1, "инженер": 1, "ктн": 1})
    assert stats.by_specialty == {"Маркшейдерское дело": 2, "Геодезия": 1}
    assert stats.gave[5] == tally({"студент": 1, "инженер": 1, "ктн": 1})
    assert stats.gave[10] == tally({"инженер": 1}) and stats.gave[15]["ктн"] == 1
    assert stats.popular[5][0] == ((1, 2), 3) and len(stats.popular[5]) == 3
    assert stats.unique_sides[5] == 6
    assert stats.agreement[5] == pytest.approx((4 / 6 + 4 / 6 + 1.0) / 3) and stats.agreement[10] is None
    assert set(stats.agreement) == set(COUNTS)


def test_format_stats(tmp_path):
    write(tmp_path, "Иванов", status="студент", s10="")
    write(tmp_path, "Петров", name="Петров Пётр", status="инженер")
    lines = format_stats(summarize(load_experts(tmp_path, EDGES).experts, top=2))
    people = ", ".join(f"{status} — {n}" for status, n in tally({"студент": 1, "инженер": 1}).items())
    gave = ", ".join(f"{status} {n}" for status, n in tally({"студент": 1, "инженер": 1}).items())
    assert lines[0] == f"Экспертов: 2 ({people})"
    assert lines[1] == "Специальности: Маркшейдерское дело — 2"
    assert lines[2].startswith(f"Вариант на 5 сторон: дали 2 из 2 ({gave}); различных сторон 5; согласованность")
    assert "1.00" in lines[2] and "—" in lines[4]
    assert lines[3] == "  чаще всего выбирали: 1-2 (2), 2-3 (2)"
