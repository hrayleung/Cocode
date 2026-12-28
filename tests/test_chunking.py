"""How files are cut into searchable pieces."""

import re
import time
from pathlib import Path

import pytest

from cocode_mcp.chunking import chunk_file
from cocode_mcp.files import LANGUAGES


def pieces(path, text, max_chars):
    return chunk_file(path, text, max_chars)[0]


PYTHON = '''"""Billing."""

import decimal

LIMIT = 5


# Rounds half up.
@cached
def total(items):
    def add(a, b):
        return a + b
    return add(*items)


class Invoice:
    """An invoice."""

    currency = "EUR"

    def send(self, to: str) -> None:
        mail(to)

    def _void(self):
        self.gone = True


RATE = 2
'''


def by_symbol(chunks):
    return {chunk.symbol: chunk for chunk in chunks}


def test_functions_are_whole_and_keep_comments_and_decorators():
    total = by_symbol(pieces("billing.py", PYTHON, 3000))["total"]
    assert total.content.startswith("# Rounds half up.\n@cached\ndef total(items):")
    assert total.content.endswith("return add(*items)")
    assert (total.start_line, total.end_line) == (8, 13)


def test_nested_functions_stay_inside_their_parent():
    assert "add" not in by_symbol(pieces("billing.py", PYTHON, 3000))


def test_a_class_is_an_outline_and_its_methods_are_separate():
    chunks = by_symbol(pieces("billing.py", PYTHON, 3000))
    outline = chunks["Invoice"].content
    assert '"""An invoice."""' in outline and 'currency = "EUR"' in outline
    assert "    def send(self, to: str) -> None:" in outline
    assert "mail(to)" not in outline
    assert (
        chunks["Invoice.send"].content == "    def send(self, to: str) -> None:\n        mail(to)"
    )


def test_module_level_code_is_kept():
    modules = [c for c in pieces("billing.py", PYTHON, 3000) if c.kind == "module"]
    text = "\n".join(c.content for c in modules)
    assert "import decimal" in text and "LIMIT = 5" in text and "RATE = 2" in text


def test_long_functions_are_split_with_correct_lines():
    body = "\n".join(f"    step_{i} = compute({i}, 'some longer argument')" for i in range(200))
    text = f"import x\n\ndef long():\n{body}\n"
    parts = [c for c in pieces("a.py", text, 1000) if c.symbol == "long"]
    assert len(parts) > 5 and all(len(p.content) <= 1100 for p in parts)
    lines = text.split("\n")
    for part in parts:
        assert part.content.split("\n")[0].strip() == lines[part.start_line - 1].strip()
        assert part.content.split("\n")[-1].strip() == lines[part.end_line - 1].strip()


def test_markdown_sections_ignore_comments_in_code_blocks():
    text = f"# Guide\n\n{'intro ' * 80}\n\n## Install\n\n```bash\n# not a heading\npip install x\n```\n{'more ' * 90}\n"
    sections = pieces("docs/guide.md", text, 3000)
    assert [s.symbol for s in sections] == ["Guide", "Install"]
    assert sections[1].start_line == 5


def test_short_sections_are_joined():
    text = "".join(f"## Part {i}\n\nshort\n\n" for i in range(4))
    (only,) = pieces("notes.md", text, 3000)
    assert only.symbol == "Part 0" and "Part 3" in only.content


def test_rust_unit_tests_are_marked():
    text = "pub fn add(a: u8, b: u8) -> u8 { a + b }\n\nmod tests {\n    fn adds() { assert!(true) }\n}\n"
    flags = {c.symbol: c.is_test for c in pieces("src/lib.rs", text, 3000)}
    assert flags["add"] is False and flags["adds"] is True


@pytest.mark.parametrize("text", ["", "\n\n  \n", "}\n", "# only a comment\n"])
def test_trivial_files_do_not_fail(text):
    pieces("a.py", text, 3000)


def _real_files():
    root = Path(__file__).parent.parent
    packages = root / ".venv" / "lib"
    found = [p for d in ("src", "tests", "docs") for p in (root / d).rglob("*") if p.is_file()]
    found += [root / "README.md", root / "pyproject.toml"]
    found += list(packages.rglob("cocoindex/**/*.py"))[:80]
    return [p for p in found if p.suffix in LANGUAGES]


def test_no_line_of_real_code_is_lost():
    """Every line with a word on it must be in some chunk, whole or as part of a signature."""
    checked = 0
    for path in _real_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks = pieces(path.name, text, 3000)
        joined = re.sub(r"\s+", " ", "\n".join(f"{c.content}\n{c.signature}" for c in chunks))
        for line in text.split("\n"):
            if re.search(r"\w{3}", line):
                checked += 1
                assert re.sub(r"\s+", " ", line.strip()) in joined, f"{path}: {line!r}"
    assert checked > 5_000


def test_line_ranges_point_at_the_content():
    """What the agent is shown must match the file at those lines."""
    for path in _real_files():
        lines = path.read_text(encoding="utf-8", errors="replace").split("\n")
        chunks = pieces(path.name, "\n".join(lines), 3000)
        signatures = {chunk.signature for chunk in chunks}  # joined onto one line in outlines
        for chunk in chunks:
            assert 1 <= chunk.start_line <= chunk.end_line <= len(lines)
            for shown, row in zip(
                (chunk.content.split("\n")[0], chunk.content.split("\n")[-1]),
                (chunk.start_line, chunk.end_line),
                strict=True,
            ):
                if shown.strip() not in signatures:
                    assert shown.strip() == lines[row - 1].strip(), f"{path}:{row}"


def test_a_class_ends_where_its_last_method_ends():
    text = "class A:\n    x = 1\n\n    def f(self):\n        y = 2\n        return y\n\n\nZ = 1\n"
    outline = next(chunk for chunk in pieces("a.py", text, 3_000) if chunk.kind == "class")
    assert (outline.start_line, outline.end_line) == (1, 6)
    assert outline.content == "class A:\n    x = 1\n\n    def f(self):"


def test_data_written_as_text_is_cut_short():
    text = f'def icon():\n    return "{"iVBORw0KGgo+/" * 5_000}"\n\n\ndef after():\n    return 1\n'
    icon, after = pieces("a.py", text, 3_000)
    assert len(icon.content) < 120 and icon.content.endswith('..."')
    assert (after.symbol, after.start_line) == ("after", 5)


def test_text_without_a_place_to_split_is_split_anyway():
    """Services refuse texts over their limit, and Chinese has no spaces between words."""
    text = (
        "# Title\n\n"
        + "数据库连接池的大小决定了服务器可以同时处理多少个请求。" * 400
        + "\nlast line\n"
    )
    chunks = pieces("a.md", text, 1_000)
    assert max(len(chunk.content) for chunk in chunks) <= 1_000
    assert "".join(chunk.content for chunk in chunks).count("数") == 400
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 4


def test_a_code_span_with_three_ticks_is_not_a_fence():
    text = "# One\n\n```npm test``` runs it.\n\n" + "word " * 100
    text += "\n\n# Two\n\n```sh\n# not a heading\n```\n" + "word " * 100
    assert [chunk.symbol for chunk in pieces("a.md", text, 3_000)] == ["One", "Two"]


def test_a_huge_generated_file_takes_no_time():
    text = "\n".join(
        f"class C{n}:\n    def f{n}(self):\n        return {n}\n" for n in range(8_000)
    )
    started = time.perf_counter()
    assert len(pieces("generated.py", text, 3_000)) == 16_000
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("suffix", sorted(LANGUAGES))
def test_every_language_splits_a_long_file(suffix):
    text = "\n\n".join(f"line {n} of some text that belongs together" for n in range(300))
    chunks = pieces(f"a{suffix}", text, 1_000)
    assert len(chunks) > 5 and max(len(chunk.content) for chunk in chunks) <= 1_000
    assert (chunks[0].start_line, chunks[-1].end_line) == (1, 599)


def test_a_class_on_a_single_line_stays_whole():
    text = "struct Node { int value; Node(int v) : value(v) {} };\n"
    first = pieces("a.cpp", text, 3_000)[0]
    assert (first.kind, first.symbol, first.content) == ("class", "Node", text.strip())
