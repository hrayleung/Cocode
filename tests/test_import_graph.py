"""Import names resolve to files. 0.1 found 4 of the first 13 cases."""

import pytest

from cocode_mcp.imports import ImportGraph

from .test_imports_parsing import extract_imports_ast

FILES = """
src/a/one.py src/a/two.py src/a/__init__.py src/b/three.py src/b/__init__.py tests/test_one.py
web/app/page.tsx web/app/Card.tsx web/lib/api.ts web/lib/util.ts web/lib/index.ts web/src/theme.ts
src/lib.rs src/net/mod.rs src/net/tcp.rs src/util.rs src/net/tcp/frame.rs
inc/foo.h src/main.c other/foo.h
cmd/main.go internal/db/db.go internal/db/db_test.go internal/db/pool.go
packages/ui/src/ui/button.py packages/ui/tests/test_button.py
""".split()


@pytest.mark.parametrize(
    ("source", "code", "expected"),
    [
        # The 13 cases of the audit
        ("src/a/one.py", "import src.b.three", "src/b/three.py"),
        ("src/a/one.py", "from .two import x", "src/a/two.py"),
        ("src/a/one.py", "from ..b.three import x", "src/b/three.py"),
        ("src/a/one.py", "from src.b import three", "src/b/three.py"),
        ("web/lib/api.ts", "import u from './util'", "web/lib/util.ts"),
        ("web/lib/api.ts", "import u from '../lib/util'", "web/lib/util.ts"),
        ("web/lib/api.ts", "import u from './util.js'", "web/lib/util.ts"),
        ("web/app/page.tsx", "import { Card } from './Card'", "web/app/Card.tsx"),
        ("src/lib.rs", "mod util;", "src/util.rs"),
        ("src/net/mod.rs", "mod tcp;", "src/net/tcp.rs"),
        ("src/lib.rs", "use crate::util::helper;", "src/util.rs"),
        ("src/main.c", '#include "foo.h"', "inc/foo.h"),
        ("cmd/main.go", 'package main\nimport "ex.com/m/internal/db"', "internal/db/db.go"),
        # And what real projects add
        ("tests/test_one.py", "from a.two import x", "src/a/two.py"),
        ("src/a/one.py", "from . import two", "src/a/two.py"),
        (
            "packages/ui/tests/test_button.py",
            "from ui.button import B",
            "packages/ui/src/ui/button.py",
        ),
        ("web/app/page.tsx", "import { api } from '../lib'", "web/lib/index.ts"),
        ("web/app/page.tsx", "import theme from '@/theme'", "web/src/theme.ts"),
        ("src/net/tcp.rs", "use super::super::util;", "src/util.rs"),
        ("src/net/tcp.rs", "mod frame;", "src/net/tcp/frame.rs"),
        ("src/util.rs", "use crate::net::{tcp::Stream, Kind};", "src/net/tcp.rs"),
    ],
)
def test_resolution(source, code, expected):
    from cocode_mcp.files import get_language_from_file

    names = extract_imports_ast(code, get_language_from_file(source))
    graph = ImportGraph({**dict.fromkeys(FILES, ()), source: names}, go_module="ex.com/m")
    assert expected in graph.imports[source]
    assert source in graph.used_by[expected]


def test_outside_imports_find_nothing():
    imports = {
        "src/json.py": ["os"],
        "src/app.py": ["json", "requests", "fmt"],
        "context/c.go": ["fmt"],
        "cmd/m.go": ["context"],
    }
    assert not any(ImportGraph(imports).imports.values())


def test_neighbours_put_results_first_and_hubs_last():
    imports = {
        "app/main.py": ["app.config", "app.billing", "app.db"],
        "app/config.py": [],
        "app/billing.py": [],
        "app/db.py": [],
    }
    imports |= {f"app/part{n}.py": ["app.config"] for n in range(9)} | {
        "tests/test_main.py": ["app.main"]
    }
    graph = ImportGraph(imports)
    found, users = graph.neighbours("app/main.py", {"app/db.py"}, limit=3, tests=False)
    assert found == ["app/db.py", "app/billing.py", "app/config.py"] and users == []
    assert graph.neighbours("app/main.py", (), limit=3, tests=True)[1] == ["tests/test_main.py"]


@pytest.mark.parametrize(
    ("source", "name", "expected"),
    [
        ("web/app/page.tsx", "@/lib/", "web/lib/index.ts"),
        ("web/app/page.tsx", "../lib/", "web/lib/index.ts"),
        ("src/a/one.py", ".", "src/a/__init__.py"),
        ("src/a/one.py", "...src.b", "src/b/__init__.py"),
        ("src/a/one.py", "....src.b", None),  # above the project
        ("setup.py", ".src.a.two", "src/a/two.py"),
        ("setup.py", "src", None),  # a folder, but not a package
        ("src/util.rs", "super::super::super::util", "util.rs"),
    ],
)
def test_unusual_ways_to_name_a_file(source, name, expected):
    files = {**dict.fromkeys([*FILES, "util.rs"], ()), source: [name]}
    assert ImportGraph(files).imports[source] == ({expected} if expected else set())
