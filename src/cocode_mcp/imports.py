"""Which files import or use which, worked out from the raw names stored in the index.

This runs after every edit, for all files of the project at once. So paths are plain strings here:
pathlib would take most of a second for 3,000 files.
"""

from __future__ import annotations

import math
import posixpath
import sys
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping, Sequence

from .files import categorize_file, get_language_from_file

_JS_ENDINGS = (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts", ".mjs", ".cjs", ".vue", ".svelte")
_MAX_PACKAGE_FILES = 8  # a Go import names a folder; link to this many of its files


class ImportGraph:
    """Links between the files of one repository."""

    def __init__(
        self,
        imports: Mapping[str, Sequence[str]],
        go_module: str = "",
        swift_types: Mapping[str, str] | None = None,  # name -> the file that defines it
    ) -> None:
        resolver = _Resolver(imports, go_module, swift_types or {})
        self.imports: dict[str, set[str]] = {}
        self.used_by: dict[str, set[str]] = defaultdict(set)
        for source, names in imports.items():
            targets = resolver.targets(source, names) - {source}
            self.imports[source] = targets
            for target in targets:
                self.used_by[target].add(source)

    def neighbours(
        self, path: str, shown: Collection[str], limit: int, *, tests: bool
    ) -> tuple[list[str], list[str]]:
        """Files this one imports, and files that use it: other results first, hubs last."""

        def pick(paths: Collection[str]) -> list[str]:
            wanted = [p for p in paths if tests or categorize_file(p) != "test"]
            return sorted(wanted, key=lambda p: (p not in shown, self._popularity(p), p))[:limit]

        return pick(self.imports.get(path, ())), pick(self.used_by.get(path, ()))

    def _popularity(self, path: str) -> int:
        return round(math.log2(1 + len(self.used_by.get(path, ()))))


class _Resolver:
    """Finds the files that imports refer to. Those from outside the repository find nothing."""

    def __init__(
        self, paths: Collection[str], go_module: str, swift_types: Mapping[str, str]
    ) -> None:
        self._paths = set(paths)
        self._go_module = go_module
        self._swift_types = swift_types
        self._by_name: dict[str, list[str]] = defaultdict(list)
        self._go_folders: dict[str, list[str]] = defaultdict(list)
        # Name of a Python module or package -> folders that have one of that name
        self._homes: dict[str, set[str]] = defaultdict(set)
        for path in sorted(self._paths):
            folder, name = posixpath.split(path)
            self._by_name[name].append(path)
            if path.endswith(".go") and not path.endswith("_test.go"):
                self._go_folders[folder].append(path)
            elif path.endswith((".py", ".pyi")):
                self._homes[name.partition(".")[0]].add(folder)
                for up in _with_parents(folder):
                    self._homes[posixpath.basename(up)].add(posixpath.dirname(up))
        self._known: dict[tuple[str | None, str, str], list[str]] = {}

    def targets(self, source: str, names: Sequence[str]) -> set[str]:
        match language := get_language_from_file(source):
            case "python":
                find, place = self._python, posixpath.dirname(source)
            case "javascript" | "typescript" | "tsx":
                find, place = self._javascript, posixpath.dirname(source)
            case "rust":
                find, place = self._rust, source
            case "go":
                find, place = self._go, ""  # means the same everywhere
            case "c" | "cpp":
                find, place = self._c, source
            case "swift":
                find, place = self._swift, ""
            case _:
                return set()
        found: set[str] = set()
        for name in names:
            key = (language, place, name)
            if key not in self._known:  # files of one folder mostly import the same things
                self._known[key] = find(place, name)
            found.update(self._known[key])
        return found

    def _first(self, *candidates: str) -> list[str]:
        return next(([path] for path in candidates if path in self._paths), [])

    def _python(self, folder: str, name: str) -> list[str]:
        module = name.lstrip(".")
        dots = len(name) - len(module)
        if dots:
            bases = [posixpath.normpath(posixpath.join(folder, *[".."] * (dots - 1)))]
        else:
            top = module.partition(".")[0]
            if top in sys.stdlib_module_names:
                return []
            # Any folder above may be the root that packages are imported from
            homes = self._homes.get(top, ())
            both = (b for up in _with_parents(folder, root=True) for b in (up, _join(up, "src")))
            bases = [base for base in both if base in homes]
        for base in bases:
            stem = _join("" if base == "." else base, module.replace(".", "/"))
            if found := self._first(f"{stem}.py", _join(stem, "__init__.py"), f"{stem}.pyi"):
                return found
        return []

    def _javascript(self, folder: str, name: str) -> list[str]:
        if name.startswith("."):
            bases = [posixpath.normpath(posixpath.join(folder, name))]
        elif name.startswith(("@/", "~/")):  # the usual alias for the project's source folder
            ups = _with_parents(folder, root=True)
            both = (base for up in ups for base in (_join(up, "src"), up))
            bases = [posixpath.normpath(_join(base, name[2:])) for base in both]
        else:
            return []
        for base in bases:
            stem, ending = posixpath.splitext(base)
            candidates = [base, *(base + e for e in _JS_ENDINGS)]
            if ending in {".js", ".jsx", ".mjs", ".cjs"}:  # TypeScript imports name the output file
                candidates += [stem + e for e in _JS_ENDINGS]
            candidates += [f"{base}/index{e}" for e in _JS_ENDINGS]
            if found := self._first(*candidates):
                return found
        return []

    def _rust(self, source: str, name: str) -> list[str]:
        folder, file = posixpath.split(source)
        parts = name.split("::")
        if parts[0] == "crate":
            ups = _with_parents(folder, root=True)
            base = next((up for up in ups if self._is_crate_root(up)), "src")
            parts = parts[1:]
        else:
            # Submodules of a/b.rs live in a/b/, those of a/mod.rs in a/
            base = folder if file in {"lib.rs", "main.rs", "mod.rs"} else source[: -len(".rs")]
            while parts and parts[0] in {"self", "super"}:
                base = posixpath.dirname(base) if parts[0] == "super" else base
                parts = parts[1:]
        for length in range(len(parts), 0, -1):  # the last parts may be items inside a module
            stem = _join(base, "/".join(parts[:length]))
            if found := self._first(f"{stem}.rs", f"{stem}/mod.rs"):
                return found
        return []

    def _is_crate_root(self, folder: str) -> bool:
        return any(_join(folder, name) in self._paths for name in ("lib.rs", "main.rs"))

    def _go(self, _place: str, name: str) -> list[str]:
        if self._go_module and f"{name}/".startswith(f"{self._go_module}/"):
            folder = name[len(self._go_module) :].strip("/")
            return self._go_folders.get(folder, [])[:_MAX_PACKAGE_FILES]
        parts = name.split("/")
        if "." in parts[0]:  # a nested module: match the longest folder the import ends with
            for start in range(1, len(parts)):
                if files := self._go_folders.get("/".join(parts[start:])):
                    return files[:_MAX_PACKAGE_FILES]
        return []

    def _c(self, source: str, name: str) -> list[str]:
        folder = posixpath.dirname(source)
        if found := self._first(posixpath.normpath(posixpath.join(folder, name))):
            return found
        matches = [
            path
            for path in self._by_name.get(posixpath.basename(name), ())
            if f"/{path}".endswith(f"/{name}")
        ]
        nearest = sorted(matches, key=lambda p: -len(posixpath.commonprefix([p, source])))
        return nearest[:1]

    def _swift(self, _place: str, name: str) -> list[str]:
        return [self._swift_types[name]] if name in self._swift_types else []


def _join(folder: str, rest: str) -> str:
    return f"{folder}/{rest}" if folder and rest else folder or rest


def _with_parents(folder: str, *, root: bool = False) -> Iterator[str]:
    """a/b/c, a/b, a, and with root also the project itself."""
    while folder:
        yield folder
        folder = posixpath.dirname(folder)
    if root:
        yield ""
