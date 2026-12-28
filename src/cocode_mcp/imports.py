"""Which files import which, worked out from the raw import names stored in the index."""

from __future__ import annotations

import math
import posixpath
import sys
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import PurePosixPath

from .files import categorize_file, get_language_from_file

_JS_ENDINGS = (".ts", ".tsx", ".js", ".jsx", ".mts", ".cts", ".mjs", ".cjs", ".vue", ".svelte")
_MAX_PACKAGE_FILES = 8  # a Go import names a folder; link to this many of its files


class ImportGraph:
    """Links between the files of one repository."""

    def __init__(self, imports: Mapping[str, Sequence[str]], go_module: str = "") -> None:
        resolver = _Resolver(imports, go_module)
        self.imports: dict[str, set[str]] = {}
        self.used_by: dict[str, set[str]] = defaultdict(set)
        for source, names in imports.items():
            targets = {target for name in names for target in resolver.resolve(source, name)}
            targets.discard(source)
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
    """Finds the file an import refers to. Imports from outside the repository find nothing."""

    def __init__(self, paths: Collection[str], go_module: str) -> None:
        self._paths = set(paths)
        self._go_module = go_module
        self._by_name: dict[str, list[str]] = defaultdict(list)
        self._go_folders: dict[str, list[str]] = defaultdict(list)
        for path in sorted(self._paths):
            self._by_name[posixpath.basename(path)].append(path)
            if path.endswith(".go") and not path.endswith("_test.go"):
                self._go_folders[posixpath.dirname(path)].append(path)

    def resolve(self, source: str, name: str) -> list[str]:
        match get_language_from_file(source):
            case "python":
                return self._python(source, name)
            case "javascript" | "typescript" | "tsx":
                return self._javascript(source, name)
            case "rust":
                return self._rust(source, name)
            case "go":
                return self._go(name)
            case "c" | "cpp":
                return self._c(source, name)
        return []

    def _first(self, *candidates: str) -> list[str]:
        return next(([path] for path in candidates if path in self._paths), [])

    def _python(self, source: str, name: str) -> list[str]:
        module = name.lstrip(".")
        dots = len(name) - len(module)
        folder = PurePosixPath(source).parent
        if dots:
            bases = [folder.joinpath(*[".."] * (dots - 1))]
        elif module.partition(".")[0] in sys.stdlib_module_names:
            return []
        else:  # any folder above may be the root that packages are imported from
            bases = [base for up in (folder, *folder.parents) for base in (up, up / "src")]
        for base in bases:
            stem = posixpath.normpath(
                base.joinpath(*module.split(".") if module else ()).as_posix()
            )
            stem = "" if stem == "." else stem
            package = posixpath.join(stem, "__init__.py")
            if found := self._first(f"{stem}.py", package, f"{stem}.pyi"):
                return found
        return []

    def _javascript(self, source: str, name: str) -> list[str]:
        folder = PurePosixPath(source).parent
        if name.startswith("."):
            bases = [posixpath.normpath((folder / name).as_posix())]
        elif name.startswith(("@/", "~/")):  # the usual alias for the project's source folder
            ups = (folder, *folder.parents)
            bases = [(base / name[2:]).as_posix() for up in ups for base in (up / "src", up)]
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
        file = PurePosixPath(source)
        # Submodules of a/b.rs live in a/b/, those of a/mod.rs in a/
        inside = (
            file.parent if file.name in {"lib.rs", "main.rs", "mod.rs"} else file.with_suffix("")
        )
        parts = name.split("::")
        if parts[0] == "crate":
            base = next(
                (up for up in file.parents if self._is_crate_root(up)), PurePosixPath("src")
            )
            parts = parts[1:]
        else:
            base = inside
            while parts and parts[0] in {"self", "super"}:
                base = base.parent if parts[0] == "super" else base
                parts = parts[1:]
        for length in range(len(parts), 0, -1):  # the last parts may be items inside a module
            stem = base.joinpath(*parts[:length]).as_posix()
            if found := self._first(f"{stem}.rs", f"{stem}/mod.rs"):
                return found
        return []

    def _is_crate_root(self, folder: PurePosixPath) -> bool:
        return any((folder / name).as_posix() in self._paths for name in ("lib.rs", "main.rs"))

    def _go(self, name: str) -> list[str]:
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
