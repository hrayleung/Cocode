"""Functions, classes and imports, read from a tree-sitter syntax tree.

Parsing and matching happen inside tree-sitter's prebuilt C libraries. Python only looks at the
few nodes that matter, so nothing here needs compiling.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_go
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_rust
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser, Query, QueryCursor, Tree

from .files import categorize_file

MAX_SIGNATURE = 300

_GRAMMARS = {
    "python": tree_sitter_python.language,
    "go": tree_sitter_go.language,
    "rust": tree_sitter_rust.language,
    "c": tree_sitter_c.language,
    "cpp": tree_sitter_cpp.language,
    "javascript": tree_sitter_javascript.language,
    "typescript": tree_sitter_typescript.language_typescript,
    "tsx": tree_sitter_typescript.language_tsx,
}

# Syntax node -> kind of symbol.
_KINDS = {
    "function_definition": "function",  # Python, C, C++
    "class_definition": "class",  # Python
    "function_declaration": "function",  # Go, JS, TS
    "generator_function_declaration": "function",
    "method_declaration": "method",  # Go
    "type_spec": "class",  # Go
    "function_item": "function",  # Rust
    "struct_item": "class",
    "enum_item": "class",
    "trait_item": "interface",
    "class_declaration": "class",  # JS, TS
    "abstract_class_declaration": "class",
    "method_definition": "method",
    "interface_declaration": "interface",
    "type_alias_declaration": "type",
    "enum_declaration": "enum",
    "class_specifier": "class",  # C++
    "struct_specifier": "class",  # C, C++
}

_JS_DEFINITIONS = """[
    (function_declaration) (generator_function_declaration) (class_declaration)
    (method_definition)
    (variable_declarator value: [(arrow_function) (function_expression) (generator_function)])
] @def"""
_TS_DEFINITIONS = (
    _JS_DEFINITIONS
    + """[
    (abstract_class_declaration) (interface_declaration) (type_alias_declaration)
    (enum_declaration)
] @def"""
)
_JS_IMPORTS = """
(import_statement source: (string) @path)
(export_statement source: (string) @path)
((call_expression function: (identifier) @_name arguments: (arguments . (string) @path))
    (#eq? @_name "require"))
(call_expression function: (import) arguments: (arguments . (string) @path))
"""
_C_IMPORTS = "(preproc_include path: [(string_literal) (system_lib_string)] @path)"

_DEFINITIONS = {
    "python": "[(function_definition) (class_definition)] @def",
    "go": "[(function_declaration) (method_declaration) (type_spec)] @def",
    "rust": "[(function_item) (struct_item) (enum_item) (trait_item)] @def",
    "c": "[(function_definition) (struct_specifier body: (_))] @def",
    "cpp": "[(function_definition) (class_specifier body: (_)) (struct_specifier body: (_))] @def",
    "javascript": _JS_DEFINITIONS,
    "typescript": _TS_DEFINITIONS,
    "tsx": _TS_DEFINITIONS,
}
_IMPORTS = {
    "python": "[(import_statement) (import_from_statement)] @statement",
    "go": "(import_spec path: (_) @path)",
    "rust": "[(use_declaration) (mod_item) (extern_crate_declaration)] @statement",
    "c": _C_IMPORTS,
    "cpp": _C_IMPORTS,
    "javascript": _JS_IMPORTS,
    "typescript": _JS_IMPORTS,
    "tsx": _JS_IMPORTS,
}

# Nodes that wrap a definition and belong to it: decorators, 'export', 'const', 'template<>'.
_WRAPPERS = {
    "decorated_definition",
    "export_statement",
    "lexical_declaration",
    "variable_declaration",
    "type_declaration",
    "template_declaration",
}
_BARE_DECLARATORS = {"reference_declarator", "parenthesized_declarator", "attributed_declarator"}
_RUST_TYPES = {"reference_type", "generic_type", "scoped_type_identifier"}
_COMMENTS = {"comment", "line_comment", "block_comment"}
_CLASS_LIKE = {
    "class_definition",
    "class_declaration",
    "abstract_class_declaration",
    "class_specifier",
    "struct_specifier",
    "impl_item",
    "trait_item",
}
_FUNCTION_LIKE = {
    "function_definition",
    "function_declaration",
    "function_item",
    "method_definition",
    "method_declaration",
    "arrow_function",
    "function_expression",
}


@dataclass
class Symbol:
    """A named piece of code. Lines are 1-based and inclusive, and cover decorators."""

    symbol_name: str
    symbol_type: str
    line_start: int
    line_end: int
    signature: str
    docstring: str | None = None
    parent_symbol: str | None = None
    visibility: str = "public"
    category: str = "implementation"


@lru_cache
def _language(name: str) -> Language:
    return Language(_GRAMMARS[name]())


@lru_cache
def _query(name: str, source: str) -> Query:
    return Query(_language(name), source)


@lru_cache(maxsize=2)  # symbols and imports are read one after the other from the same file
def _tree(code: str, language: str) -> Tree:
    return Parser(_language(language)).parse(code.encode("utf-8", "replace"))


def _find(code: str, language: str, source: str, capture: str) -> list[Node]:
    captures = QueryCursor(_query(language, source)).captures(_tree(code, language).root_node)
    return sorted(captures.get(capture, []), key=lambda node: node.start_byte)


def _text(node: Node | None) -> str:
    return node.text.decode("utf-8", "replace").strip() if node and node.text else ""


def is_language_supported(language: str) -> bool:
    """Whether files in this language are parsed into symbols."""
    return language in _GRAMMARS


# --- Symbols ----------------------------------------------------------------------------------


def extract_symbols(content: str, language: str, filename: str) -> list[Symbol]:
    """Return every function, class, method and type in a file, in source order."""
    if language == "typescript" and filename.lower().endswith(".tsx"):
        language = "tsx"
    if language == "c" and filename.lower().endswith(".h"):
        language = "cpp"  # may be either, and C++ includes C
    if language not in _GRAMMARS or not content.strip():
        return []
    in_test_file = categorize_file(filename) == "test"
    symbols = []
    for node in _find(content, language, _DEFINITIONS[language], "def"):
        name = _name(node)
        if not name:
            continue
        outer = _outer(node)
        owner = _owner(node)
        kind = _kind(node, name)
        in_test = in_test_file or _is_test(node, name, language)
        symbols.append(
            Symbol(
                symbol_name=name,
                symbol_type="method" if owner and kind == "function" else kind,
                line_start=_first_line(outer),
                line_end=outer.end_point.row + 1,
                signature=_signature(node, outer),
                docstring=_docstring(node, outer, language),
                parent_symbol=owner,
                visibility=_visibility(node, name, language),
                category="test" if in_test else "implementation",
            )
        )
    return symbols


def _name(node: Node) -> str:
    if name := node.child_by_field_name("name"):
        return _unwrapped(name)[1]
    if node.child_by_field_name("declarator"):
        return _declared(node)[1]
    return ""  # struct { int x; } point;


def _declared(node: Node) -> tuple[str, str]:
    """Class and name of a C or C++ function: 'T& Box<T>::get()' declares ('Box', 'get').

    The name is buried in the declarators for what the function returns.
    """
    inner = node.child_by_field_name("declarator")
    while inner and inner.type != "operator_cast":
        node = inner
        inner = node.child_by_field_name("declarator")
        if inner is None and node.type in _BARE_DECLARATORS and node.named_children:
            inner = node.named_children[-1]
    return _unwrapped(inner or node)


def _unwrapped(name: Node) -> tuple[str, str]:
    """Class and plain name, without what C++ adds: 'outer::Box<int>::get<T>' is ('Box', 'get')."""
    owner = ""
    while name.type == "qualified_identifier" and (inner := name.child_by_field_name("name")):
        owner = re.split(r"[<\s]", _text(name.child_by_field_name("scope")))[0]
        name = inner
    if name.type in {"template_type", "template_function", "template_method"}:
        name = name.child_by_field_name("name") or name
    if name.type == "operator_cast":
        return owner, f"operator {_text(name.child_by_field_name('type'))}"
    return owner, " ".join(_text(name).split())


def _kind(node: Node, name: str) -> str:
    if node.type == "variable_declarator":
        if re.match(r"use([A-Z]|$)", name):
            return "hook"
        return "component" if name[0].isupper() else "function"
    if node.type == "type_spec":
        inner = node.child_by_field_name("type")
        return "interface" if inner and inner.type == "interface_type" else "class"
    return _KINDS[node.type]


def _outer(node: Node) -> Node:
    """Widen a definition to the statement around it, unless that statement holds several."""
    while (parent := node.parent) and parent.type in _WRAPPERS:
        siblings = [child for child in parent.named_children if child.type == node.type]
        if len(siblings) > 1:
            break
        node = parent
    return node


def _first_line(outer: Node) -> int:
    """First line of a definition, with what sits beside it in the tree.

    That is Rust's attributes, and the decorators of TypeScript methods.
    """
    row = outer.start_point.row
    previous = outer.prev_named_sibling
    while previous and previous.type in {"attribute_item", "decorator"}:
        row = previous.start_point.row
        previous = previous.prev_named_sibling
    return row + 1


def _owner(node: Node) -> str | None:
    """Name of the class, impl block or receiver a function belongs to."""
    if receiver := node.child_by_field_name("receiver"):  # Go: func (u *User) Name()
        names = [n for n in _walk(receiver) if n.type == "type_identifier"]
        return _text(names[0]) if names else None
    if node.child_by_field_name("declarator") and (owner := _declared(node)[0]):
        return owner  # C++: void Foo::bar()
    parent = node.parent
    while parent:
        if parent.type in _CLASS_LIKE:
            if parent.type == "impl_item":  # Rust: impl Shape for &shapes::Point<T>
                name = parent.child_by_field_name("type")
                while name and name.type in _RUST_TYPES:
                    name = name.child_by_field_name("type") or name.child_by_field_name("name")
                return _text(name) or None
            name = parent.child_by_field_name("name")
            return _unwrapped(name)[1] if name else None
        if parent.type in _FUNCTION_LIKE:
            return None
        parent = parent.parent
    return None


def _walk(node: Node) -> Iterator[Node]:
    yield node
    for child in node.named_children:
        yield from _walk(child)


def _signature(node: Node, outer: Node) -> str:
    """Everything before the body, on one line."""
    start = node
    while start != outer and start.parent and start.parent.type != "decorated_definition":
        start = start.parent
    body = node.child_by_field_name("body")
    if body is None and (value := node.child_by_field_name("value")):
        body = value.child_by_field_name("body")
    if body is None:
        text = _text(start).split("{")[0]
    else:
        # Python's ':' comes before the body and may be followed by a comment
        colon = next(
            (c for c in node.children if c.type == ":" and c.end_byte <= body.start_byte), None
        )
        end = colon.end_byte if colon else body.start_byte
        text = (start.text or b"")[: end - start.start_byte].decode("utf-8", "replace")
    return " ".join(text.split())[:MAX_SIGNATURE].rstrip(" {")


def _docstring(node: Node, outer: Node, language: str) -> str | None:
    if language == "python" and (body := node.child_by_field_name("body")):
        first = body.named_children[0] if body.named_children else None
        if first and first.type == "expression_statement":
            first = first.named_children[0] if first.named_children else None
        if first and first.type == "string":
            return re.sub(
                r"""^[a-zA-Z]*("{3}|'{3}|"|')|("{3}|'{3}|"|')$""", "", _text(first)
            ).strip()
    lines: list[str] = []
    row = _first_line(outer) - 1
    previous = outer.prev_named_sibling
    while previous and (previous.type in _COMMENTS or previous.type == "attribute_item"):
        if previous.type in _COMMENTS:
            # Rust's doc comments end at the start of the next line
            if row - previous.end_point.row > 1 or _text(previous).startswith("#!"):
                break
            lines.insert(0, _strip_comment(_text(previous)))
            row = previous.start_point.row
        previous = previous.prev_named_sibling
    return "\n".join(lines).strip() or None


def _strip_comment(text: str) -> str:
    text = re.sub(r"^/\*+|\*+/$", "", text)
    return "\n".join(
        re.sub(r"^\s*(//+!?|#+|\*)\s?", "", line).rstrip() for line in text.splitlines()
    )


def _visibility(node: Node, name: str, language: str) -> str:
    if language == "python":
        if name.startswith("__") and not name.endswith("__"):
            return "private"
        return "internal" if name.startswith("_") else "public"
    if language == "go":
        return "public" if name[0].isupper() else "internal"
    if language == "rust":
        public = any(child.type == "visibility_modifier" for child in node.children)
        return "public" if public else "private"
    return "public"


def _is_test(node: Node, name: str, language: str) -> bool:
    if language == "python":
        return name.startswith("test_")
    if language == "go":
        return bool(re.match(r"(Test|Benchmark|Fuzz|Example)([A-Z_]|$)", name))
    if language == "rust":  # unit tests live beside the code, in 'mod tests'
        parent = node.parent
        while parent:
            if parent.type == "mod_item" and _text(parent.child_by_field_name("name")) == "tests":
                return True
            parent = parent.parent
    return False


# --- Imports ----------------------------------------------------------------------------------


def extract_imports_ast(content: str, language: str) -> list[str]:
    """Return what a file imports, without duplicates.

    Python's ``from a import b`` gives both ``a`` and ``a.b``, because ``b`` may be a module.
    Rust paths inside the crate are kept whole; for other crates only the crate name matters.
    """
    if language not in _GRAMMARS or not content.strip():
        return []
    if language == "python":
        read = _python_imports
    elif language == "rust":
        read = _rust_imports
    else:
        nodes = _find(content, language, _IMPORTS[language], "path")
        return list(dict.fromkeys(_text(node).strip("\"'`<>") for node in nodes))
    statements = _find(content, language, _IMPORTS[language], "statement")
    return list(dict.fromkeys(name for node in statements for name in read(node) if name))


def _python_imports(node: Node) -> Iterator[str]:
    names = [
        _text(name.child_by_field_name("name") if name.type == "aliased_import" else name)
        for name in node.children_by_field_name("name")
    ]
    if node.type == "import_statement":
        yield from names
        return
    module = _text(node.child_by_field_name("module_name"))
    yield module
    for name in names:
        yield f"{module}{name}" if module.endswith(".") else f"{module}.{name}"


def _rust_imports(node: Node) -> Iterator[str]:
    if node.type == "extern_crate_declaration":
        yield _text(node.child_by_field_name("name"))
    elif node.type == "mod_item":
        if node.child_by_field_name("body") is None:  # 'mod x;' names a file, 'mod x {}' does not
            yield _text(node.child_by_field_name("name"))
    else:
        for path in _rust_use_paths(node.child_by_field_name("argument"), ""):
            crate = path.partition("::")[0]
            yield path if crate in {"crate", "self", "super"} else crate


def _rust_use_paths(node: Node | None, prefix: str) -> Iterator[str]:
    """Expand 'use a::{b, c::d}' into a::b and a::c::d."""
    if node is None:
        return
    if node.type == "use_as_clause":
        yield from _rust_use_paths(node.child_by_field_name("path"), prefix)
    elif node.type == "use_list":
        for child in node.named_children:
            yield from _rust_use_paths(child, prefix)
    elif node.type == "scoped_use_list":
        path = _text(node.child_by_field_name("path"))
        yield from _rust_use_paths(node.child_by_field_name("list"), f"{prefix}{path}::")
    elif node.type not in _COMMENTS:
        yield f"{prefix}{_text(node)}".removesuffix("::*").removesuffix("::self")
