"""Tests for symbol extraction."""

import pytest

from cocode_mcp.parsing import Symbol, read_code


def extract_symbols(code: str, language: str, filename: str) -> list[Symbol]:
    return read_code(code, language, filename)[0]


class TestPythonSymbolExtraction:
    """Test Python symbol extraction."""

    def test_extract_simple_function(self):
        """Test extracting a simple function."""
        code = """
def hello():
    \"\"\"Say hello.\"\"\"
    print("Hello, world!")
"""
        symbols = extract_symbols(code, "python", "test.py")
        assert len(symbols) == 1

        func = symbols[0]
        assert func.symbol_name == "hello"
        assert func.symbol_type == "function"
        assert func.line_start == 2
        assert func.signature == "def hello():"
        assert "Say hello" in func.docstring
        assert func.visibility == "public"
        assert func.parent_symbol is None

    def test_extract_function_with_parameters(self):
        """Test extracting function with parameters and return type."""
        code = """
def authenticate(username: str, password: str) -> bool:
    \"\"\"Authenticate a user.\"\"\"
    return True
"""
        symbols = extract_symbols(code, "python", "auth.py")
        assert len(symbols) == 1

        func = symbols[0]
        assert func.symbol_name == "authenticate"
        assert "username: str" in func.signature
        assert "-> bool" in func.signature

    def test_extract_class(self):
        """Test extracting a class."""
        code = """
class User:
    \"\"\"User model.\"\"\"

    def __init__(self, name: str):
        self.name = name

    def greet(self):
        return f"Hello, {self.name}"
"""
        symbols = extract_symbols(code, "python", "models.py")
        assert len(symbols) == 3  # Class + 2 methods

        # Class
        class_symbol = symbols[0]
        assert class_symbol.symbol_name == "User"
        assert class_symbol.symbol_type == "class"
        assert "User model" in class_symbol.docstring

        # Methods
        init_method = symbols[1]
        assert init_method.symbol_name == "__init__"
        assert init_method.symbol_type == "method"
        assert init_method.parent_symbol == "User"
        # Dunder methods (start and end with __) are considered internal
        assert init_method.visibility in ("internal", "private")

        greet_method = symbols[2]
        assert greet_method.symbol_name == "greet"
        assert greet_method.parent_symbol == "User"
        assert greet_method.visibility == "public"

    def test_extract_private_function(self):
        """Test extracting private function (starts with _)."""
        code = """
def _internal_helper():
    pass
"""
        symbols = extract_symbols(code, "python", "utils.py")
        assert len(symbols) == 1
        assert symbols[0].visibility == "internal"

    def test_extract_test_function(self):
        """Test extracting test function."""
        code = """
def test_user_authentication():
    assert True
"""
        symbols = extract_symbols(code, "python", "test_auth.py")
        assert len(symbols) == 1

        test_func = symbols[0]
        assert test_func.symbol_name == "test_user_authentication"
        assert test_func.category == "test"

    def test_extract_test_class(self):
        """Test extracting test class."""
        code = """
class TestUserModel:
    def test_creation(self):
        pass
"""
        symbols = extract_symbols(code, "python", "test_models.py")
        assert len(symbols) == 2

        test_class = symbols[0]
        assert test_class.symbol_name == "TestUserModel"
        assert test_class.category == "test"

    def test_extract_multiple_functions(self):
        """Test extracting multiple functions."""
        code = """
def func1():
    pass

def func2():
    pass

def func3():
    pass
"""
        symbols = extract_symbols(code, "python", "utils.py")
        assert len(symbols) == 3
        assert [s.symbol_name for s in symbols] == ["func1", "func2", "func3"]

    def test_extract_nested_class(self):
        """Test extracting class with nested methods."""
        code = """
class Calculator:
    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b
"""
        symbols = extract_symbols(code, "python", "calc.py")
        assert len(symbols) == 3

        calc_class = symbols[0]
        assert calc_class.symbol_type == "class"

        add_method = symbols[1]
        assert add_method.symbol_type == "method"
        assert add_method.parent_symbol == "Calculator"

        subtract_method = symbols[2]
        assert subtract_method.symbol_type == "method"
        assert subtract_method.parent_symbol == "Calculator"

    def test_function_without_docstring(self):
        """Test function without docstring."""
        code = """
def simple():
    return 42
"""
        symbols = extract_symbols(code, "python", "simple.py")
        assert len(symbols) == 1
        assert symbols[0].docstring is None or symbols[0].docstring == ""

    def test_line_numbers(self):
        """Test that line numbers are correct."""
        code = """
# Comment
def func1():
    pass

def func2():
    pass
"""
        symbols = extract_symbols(code, "python", "test.py")
        assert len(symbols) == 2

        # Line counting: empty line 1, comment line 2, func1 def line 3
        assert symbols[0].line_start == 3
        assert symbols[1].line_start == 6


class TestGoSymbolExtraction:
    """Test Go symbol extraction."""

    def test_extract_simple_function(self):
        """Test extracting a simple Go function."""
        code = """
package main

func Hello() {
    println("Hello, world!")
}
"""
        symbols = extract_symbols(code, "go", "main.go")
        assert len(symbols) >= 1

        func = next((s for s in symbols if s.symbol_name == "Hello"), None)
        assert func is not None
        assert func.symbol_type == "function"
        assert func.visibility == "public"  # Capitalized = public in Go

    def test_extract_private_function(self):
        """Test extracting private Go function (lowercase)."""
        code = """
package main

func helper() {
    println("internal")
}
"""
        symbols = extract_symbols(code, "go", "utils.go")
        assert len(symbols) >= 1

        func = next((s for s in symbols if s.symbol_name == "helper"), None)
        assert func is not None
        assert func.visibility == "internal"

    def test_extract_method(self):
        """Test extracting Go method with receiver."""
        code = """
package main

type User struct {
    name string
}

func (u *User) GetName() string {
    return u.name
}
"""
        symbols = extract_symbols(code, "go", "user.go")

        # Find the method
        method = next((s for s in symbols if s.symbol_name == "GetName"), None)
        if method:  # Implementation may vary
            assert method.symbol_type == "method"
            assert method.visibility == "public"

    def test_extract_test_function(self):
        """Test extracting Go test function."""
        code = """
package main

func TestUserCreation(t *testing.T) {
    // test code
}
"""
        symbols = extract_symbols(code, "go", "user_test.go")

        test_func = next((s for s in symbols if s.symbol_name == "TestUserCreation"), None)
        if test_func:
            assert test_func.category == "test"


class TestRustSymbolExtraction:
    """Test Rust symbol extraction."""

    def test_extract_struct(self):
        """Test extracting Rust struct."""
        code = """
pub struct BM25Engine {
    num_docs: usize,
}
"""
        symbols = extract_symbols(code, "rust", "engine.rs")
        assert len(symbols) == 1
        assert symbols[0].symbol_name == "BM25Engine"
        assert symbols[0].symbol_type == "class"
        assert symbols[0].visibility == "public"

    def test_extract_impl_methods(self):
        """Test extracting methods from impl block."""
        code = """
impl BM25Engine {
    pub fn new() -> Self {
        Self {}
    }

    fn internal_helper(&self) {}
}
"""
        symbols = extract_symbols(code, "rust", "engine.rs")
        assert len(symbols) == 2

        new_fn = next(s for s in symbols if s.symbol_name == "new")
        assert new_fn.symbol_type == "method"
        assert new_fn.parent_symbol == "BM25Engine"
        assert new_fn.visibility == "public"

        helper = next(s for s in symbols if s.symbol_name == "internal_helper")
        assert helper.visibility == "private"

    def test_extract_trait(self):
        """Test extracting Rust trait."""
        code = """
pub trait Searchable {
    fn search(&self, query: &str) -> Vec<String>;
}
"""
        symbols = extract_symbols(code, "rust", "traits.rs")
        trait_sym = next((s for s in symbols if s.symbol_name == "Searchable"), None)
        assert trait_sym is not None
        assert trait_sym.symbol_type == "interface"

    def test_extract_standalone_function(self):
        """Test extracting standalone Rust function."""
        code = """
pub fn tokenize(text: &str) -> Vec<String> {
    vec![]
}
"""
        symbols = extract_symbols(code, "rust", "utils.rs")
        assert len(symbols) == 1
        assert symbols[0].symbol_type == "function"
        assert symbols[0].parent_symbol is None


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_code(self):
        """Test with empty source code."""
        symbols = extract_symbols("", "python", "empty.py")
        assert symbols == []

    def test_syntax_error(self):
        """Test code with syntax errors."""
        code = """
def broken(
    # syntax error
"""
        symbols = extract_symbols(code, "python", "broken.py")
        # Should not crash, may return partial results or empty list
        assert isinstance(symbols, list)

    def test_unsupported_language(self):
        """Test unsupported language."""
        symbols = extract_symbols("code", "unknown", "file.txt")
        assert symbols == []

    def test_code_without_symbols(self):
        """Test code without any symbols."""
        code = """
# Just a comment
x = 42
"""
        symbols = extract_symbols(code, "python", "config.py")
        assert symbols == []


class TestSymbolDataclass:
    """Test the Symbol dataclass."""

    def test_symbol_creation(self):
        """Test creating a Symbol."""
        symbol = Symbol(
            symbol_name="test_func",
            symbol_type="function",
            line_start=10,
            line_end=20,
            signature="def test_func():",
            docstring="Test function.",
            visibility="public",
            category="test",
        )

        assert symbol.symbol_name == "test_func"
        assert symbol.symbol_type == "function"
        assert symbol.line_start == 10
        assert symbol.line_end == 20
        assert symbol.visibility == "public"
        assert symbol.category == "test"

    def test_symbol_defaults(self):
        """Test Symbol default values."""
        symbol = Symbol(
            symbol_name="func",
            symbol_type="function",
            line_start=1,
            line_end=5,
            signature="def func():",
        )

        assert symbol.docstring is None
        assert symbol.parent_symbol is None
        assert symbol.visibility == "public"
        assert symbol.category == "implementation"


class TestTypeScriptSymbolExtraction:
    """React and TypeScript symbols."""

    def test_component_hook_and_function_expression(self):
        code = """
export const UserCard = ({ name }: Props) => {
  return <div>{name}</div>;
};
const useAuth = () => ({ user: null });
const legacy = function () { return 1; };
const limit = 5;
"""
        symbols = extract_symbols(code, "tsx", "UserCard.tsx")
        assert [(s.symbol_name, s.symbol_type) for s in symbols] == [
            ("UserCard", "component"),
            ("useAuth", "hook"),
            ("legacy", "function"),
        ]
        assert symbols[0].signature == "export const UserCard = ({ name }: Props) =>"

    def test_interface_type_enum_and_abstract_class(self):
        code = """
interface User { name: string }
type Status = "active" | "inactive";
enum Role { Admin, User }
abstract class Base { run(): void {} }
"""
        kinds = {s.symbol_name: s.symbol_type for s in extract_symbols(code, "typescript", "t.ts")}
        assert kinds == {
            "User": "interface",
            "Status": "type",
            "Role": "enum",
            "Base": "class",
            "run": "method",
        }


class TestRanges:
    """A symbol covers everything a reader needs to see."""

    def test_decorators_are_included(self):
        code = "@app.get('/')\n@cached\ndef home():\n    return 1\n"
        (home,) = extract_symbols(code, "python", "app.py")
        assert (home.line_start, home.line_end) == (1, 4)
        assert home.signature == "def home():"

    def test_rust_attributes_are_included(self):
        code = "/// Adds.\n#[inline]\n#[must_use]\npub fn add() -> u8 { 1 }\n"
        (add,) = extract_symbols(code, "rust", "lib.rs")
        assert add.line_start == 2
        assert add.docstring == "Adds."

    def test_long_signature_is_joined(self):
        code = (
            "def search(\n    query: str,\n    limit: int = 5,\n) -> list[str]:  # noqa\n    pass\n"
        )
        (search,) = extract_symbols(code, "python", "s.py")
        assert search.signature == "def search( query: str, limit: int = 5, ) -> list[str]:"

    def test_nested_function_has_no_class(self):
        code = "class A:\n    def run(self):\n        def inner():\n            pass\n"
        owners = {s.symbol_name: s.parent_symbol for s in extract_symbols(code, "python", "a.py")}
        assert owners == {"A": None, "run": "A", "inner": None}


class TestOtherLanguages:
    def test_go_receiver_and_doc_comment(self):
        code = """package main

// Name returns the display name.
// It never fails.
func (u *User[T]) Name() string { return u.name }

// unrelated

type Store interface { Get() string }
"""
        name, store = extract_symbols(code, "go", "user.go")
        assert (name.parent_symbol, name.docstring) == (
            "User",
            "Name returns the display name.\nIt never fails.",
        )
        assert (store.symbol_type, store.docstring) == ("interface", None)

    def test_rust_trait_impl_and_inline_tests(self):
        code = """
impl<T> Display for Wrapper<T> { fn fmt(&self) {} }
trait Shape { fn area(&self) -> f64 { 0.0 } }
mod tests { fn works() {} }
"""
        found = {
            s.symbol_name: (s.parent_symbol, s.category)
            for s in extract_symbols(code, "rust", "lib.rs")
        }
        assert found["fmt"] == ("Wrapper", "implementation")
        assert found["area"] == ("Shape", "implementation")
        assert found["works"] == (None, "test")

    def test_c_and_cpp_functions(self):
        code = "static char *copy_name(const char *src) { return 0; }\nstruct point { int x; };\nint declared(void);\n"
        assert [s.symbol_name for s in extract_symbols(code, "c", "a.c")] == ["copy_name", "point"]
        code = "class Pool { public: int size() { return 1; } };\nvoid ns::Pool::grow(int n) {}\n"
        found = [
            (s.symbol_name, s.symbol_type, s.parent_symbol)
            for s in extract_symbols(code, "cpp", "a.cpp")
        ]
        assert found == [
            ("Pool", "class", None),
            ("size", "method", "Pool"),
            ("grow", "method", "Pool"),
        ]

    def test_a_file_named_inspector_is_not_a_test(self):
        """The old check looked for 'spec' anywhere in the name."""
        (symbol,) = extract_symbols("def run():\n    pass\n", "python", "src/inspector.py")
        assert symbol.category == "implementation"


class TestNamesInCpp:
    """The name is buried in what the function returns, and in where it belongs."""

    @pytest.mark.parametrize(
        ("code", "owner", "name"),
        [
            ("const std::map<std::string, int>& all(int depth) { return m; }", None, "all"),
            ("T&& take() { return std::move(v); }", None, "take"),
            ("char** split(const char* s) { return 0; }", None, "split"),
            ("int (*handler(int a))(double) { return 0; }", None, "handler"),
            ("const T& Box<T>::get(int i) const { return v; }", "Box", "get"),
            ("Box<std::string>& outer::Inner<int>::make() { return b; }", "Inner", "make"),
            ("app::Foo::operator bool() const { return true; }", "Foo", "operator bool"),
            ("bool Foo::operator==(const Foo& o) const { return true; }", "Foo", "operator=="),
            ("Foo::~Foo() {}", "Foo", "~Foo"),
            ("template <> int parse<int>(const char* s) { return 0; }", None, "parse"),
            ("static struct point origin(void) { struct point p; return p; }", None, "origin"),
        ],
    )
    def test_function(self, code, owner, name):
        (symbol,) = extract_symbols(code, "cpp", "a.cpp")
        assert (symbol.parent_symbol, symbol.symbol_name) == (owner, name)

    def test_specialised_classes(self):
        code = (
            "template <> struct Hash<std::string> { int seed; };\nclass Outer::Inner { int x; };\n"
        )
        assert [s.symbol_name for s in extract_symbols(code, "cpp", "a.cpp")] == ["Hash", "Inner"]

    def test_a_struct_without_a_name_is_no_symbol(self):
        assert extract_symbols("static struct { int x; } point;\n", "cpp", "a.cpp") == []

    def test_headers_may_be_cpp(self):
        code = "namespace app {\nclass Cord {\n public:\n  int size() const { return n_; }\n};\n}\n"
        symbols = extract_symbols(code, "c", "cord.h")
        assert [(s.parent_symbol, s.symbol_name) for s in symbols] == [
            (None, "Cord"),
            ("Cord", "size"),
        ]


def test_decorators_of_typescript_methods_belong_to_them():
    code = "class Users {\n  @Get(':id')\n  @Roles('admin')\n  find(id: string) { return id; }\n}\n"
    find = next(s for s in extract_symbols(code, "typescript", "a.ts") if s.symbol_name == "find")
    assert (find.line_start, find.line_end) == (2, 4)


def test_owners_of_rust_methods():
    code = "".join(
        f"impl {head} {{ fn f(&self) {{}} }}\n"
        for head in (
            "Point",
            "<T> Shape for Box<T>",
            "From<u8> for crate::a::Path",
            "It for &'a mut Ref",
        )
    )
    owners = [s.parent_symbol for s in extract_symbols(code, "rust", "a.rs")]
    assert owners == ["Point", "Box", "Path", "Ref"]
