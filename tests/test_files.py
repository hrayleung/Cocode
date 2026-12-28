"""Unit tests for file categorizer."""

import pytest

from cocode_mcp.files import categorize_file


class TestFileCategorizerDetection:
    """Tests for categorize_file function."""

    # Python test files
    @pytest.mark.parametrize(
        "filename",
        [
            "test_foo.py",
            "test_bar_baz.py",
            "foo_test.py",
            "bar_baz_test.py",
            "src/test_module.py",
            "src/module_test.py",
        ],
    )
    def test_python_test_files(self, filename):
        assert categorize_file(filename) == "test"

    # JavaScript/TypeScript test files
    @pytest.mark.parametrize(
        "filename",
        [
            "foo.test.ts",
            "bar.test.tsx",
            "baz.test.js",
            "qux.test.jsx",
            "foo.spec.ts",
            "bar.spec.tsx",
            "baz.spec.js",
            "qux.spec.jsx",
            "src/components/Button.test.tsx",
        ],
    )
    def test_js_ts_test_files(self, filename):
        assert categorize_file(filename) == "test"

    # Go test files
    @pytest.mark.parametrize(
        "filename",
        [
            "foo_test.go",
            "bar_baz_test.go",
            "pkg/handler_test.go",
        ],
    )
    def test_go_test_files(self, filename):
        assert categorize_file(filename) == "test"

    # Rust test files
    @pytest.mark.parametrize(
        "filename",
        [
            "foo_test.rs",
            "bar_test.rs",
            "src/lib_test.rs",
        ],
    )
    def test_rust_test_files(self, filename):
        assert categorize_file(filename) == "test"

    # Test directories
    @pytest.mark.parametrize(
        "filename",
        [
            "tests/test_main.py",
            "test/integration.py",
            "__tests__/Button.test.tsx",
            "spec/models/user_spec.rb",
        ],
    )
    def test_test_directories(self, filename):
        assert categorize_file(filename) == "test"

    # Java and C# test files
    @pytest.mark.parametrize(
        "filename",
        [
            "FooTest.java",
            "BarBazTest.java",
            "FooTest.cs",
            "FooTests.cs",
        ],
    )
    def test_java_csharp_test_files(self, filename):
        assert categorize_file(filename) == "test"

    # Ruby spec files
    def test_ruby_spec_files(self):
        assert categorize_file("user_spec.rb") == "test"
        assert categorize_file("spec/user_spec.rb") == "test"

    # Documentation files
    @pytest.mark.parametrize(
        "filename",
        [
            "README.md",
            "CHANGELOG.md",
            "CONTRIBUTING.md",
            "docs/api.md",
            "doc/guide.mdx",
            "notes.rst",
            "LICENSE",
            "README",
        ],
    )
    def test_documentation_files(self, filename):
        assert categorize_file(filename) == "documentation"

    # Config files
    @pytest.mark.parametrize(
        "filename",
        [
            "config.yaml",
            "config.yml",
            "pyproject.toml",
            "package.json",
            "tsconfig.json",
            ".eslintrc",
            ".prettierrc",
            ".env",
            ".env.local",
            "Makefile",
            "Dockerfile",
            "docker-compose.yml",
        ],
    )
    def test_config_files(self, filename):
        assert categorize_file(filename) == "config"

    # Implementation files (should NOT match other categories)
    @pytest.mark.parametrize(
        "filename",
        [
            "main.py",
            "app.ts",
            "handler.go",
            "lib.rs",
            "service.java",
            "controller.rb",
            "index.js",
            "utils.tsx",
            "src/core/manager.py",
            "pkg/api/routes.go",
            "internal/service.rs",
            # Files that contain "test" in name but aren't test files
            "test_utils.py",  # This IS a test file (test_ prefix)
            "attestation.py",  # Contains "test" but not a test file
            "contest.go",  # Contains "test" but not a test file
        ],
    )
    def test_implementation_files(self, filename):
        # Special case: test_utils.py is a test file
        if filename == "test_utils.py":
            assert categorize_file(filename) == "test"
        else:
            assert categorize_file(filename) == "implementation"

    # Edge cases with paths
    def test_nested_paths(self):
        assert categorize_file("src/lib/core/manager.py") == "implementation"
        assert categorize_file("src/tests/test_manager.py") == "test"
        assert categorize_file("docs/api/endpoints.md") == "documentation"

    # Windows-style paths
    def test_windows_paths(self):
        assert categorize_file("src\\tests\\test_manager.py") == "test"
        assert categorize_file("docs\\api\\endpoints.md") == "documentation"
