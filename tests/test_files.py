"""Which files are searched, and what kind each one is."""

import os
import subprocess

import pytest

from cocode_mcp.config import CocodeError
from cocode_mcp.files import categorize_file, list_files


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


def git(folder, *command):
    """Run Git without the settings of whoever runs the tests."""
    isolated = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    allow = ["-c", "protocol.file.allow=always"]
    subprocess.run(
        ["git", "-C", folder, *identity, *allow, *command],
        check=True,
        capture_output=True,
        env={**os.environ, **isolated},
    )


def write(root, files):
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        data = content if isinstance(content, bytes) else content.encode()
        (root / name).write_bytes(data)
    return root


@pytest.fixture
def project(tmp_path):
    (tmp_path / "project").mkdir()
    git(tmp_path / "project", "init")
    return tmp_path / "project"


@pytest.mark.parametrize(
    "path",
    ["app/license_check.py", "dockerfile_parser.py", "docker-compose/up.go", "licenses/check.go"],
)
def test_code_is_not_judged_by_the_start_of_its_name(path):
    assert categorize_file(path) == "implementation"


class TestListing:
    """Nothing that Git ignores may be sent to an embedding service."""

    @pytest.mark.parametrize(
        "rules",
        [
            b"secrets/\n",
            b"\xef\xbb\xbfsecrets/\n",  # starts with a byte order mark
            "# réglages\nsecrets/\n".encode("latin-1"),
            b"secrets/\r\n",
            b"secrets/\n!app/\n",  # must not bring back a folder inside app/
        ],
    )
    def test_ignored_files_are_left_out(self, project, rules):
        write(project, {"app/a.py": "", "secrets/k.py": "", "app/secrets/k.py": ""})
        write(project, {".gitignore": rules})
        assert set(list_files(project, 1_000)) == {"app/a.py"}
        assert set(list_files(project / "app", 1_000)) == {"a.py"}  # rules from above still count
        assert list_files(project / "secrets", 1_000) == {}

    def test_rules_outside_the_project_files(self, project, tmp_path):
        write(project, {"a.py": "", ".git/info/exclude": "notes.py\n"})
        git(project, "add", ".")
        git(project, "commit", "-m", "first")
        git(project, "worktree", "add", tmp_path / "copy")
        for folder in (project, tmp_path / "copy"):
            write(folder, {"notes.py": "password = 1\n"})
            assert set(list_files(folder, 1_000)) == {"a.py"}

    def test_build_folders_are_source_code_if_git_tracks_them(self, project):
        write(project, {"src/build/compile.ts": "", "vendor/lib.go": "", "a.min.js": ""})
        git(project, "add", ".")
        write(project, {"build/out.js": "", "node_modules/x/index.js": ""})
        assert set(list_files(project, 1_000)) == {"src/build/compile.ts"}

    def test_submodules_count_and_worktrees_do_not(self, project, tmp_path):
        library = write(tmp_path / "library", {"lib.py": ""})
        git(library, "init")
        git(library, "add", ".")
        git(library, "commit", "-m", "first")
        write(project, {"a.py": ""})
        git(project, "submodule", "add", library, "libs/library")
        git(project, "add", ".")
        git(project, "commit", "-m", "first")
        git(project, "worktree", "add", project / "trees" / "copy")
        assert set(list_files(project, 1_000)) == {"a.py", "libs/library/lib.py"}

    def test_new_files_in_a_tracked_build_folder(self, project):
        write(project, {"tools/build/main.py": ""})
        git(project, "add", ".")
        write(project, {"tools/build/new.py": "", "out/bundle.js": "", "tools/out/x.js": ""})
        assert set(list_files(project, 1_000)) == {"tools/build/main.py", "tools/build/new.py"}

    def test_submodules_in_a_worktree(self, project, tmp_path):
        library = write(tmp_path / "library", {"lib.py": ""})
        git(library, "init")
        git(library, "add", ".")
        git(library, "commit", "-m", "first")
        git(project, "submodule", "add", library, "library")
        git(project, "commit", "-m", "first")
        git(project, "worktree", "add", tmp_path / "copy")
        git(tmp_path / "copy", "submodule", "update", "--init")
        assert set(list_files(tmp_path / "copy", 1_000)) == {"library/lib.py"}

    def test_a_folder_that_holds_repositories(self, project, tmp_path):
        """Git has to be asked for each of them."""
        write(project, {"app/a.py": "", "app/secrets/k.py": "", "notes.py": ""})
        write(project, {".gitignore": "secrets/\n!app/\n", ".git/info/exclude": "notes.py\n"})
        write(tmp_path, {"loose.py": ""})
        assert set(list_files(tmp_path, 1_000)) == {"loose.py", "project/app/a.py"}

    def test_one_broken_repository_does_not_spoil_the_rest(self, project, tmp_path):
        """As when the main repository of an old worktree was deleted."""
        write(project, {"a.py": ""})
        write(tmp_path, {"old/c.py": "", "old/.git": "gitdir: /gone/.git/worktrees/old\n"})
        assert set(list_files(tmp_path, 1_000)) == {"project/a.py"}
        with pytest.raises(CocodeError, match="Git could not list the files in .*old"):
            list_files(tmp_path / "old", 1_000)

    def test_what_is_no_plain_file(self, project, tmp_path):
        outside = write(tmp_path / "outside", {"private.py": ""})
        write(project, {"a.py": "", "large.py": "#" * 2_000, "gone.py": "", "notes.txt": ""})
        git(project, "add", ".")
        (project / "gone.py").unlink()
        (project / "link.py").symlink_to(outside / "private.py")
        (project / "folder").symlink_to(outside)
        (project / "loop").symlink_to(project / "loop")
        assert set(list_files(project, 1_000)) == {"a.py"}

    def test_outside_git(self, tmp_path):
        files = {
            "app/a.py": "",
            "app/build/x.py": "",
            "app/generated.py": "",
            "app/keep/generated.py": "",
            "secrets/k.py": "",
            ".gitignore": b"\xef\xbb\xbfsecrets/\n!\n\\\ngenerated.py\n",  # two lines are no rules
            "app/keep/.gitignore": "!generated.py\n",
        }
        root = write(tmp_path / "plain", files)
        (root / "loop").symlink_to(root)
        assert set(list_files(root, 1_000)) == {"app/a.py", "app/keep/generated.py"}

    @pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads all")
    def test_files_that_may_not_be_read(self, project):
        write(project, {"a.py": "", "private.py": ""})
        (project / "private.py").chmod(0)
        assert set(list_files(project, 1_000)) == {"a.py"}

    def test_any_change_shows(self, project):
        write(project, {"a.py": "1"})
        before = list_files(project, 1_000)
        status = (project / "a.py").stat()
        (project / "a.py").write_text("2")  # as when unpacking a release: same size and time
        os.utime(project / "a.py", ns=(status.st_atime_ns, status.st_mtime_ns))
        assert list_files(project, 1_000) != before

    def test_trouble_with_git_is_explained(self, project):
        (project / ".git" / "index").write_bytes(b"not an index")
        with pytest.raises(CocodeError, match="Git could not list the files in .*index file"):
            list_files(project, 1_000)
