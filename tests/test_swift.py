"""Swift, from source code to pieces with names, and to links between files."""

import pytest

from cocode_mcp.chunking import chunk_file
from cocode_mcp.files import categorize_file
from cocode_mcp.imports import ImportGraph
from cocode_mcp.parsing import read_code
from cocode_mcp.search import Searcher

PLAYER = """import SwiftUI

/// Plays a video.
@MainActor
public final class Player<T>: NSObject, Codable where T: View {
    private var count = 0
    var isEmpty: Bool { count == 0 }

    /// What is on the screen.
    @ViewBuilder
    var body: some View {
        VStack {
            Text("a")
        }
    }

    init?(url: URL) throws {
        super.init()
    }

    func play(_ item: Item, at time: Double) async -> Bool {
        func inner() -> Int { 1 }
        return VideoStore.shared.play(inner())
    }

    static func == (a: Player, b: Player) -> Bool { true }

    enum State: String {
        case idle, playing
    }
}

extension Player.State: Identifiable {
    var id: String { rawValue }
}

protocol Store: AnyObject {
    func save(_ item: Item) throws
}

actor Cache {}

func topLevel() {}

let limit = 3
"""


def pieces(text, path="Sources/Player.swift"):
    return chunk_file(path, text, 3_000)[0]


def test_every_kind_of_declaration_is_a_symbol():
    symbols, _ = read_code(PLAYER, "swift", "Sources/Player.swift")
    assert [(s.symbol_type, s.parent_symbol, s.symbol_name, s.signature) for s in symbols] == [
        (
            "class",
            None,
            "Player",
            "@MainActor public final class Player<T>: NSObject, Codable where T: View",
        ),
        ("property", "Player", "body", "@ViewBuilder var body: some View"),
        ("method", "Player", "init", "init?(url: URL) throws"),
        ("method", "Player", "play", "func play(_ item: Item, at time: Double) async -> Bool"),
        ("function", None, "inner", "func inner() -> Int"),
        ("method", "Player", "==", "static func == (a: Player, b: Player) -> Bool"),
        ("enum", "Player", "State", "enum State: String"),
        ("extension", None, "Player.State", "extension Player.State: Identifiable"),
        ("interface", None, "Store", "protocol Store: AnyObject"),
        ("class", None, "Cache", "actor Cache"),
        ("function", None, "topLevel", "func topLevel()"),
    ]
    assert symbols[0].docstring == "Plays a video."


def test_a_type_is_an_outline_and_its_functions_are_whole():
    found = {piece.symbol: piece for piece in pieces(PLAYER)}
    outline = found["Player"].content
    assert outline.startswith("/// Plays a video.\n@MainActor\npublic final class Player<T>")
    assert "    func play(_ item: Item, at time: Double) async -> Bool\n" in outline
    assert "VStack" not in outline and "VideoStore" not in outline
    assert found["Player.play"].content.endswith("play(inner())\n    }")
    assert (found["Player.play"].start_line, found["Player.play"].end_line) == (21, 24)
    body = found["Player.body"]
    assert body.content.startswith("    /// What is on the screen.\n    @ViewBuilder\n    var body")
    assert (body.kind, body.start_line, body.end_line) == ("property", 9, 15)
    assert "Player.play.inner" not in found and "inner" not in found
    assert "func save(_ item: Item) throws" in found["Store"].content


def test_short_computed_properties_stay_with_their_type():
    """Alone, they would say less than as a part of it."""
    found = {piece.symbol: piece.content for piece in pieces(PLAYER)}
    assert "var isEmpty: Bool { count == 0 }" in found["Player"]
    assert "Player.isEmpty" not in found
    assert found["Player.State"].endswith("var id: String { rawValue }\n}")


def test_code_with_errors_still_has_names():
    broken = PLAYER.replace("        super.init()\n", "        super.init(\n        @@@ let\n")
    assert {"Player.body", "Player.play"} <= {piece.symbol for piece in pieces(broken)}


@pytest.mark.parametrize(
    ("path", "category"),
    [
        ("ShopTests/CartTests.swift", "test"),
        ("ShopUITests/Helpers/Launch.swift", "test"),
        ("Sources/CartTests.swift", "test"),
        ("Sources/Latest.swift", "implementation"),
        ("Contests/Latest.swift", "implementation"),
        ("Tests/ShopTests/Mock.swift", "test"),
    ],
)
def test_where_xcode_keeps_tests(path, category):
    assert categorize_file(path) == category


def test_files_are_linked_by_the_types_they_mention():
    _, names = read_code(
        'let a: [Cart] = []\n// Order\nlet b = VideoStore.shared.play("Coupon")\nlet c = Price(1)\n',
        "swift",
        "a.swift",
    )
    assert names == ["Cart", "VideoStore", "Price"]  # and none from comments and texts
    types = {"Cart": "Cart.swift", "VideoStore": "Store.swift", "Order": "Order.swift"}
    files = {"a.swift": names, "Cart.swift": ["Cart"], "Store.swift": [], "Order.swift": []}
    graph = ImportGraph(files, swift_types=types)
    assert graph.imports["a.swift"] == {"Cart.swift", "Store.swift"}
    assert graph.used_by["Cart.swift"] == {"a.swift"}  # and not by itself


async def test_answers_name_the_files_behind_the_types(settings, pool, embedder, indexer, tmp_path):
    for name, text in {
        "Sources/Download.swift": "func download() {\n    Saver.save(Item(Style.bold), as: Kind.a)\n}\n",
        "Sources/Saver.swift": "enum Saver {\n    static func save(_ item: Item, as kind: Kind) {}\n}\n",
        "Sources/Item.swift": "struct Item {\n    enum Style { case bold }\n}\n",
        "Sources/Extras.swift": "extension Saver {\n    static func more() {}\n}\n",
        # Two files define this one, so nobody can tell which is meant
        "App/Kind.swift": "enum Kind { case a }\n",
        "Widget/Kind.swift": "enum Kind { case a }\n",
    }.items():
        (tmp_path / "app" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "app" / name).write_text(text)
    status = await indexer.refresh(tmp_path / "app")
    answer = await Searcher(settings, pool, embedder).search(status, "download", limit=1)
    (file,) = answer.files
    assert (file.path, file.hits[0].symbol) == ("Sources/Download.swift", "download")
    assert file.imports == ["Sources/Item.swift", "Sources/Saver.swift"]
