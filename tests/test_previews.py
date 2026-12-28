"""One line that tells what is in a piece of code."""

import pytest

from cocode_mcp.previews import says_nothing, telling_line, words


@pytest.mark.parametrize(
    ("question", "content", "line"),
    [
        (
            "where are videos stored",
            "package com.shop\n\nimport java.util.*\n\nclass Cart {\n  fun total() = 1\n  fun storeVideo(v: Video) {",
            "fun storeVideo(v: Video) {",
        ),
        (
            "download a video",
            "import a.Video;\n\nprivate Video video = new Video();\npublic Video download(String url) {",
            "public Video download(String url) {",
        ),
        (
            "save the video",
            "  }\n  return it;\n  // save the video\n  video.save(path);",
            "video.save(path);",
        ),
        ("polling", '"""Downloads videos."""\n\nimport os\n\nLIMIT = 5', '"""Downloads videos."""'),
        (
            "the video queue",
            "from media import (\n    Video,\n)\nqueue = Queue()",
            "queue = Queue()",
        ),
        ("orders", "-- all of them\nCREATE TABLE orders (\n  id int\n);", "CREATE TABLE orders ("),
        ("deploy", "#!/bin/sh\nset -e\nbuild() {\n  make\n}\ndeploy() {", "deploy() {"),
        ("anything", "x = 1\ndef first():\n    pass\ndef second():", "def first():"),
        ("video", "import os\nimport media.video", "import media.video"),
        ("video", "import os\nimport sys", "import os"),
        ("video", "", ""),
    ],
)
def test_the_line_that_has_most_to_do_with_the_question(question, content, line):
    assert telling_line(content, words(question)) == line


def test_words_match_whatever_their_ending():
    assert words("retried retries retry") == {"retri"}
    assert words("cachedVideos") == words("caching a video") == {"cach", "video"}
    assert words("HTTPClient") == {"http", "client"}
    assert words("how does it do that") == set()


@pytest.mark.parametrize(
    ("content", "nothing"),
    [
        ("import Foundation", True),
        ("#if canImport(UIKit)\nimport UIKit\n#endif", True),
        ("from __future__ import annotations\n\nfrom a import (\n    b,\n    c,\n)", True),
        ("package main\n\nimport (\n)", True),
        (
            "//\n//  Cart.swift\n//  Shop\n//\n//  Created by somebody on a day.\n//\nimport UIKit",
            True,
        ),
        ("/*\n * Copyright (c) 2020 The authors of a very useful library for shops\n */", True),
        ("import os\n\nLIMIT = 5", False),
        ("#include <a.h>\n\n#define LIMIT 5", False),
        ("import os\nrequirements = load()", False),
        ('"gpt-5",\n"gpt-5-mini",', False),  # the middle of a long list
        ("import UIKit\ntypealias Handler = () -> Void", False),
        ('"""Payments, and how they are retried."""\nimport os', False),
        (
            "// Payments are sent to the bank once a day. Those that fail are retried twice,\n"
            "// and then somebody has to look at them.",
            False,
        ),
    ],
)
def test_pieces_that_say_nothing(content, nothing):
    assert says_nothing(content) is nothing
