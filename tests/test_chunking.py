from tutor.ingest.chunk import chunk_page, slugify, split_sections

PAGE = {
    "page_id": "ultralytics/demo.md", "source": "ultralytics", "title": "Demo", "url": "https://x/demo/",
    "text": "Intro text.\n\n## Setup\n\nInstall it.\n\n```python\n# not a heading\nprint('hi')\n```\n\n"
            "### Details\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(12)),
}


def test_headings_inside_code_are_ignored():
    heads = [h for h, _ in split_sections(PAGE["text"])]
    assert ["Setup"] in heads and ["Setup", "Details"] in heads
    assert not any("not a heading" in " ".join(h) for h in heads)


def test_chunks_respect_size_and_never_split_code():
    chunks = chunk_page(PAGE, max_tokens=200, min_tokens=20)
    assert len(chunks) > 3
    for c in chunks:
        assert c.text.count("```") % 2 == 0
        assert c.tokens <= 200 or "```" in c.text
    assert chunks[-1].heading == "Setup > Details"
    assert chunks[-1].url.endswith("#details")
    assert chunks[0].search_text.startswith("Ultralytics YOLO > Demo")


def test_slugify_matches_docs_anchors():
    assert slugify("Persisting Tracks Loop") == "persisting-tracks-loop"
    assert slugify("Why use `persist=True`?") == "why-use-persisttrue"
