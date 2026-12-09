from tutor.ingest.clean import clean_mintlify, clean_prose, flatten_admonitions, pop_title


def test_admonitions_and_tabs_are_flattened():
    text = '!!! tip "Fast path"\n\n    Use NCNN.\n\n    === "Python"\n\n        ```python\n        model.export()\n        ```\n\nAfter.'
    out = flatten_admonitions(text)
    assert "**Fast path**" in out and "**Python**" in out
    assert "\n```python\nmodel.export()\n```" in out
    assert out.strip().endswith("After.")


def test_media_and_links_are_removed_but_text_kept():
    text = '<iframe src="x"></iframe>\n![img](a.png) See the [track guide](../track.md).\n| <video src="v.mp4"></video> |'
    out = clean_prose(text)
    assert out.strip() == "See the track guide."


def test_mintlify_keeps_python_and_drops_js():
    text = ':::python\n```python\nfrom langgraph.graph import StateGraph\n```\n:::\n\n:::js\n```ts\nimport x\n```\n:::\n<Tip>\nUse @[`InMemorySaver`] for tests.\n</Tip>'
    out = clean_mintlify(text)
    assert "StateGraph" in out and "import x" not in out
    assert "Use `InMemorySaver` for tests." in out and "<Tip>" not in out


def test_title_is_not_taken_from_a_code_comment():
    title, body = pop_title("```bash\n# clone the repo\n```\n\n# Real Title\n\nBody")
    assert title == "Real Title" and "# clone the repo" in body
