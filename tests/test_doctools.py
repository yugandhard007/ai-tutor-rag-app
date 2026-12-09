import pytest

from tutor import doctools


@pytest.fixture()
def pages(tmp_path):
    (tmp_path / "ultralytics" / "modes").mkdir(parents=True)
    (tmp_path / "ultralytics" / "modes" / "track.md").write_text("\n".join(f"line {i} persist=True" if i == 3 else f"line {i}" for i in range(1, 401)))
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    return tmp_path


def test_read_page_numbers_lines_and_paginates(pages):
    out = doctools.read_page("ultralytics/modes/track.md", 1, 5, root=pages)
    assert out.splitlines()[0].strip().startswith("1") and "start_line=6" in out


def test_read_page_caps_lines_per_call(pages):
    out = doctools.read_page("ultralytics/modes/track.md", 1, 10_000, root=pages)
    assert "start_line=301" in out


@pytest.mark.parametrize("bad", ["../secret.txt", "/etc/passwd", "ultralytics/../../secret", "ultralytics/../secret.txt"])
def test_path_traversal_is_refused(pages, bad):
    with pytest.raises(doctools.DocToolError):
        doctools.read_page(bad, root=pages)


def test_find_is_literal_and_bounded(pages):
    assert "track.md:3:" in doctools.find_in_docs("PERSIST=true", "ultralytics", root=pages)
    assert doctools.find_in_docs("(a+)+$", "ultralytics", root=pages).startswith("no matches")  # regex is not executed
    with pytest.raises(doctools.DocToolError):
        doctools.find_in_docs("x" * 200, root=pages)
    with pytest.raises(doctools.DocToolError):
        doctools.find_in_docs("persist", source="../../etc", root=pages)
