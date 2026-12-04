"""Offline self-check for chunk_markdown on fenced code. No network."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # not installed: package sits at the repo root

from r_doc_builder.sources import chunk_markdown


def test_code_fences_are_kept_verbatim():
    """Inside a fence, "# install" is a shell comment, not a header (it used to split the block and
    become the next chunk's hierarchy), and import/export lines and <T> are code, not MDX (they were
    deleted). Outside fences an .mdx file's MDX is still stripped."""
    bash = "```bash\n# install the client\nexport TOKEN=x\npip install x\n```"
    java = "~~~java\nimport java.util.List;\nList<String> names;\n~~~"
    text, chunks = chunk_markdown(
        f"import Tabs from '@theme/Tabs';\n# Setup\n<Tabs>\nInstall it:\n{bash}\nIn Java:\n{java}\n</Tabs>\n## Next\nmore",
        mdx=True)
    assert [c["hierarchy"] for c in chunks] == ["Setup", "Setup, Next"], chunks
    assert bash in chunks[0]["content"] and java in chunks[0]["content"], chunks[0]["content"]
    assert "import Tabs" not in text and "<Tabs>" not in text and "</Tabs>" not in text


def test_fences_close_only_on_their_own_kind_at_any_indent():
    """A fence under a list item (4+ spaces in) is code too, and a ``` line inside a ```` block, or ~~~
    inside ```, doesn't close it: their "# comment" lines used to become the hierarchy of every later
    chunk, and an indented block's export/import lines were stripped as MDX."""
    nested = "1. Install\n    - run:\n\n        ```bash\n        # install deps\n        export PATH=$PATH:/opt\n        ```"
    four = "````markdown\n```bash\n# not a header\n```\n````"
    tilde = "```text\n~~~\n# x\n```"
    for mdx in (False, True):
        _, chunks = chunk_markdown(f"# Setup\n{nested}\n\n{four}\n\n{tilde}\n## Next\nmore\n", mdx=mdx)
        assert [c["hierarchy"] for c in chunks] == ["Setup", "Setup, Next"], chunks
        assert all(block in chunks[0]["content"] for block in (nested, four, tilde)), chunks[0]["content"]
    _, chunks = chunk_markdown("# A\r\ntext\r\n```\r\n# c\r\n```\r\n## B\r\nmore\r\n")
    assert chunks == [{"content": "text\n```\n# c\n```", "hierarchy": "A"}, {"content": "more", "hierarchy": "A, B"}], \
        "CRLF text (a url row) chunks like LF"


def test_md_prose_is_not_mdx():
    """A .md file is not MDX: a hard-wrapped line starting with export/import, a <FILE> placeholder and a
    footnote are text (they were deleted). Images and reference links still go. In .mdx, JSX goes too,
    but never inside a `code span`."""
    md = ("# T\nTo move data you can\nexport it from the workspace or\nimport it with the CLI.\n"
          "Run `gsutil cp <FILE> gs://<Bucket>/` as <User>, see ![x](x.png).\n\n[^1]: a footnote\n[ref]: https://x\n")
    _, [chunk] = chunk_markdown(md)
    assert chunk["content"] == ("To move data you can\nexport it from the workspace or\nimport it with the CLI.\n"
                                "Run `gsutil cp <FILE> gs://<Bucket>/` as <User>, see .\n\n[^1]: a footnote"), chunk
    _, [chunk] = chunk_markdown(md, mdx=True)
    assert "`gsutil cp <FILE> gs://<Bucket>/` as , see ." in chunk["content"], chunk
    assert "export it" not in chunk["content"] and "[^1]: a footnote" in chunk["content"], chunk


if __name__ == "__main__":
    test_code_fences_are_kept_verbatim()
    test_fences_close_only_on_their_own_kind_at_any_indent()
    test_md_prose_is_not_mdx()
    print("ok")
