"""Bundle the web app with the example outputs for use from a local file."""

from pathlib import Path
import base64
import gzip
import json
import re


HERE = Path(__file__).resolve().parent
SRC = HERE / "src"


def inline(match):
    path = SRC / match[1]
    text = path.read_text(encoding="utf-8").rstrip("\n")
    if path.suffix != ".json":
        return text
    # The browser decodes these payloads with DecompressionStream.
    json.loads(text)
    compressed = gzip.compress(text.encode("utf-8"), compresslevel=9, mtime=0)
    return base64.b64encode(compressed).decode("ascii")


def build():
    template = (SRC / "index.html").read_text(encoding="utf-8")
    return re.sub(r"\{\{([a-z0-9./_-]+)\}\}", inline, template)


if __name__ == "__main__":
    (HERE / "ChemFacet.html").write_bytes(build().encode("utf-8"))
