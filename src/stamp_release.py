"""Stamp data_version SHA into web/data/meta.json and ?v=<sha> into web/index.html before every deploy."""
import hashlib
import json
import pathlib
import re

web = pathlib.Path(__file__).resolve().parent.parent / "web"

def sha(*names: str) -> str:
    return hashlib.sha1(b"".join((web / n).read_bytes() for n in names)).hexdigest()[:10]

meta_path = web / "data" / "meta.json"
meta = json.loads(meta_path.read_text())
meta["data_version"] = sha("data/catalog.json", "data/neighbors_idx.bin", "data/neighbors_w.bin", "data/emb_int8.bin")
meta_path.write_text(json.dumps(meta, indent=2))

idx_path = web / "index.html"
page = idx_path.read_text()
for name in ("app.js", "style.css"):
    page = re.sub(rf"{re.escape(name)}\?v=\w+", f"{name}?v={sha(name)}", page)
idx_path.write_text(page)
print(f"Stamped data_version={meta['data_version']} | app.js={sha('app.js')} | style.css={sha('style.css')}")
