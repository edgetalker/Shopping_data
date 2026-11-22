#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
uv sync --locked

uv run --locked python -B - environments/ShopSimulator/shop_env <<'PY'
import gzip
from pathlib import Path
from shutil import copyfileobj
import subprocess
import sys
from tempfile import TemporaryDirectory

shop = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(shop))
from web_agent_site.engine.search import sha256_file

products = shop / "data" / "items_eval_train.json"
archive = shop / "data" / "fine_items_eval_train_all.json.gz"
expected_product_hash = "57b10950a0064d16c81535a1d764a75879a508d250dde8a2a1787c5e6045559f"
index = shop / "search_engine" / "products.sqlite3"
manifest = index.with_suffix(".manifest.json")


def check_products(path):
    if sha256_file(path) != expected_product_hash:
        raise SystemExit(f"Product data SHA-256 mismatch: {path}")


if not products.is_file():
    if not archive.is_file():
        raise SystemExit(f"Missing product archive: {archive}")
    with TemporaryDirectory(prefix=".setup-", suffix=".preparing", dir=products.parent) as temporary:
        extracted = Path(temporary) / products.name
        with gzip.open(archive, "rb") as source, extracted.open("wb") as target:
            copyfileobj(source, target)
        check_products(extracted)
        extracted.replace(products)
else:
    check_products(products)

if not index.is_file() or not manifest.is_file():
    index.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".setup-", dir=index.parent) as temporary:
        staged_index = Path(temporary) / index.name
        subprocess.run([
            sys.executable, "-B", str(shop / "scripts" / "build_index.py"),
            "--products", str(products), "--output", str(staged_index),
        ], check=True)
        staged_index.replace(index)
        staged_index.with_suffix(".manifest.json").replace(manifest)

print(f"ShopSimulator ready: {index}")
PY
