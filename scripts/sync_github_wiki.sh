#!/usr/bin/env bash
# Mirror docs/wiki/*.md into the GitHub Wiki repository (BenjaminHornung/MegaSlot.wiki.git).
# Prerequisite: initialize the Wiki once via https://github.com/BenjaminHornung/MegaSlot/wiki ("Create the first page").
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WIKI_SRC="${REPO_ROOT}/docs/wiki"
WIKI_URL="${WIKI_URL:-https://github.com/BenjaminHornung/MegaSlot.wiki.git}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[sync_github_wiki] Cloning ${WIKI_URL}..."
git clone "${WIKI_URL}" "${TMP_DIR}/wiki"

echo "[sync_github_wiki] Copying Markdown pages from ${WIKI_SRC}..."
cp -v "${WIKI_SRC}"/*.md "${TMP_DIR}/wiki/"

# Convert relative .md cross-links to clean GitHub Wiki page links
# and rewrite ../assets/<file> image links to raw.githubusercontent.com so images render in GitHub Wiki.
python3 - "${TMP_DIR}/wiki" <<'PYEOF'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
pages = {p.stem for p in root.glob("*.md")}
md_pat = re.compile(r"\]\(([A-Za-z0-9_-]+)\.md(#[^)]*)?\)")
asset_md_pat = re.compile(r"\]\(\.\./assets/([^)]+)\)")
asset_html_pat = re.compile(r'src="\.\./assets/([^"]+)"')
repo_rel_pat = re.compile(r"\]\(\.\./\.\./([^)]+)\)")
raw_base = "https://raw.githubusercontent.com/BenjaminHornung/MegaSlot/main/docs/assets/"
blob_base = "https://github.com/BenjaminHornung/MegaSlot/blob/main/"
for p in sorted(root.glob("*.md")):
    txt = p.read_text(encoding="utf-8")
    new_txt = md_pat.sub(lambda m: f"]({m.group(1)}{m.group(2) or ''})" if m.group(1) in pages else m.group(0), txt)
    new_txt = asset_md_pat.sub(lambda m: f"]({raw_base}{m.group(1)})", new_txt)
    new_txt = asset_html_pat.sub(lambda m: f'src="{raw_base}{m.group(1)}"', new_txt)
    new_txt = repo_rel_pat.sub(lambda m: f"]({blob_base}{m.group(1)})", new_txt)
    if new_txt != txt:
        p.write_text(new_txt, encoding="utf-8")
PYEOF

cd "${TMP_DIR}/wiki"
git add *.md
if git diff --cached --quiet; then
  echo "[sync_github_wiki] Wiki is already up to date."
  exit 0
fi

git commit -m "docs(wiki): sync MegaSlot wiki pages from docs/wiki"
git push origin HEAD
echo "[sync_github_wiki] Done!"
