#!/usr/bin/env bash
# Adds the upstream code that our scripts build on. Clones each repository at the commit we used and
# copies its files into code/<folder>/, skipping every file that already exists there, so our scripts and
# the upstream files we changed stay as they are. Needs git. Run it once, from any folder:
#   bash code/setup_upstream.sh
set -euo pipefail

CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

fetch() {  # fetch <repository url> <commit> <folder inside the repository> <folder under code/>
  local url="$1" commit="$2" sub="$3" target="$4"
  local repo="$TMP_DIR/$target"
  echo "fetching $url at $commit"
  git clone --quiet "$url" "$repo"
  git -C "$repo" checkout --quiet "$commit"
  local src="$repo/$sub" dst="$CODE_DIR/$target" added=0 kept=0 f
  while IFS= read -r -d '' f; do
    f="${f#./}"
    if [ -e "$dst/$f" ]; then
      kept=$((kept + 1))
    else
      mkdir -p "$(dirname "$dst/$f")"
      cp -p "$src/$f" "$dst/$f"
      added=$((added + 1))
    fi
  done < <(cd "$src" && find . -type f ! -path './.git/*' -print0)
  echo "  code/$target: added $added upstream files, kept $kept of ours"
}

fetch https://github.com/yuqinie98/PatchTST.git 2c68d0d PatchTST_supervised PatchTST_supervised
fetch https://github.com/thuml/iTransformer.git c2426e6 . iTransformer
fetch https://github.com/dongbeank/CATS.git 58854fc . CATS
