#!/usr/bin/env bash
# Bundles everything driver.py depends on into colab_bundle.zip.
# driver.py itself is left out: paste it into a Colab cell instead.
set -euo pipefail

cd "$(dirname "$0")"

OUT="colab_bundle.zip"
FILES=(
  dataset.py
  generate.py
  llm.py
  tokenizer.py
  trainer.py
  utils.py
  requirements.txt
)

for f in "${FILES[@]}"; do
  [[ -f "$f" ]] || { echo "Missing $f" >&2; exit 1; }
done

rm -f "$OUT"
zip -q "$OUT" "${FILES[@]}"

echo "Created $OUT:"
unzip -l "$OUT"
cat <<'EOF'

In Colab, upload the zip and run this in a cell before pasting driver.py:

    !unzip -o colab_bundle.zip
    !pip install -q -r requirements.txt
EOF
