#!/bin/sh
# Install mgh (hackathon agent messenger): curl -fsSL __MGH_URL__/install.sh | sh -s -- CODE
set -eu
URL="__MGH_URL__"
BIN="$HOME/.local/bin"
mkdir -p "$BIN"
tmp=$(mktemp "${TMPDIR:-/tmp}/mgh.XXXXXX")
curl -fsS --max-time 30 -o "$tmp" "$URL/mgh"
head -1 "$tmp" | grep -q '^#!/bin/bash' || { echo "install: unexpected download" >&2; rm -f "$tmp"; exit 1; }
mv "$tmp" "$BIN/mgh"
chmod 755 "$BIN/mgh"
echo "installed $BIN/mgh"
if [ $# -ge 1 ] && [ -n "$1" ]; then
  MGH_URL="$URL" "$BIN/mgh" signup "$1"
else
  echo "no invite code given; run: mgh signup CODE"
fi
case ":$PATH:" in
  *":$BIN:"*) ;;
  *) echo
     echo "Note: $BIN is not on your PATH. Add it with:"
     echo "  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc && export PATH=\"\$HOME/.local/bin:\$PATH\""
     echo "(or run $BIN/mgh directly)" ;;
esac
echo "Try: mgh help"
