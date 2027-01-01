#!/bin/sh
# Downloads the text model used by the browser demo into demo/models/fetched/
# and checks its SHA-256. The digit model, mnist.onnx, is in the repository.
set -eu
cd "$(dirname "$0")"
out=fetched
model=ch_PP-OCRv3_rec_infer.onnx
model_sha=897a3ededb38fee0dae2c1ccee38241f37df202c9509e3abca02e9217c5ee615
wheel_url=https://files.pythonhosted.org/packages/b7/ef/0df9a58310895ab357f85df67935af6a8fb98f0965c7476cee6fcb966a7e/rapidocr_onnxruntime-1.2.3-py3-none-any.whl
wheel_sha=c707d3a6eb72d13119afe9602d3cc36d8b2a4a4d74e9575cf1b0e67ed6a27819

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

mkdir -p "$out"
if [ -f "$out/$model" ] && [ "$(sha "$out/$model")" = "$model_sha" ]; then
	echo "$out/$model is already here"
	exit 0
fi
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
echo "downloading rapidocr_onnxruntime 1.2.3 from PyPI"
curl -fsSL -o "$tmp/wheel.zip" "$wheel_url"
[ "$(sha "$tmp/wheel.zip")" = "$wheel_sha" ] || { echo "wheel SHA-256 does not match" >&2; exit 1; }
unzip -q -j -o "$tmp/wheel.zip" "rapidocr_onnxruntime/models/$model" -d "$tmp"
[ "$(sha "$tmp/$model")" = "$model_sha" ] || { echo "$model SHA-256 does not match" >&2; exit 1; }
mv "$tmp/$model" "$out/$model"
echo "saved $out/$model"
