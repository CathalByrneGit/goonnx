#!/bin/sh
# Downloads the models the browser demo and its tests use into
# demo/models/fetched/ and checks each SHA-256. The digit model, mnist.onnx,
# is in the repository.
#
#   text model: PP-OCRv3 recognition, from the rapidocr_onnxruntime wheel
#   chat model: SmolLM2-135M-Instruct, 4-bit, and its tokenizer, from Hugging Face
#   speech model: Cohere Transcribe 2 Nano, Earshot's 4-bit ONNX conversion,
#     and Cohere's tokenizer, from Hugging Face
#
# The page itself downloads the chat and speech models from Hugging Face; the
# copies here are for the tests. "fetch.sh text" fetches only the text model, which is all
# building the site needs.
set -eu
cd "$(dirname "$0")"
out=fetched

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
have() { [ -f "$1" ] && [ "$(sha "$1")" = "$2" ]; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$out/smol" "$out/transcribe"

model=ch_PP-OCRv3_rec_infer.onnx
model_sha=897a3ededb38fee0dae2c1ccee38241f37df202c9509e3abca02e9217c5ee615
wheel_url=https://files.pythonhosted.org/packages/b7/ef/0df9a58310895ab357f85df67935af6a8fb98f0965c7476cee6fcb966a7e/rapidocr_onnxruntime-1.2.3-py3-none-any.whl
wheel_sha=c707d3a6eb72d13119afe9602d3cc36d8b2a4a4d74e9575cf1b0e67ed6a27819
if have "$out/$model" "$model_sha"; then
	echo "$out/$model is already here"
else
	echo "downloading rapidocr_onnxruntime 1.2.3 from PyPI"
	curl -fsSL --retry 5 --retry-all-errors -o "$tmp/wheel.zip" "$wheel_url"
	[ "$(sha "$tmp/wheel.zip")" = "$wheel_sha" ] || { echo "wheel SHA-256 does not match" >&2; exit 1; }
	unzip -q -j -o "$tmp/wheel.zip" "rapidocr_onnxruntime/models/$model" -d "$tmp"
	[ "$(sha "$tmp/$model")" = "$model_sha" ] || { echo "$model SHA-256 does not match" >&2; exit 1; }
	mv "$tmp/$model" "$out/$model"
	echo "saved $out/$model"
fi

[ "${1:-}" = text ] && exit 0

smol=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac
for entry in \
	"onnx/model_q4f16.onnx model_q4f16.onnx 9358cd4ce037c304621f8c194a525607ae7c5ea73239fcae4c21bd02f2e34ff7" \
	"tokenizer.json tokenizer.json 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"; do
	set -- $entry
	if have "$out/smol/$2" "$3"; then
		echo "$out/smol/$2 is already here"
		continue
	fi
	echo "downloading SmolLM2 $2 from Hugging Face"
	curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 -o "$tmp/$2" "$smol/$1"
	[ "$(sha "$tmp/$2")" = "$3" ] || { echo "$2 SHA-256 does not match" >&2; exit 1; }
	mv "$tmp/$2" "$out/smol/$2"
	echo "saved $out/smol/$2"
done

# Cohere Transcribe 2 Nano: encoder and decoder with their external weights,
# then the tokenizer from Cohere's own repository.
earshot=https://huggingface.co/rjwittams/cohere-transcribe-2-nano-onnx-q4/resolve/9cc0018099d977756fb517f2f03c118a7661b661
cohere=https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/d99838e261282b5198596c33d7a106ca66230ff0
for entry in \
	"$earshot/encoder.onnx encoder.onnx 54c4b2730e5ab9d4aa07fe8fe5f2c12d6119be672cfe2fab8a3dab5e4caff162" \
	"$earshot/encoder.onnx.data encoder.onnx.data e16816f27c11cfb0eb1f18ea5b74cf679a46cbea73710607368637e0b7ef63ff" \
	"$earshot/decoder.onnx decoder.onnx f08f34ae80458cd74e5a5eae16947b8eeb0f3a569c5df50ce80955e72d35748e" \
	"$earshot/decoder.onnx.data decoder.onnx.data 2de24f541f534126dbda64d8d4eb2aa6dac2bcd8f210143736a7383e36d5405e" \
	"$cohere/tokenizer.json tokenizer.json e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"; do
	set -- $entry
	if have "$out/transcribe/$2" "$3"; then
		echo "$out/transcribe/$2 is already here"
		continue
	fi
	echo "downloading Cohere Transcribe $2 from Hugging Face"
	curl -fsSL --retry 5 --retry-all-errors --retry-delay 10 -o "$tmp/$2" "$1"
	[ "$(sha "$tmp/$2")" = "$3" ] || { echo "$2 SHA-256 does not match" >&2; exit 1; }
	mv "$tmp/$2" "$out/transcribe/$2"
	echo "saved $out/transcribe/$2"
done
