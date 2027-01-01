"""Reference data for the demo's speech-to-text tests.

Writes demo/session/testdata/speech.wav (16 kHz mono int16) from the
LibriSpeech sample Hugging Face uses in its tests (CC BY 4.0), and
speech_features.npy from Hugging Face's CohereAsrFeatureExtractor with
dither off.

With --ort MODEL_DIR TOKENIZER, also writes transcribe_ref.json: the prompt
ids and ONNX Runtime's greedy tokens and text for the Earshot 4-bit
conversion, fed the Hugging Face features.

Usage: python -I tools/transcribe_ref.py PARQUET [--ort DIR TOKENIZER]
"""
import io
import json
import os
import sys
import wave

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "demo", "session", "testdata")
PROMPT = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", "<|verbatim|>", "<|en|>"]
EOS, MAX = 3, 448


def speech(parquet):
    row = pq.read_table(parquet).slice(0, 1)
    audio = row.column("audio")[0].as_py()
    pcm, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="int16")
    assert rate == 16000 and pcm.ndim == 1, (rate, pcm.shape)
    path = os.path.join(OUT, "speech.wav")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())
    return pcm.astype(np.float32) / 32768, row.column("text")[0].as_py()


def features(pcm):
    fe = CohereAsrFeatureExtractor(feature_size=128, sampling_rate=16000, n_fft=512, win_length=400,
                                   hop_length=160, preemphasis=0.97, dither=0.0)
    f = np.ascontiguousarray(fe(pcm, sampling_rate=16000, return_tensors="np")["input_features"], np.float32)
    np.save(os.path.join(OUT, "speech_features.npy"), f)
    return f


def ort(feats, model_dir, tokenizer):
    import onnxruntime as rt
    tok = json.load(open(tokenizer, encoding="utf-8"))
    vocab = {t["content"]: t["id"] for t in tok.get("added_tokens", [])}
    vocab.update(tok["model"]["vocab"] if isinstance(tok["model"]["vocab"], dict) else
                 {p[0]: i for i, p in enumerate(tok["model"]["vocab"])})
    inv = {i: t for t, i in vocab.items()}
    ids = [vocab[t] for t in PROMPT]
    enc = rt.InferenceSession(os.path.join(model_dir, "encoder.onnx"))
    dec = rt.InferenceSession(os.path.join(model_dir, "decoder.onnx"))
    cross = dict(zip([o.name for o in enc.get_outputs()], enc.run(None, {"features": feats})))
    names = [i.name for i in dec.get_inputs()]
    layers = sum(1 for n in names if n.startswith("past_k_"))
    kv = {i.name: i for i in dec.get_inputs()}
    past = {}
    for l in range(layers):
        shp = [d if isinstance(d, int) else 0 for d in kv[f"past_k_{l}"].shape]
        shp[0] = 1
        past[f"past_k_{l}"] = np.zeros(shp, np.float32)
        past[f"past_v_{l}"] = np.zeros(shp, np.float32)
    out, feed, total = [], ids, 0
    while len(out) < MAX:
        total += len(feed)
        feeds = {"input_ids": np.array([feed], np.int64), "seqlens_k": np.array([total - 1], np.int32),
                 "total_seq_len": np.array(total, np.int32), **past}
        feeds.update({n: v for n, v in cross.items() if n in names})
        feeds = {n: v for n, v in feeds.items() if n in names}
        res = dict(zip([o.name for o in dec.get_outputs()], dec.run(None, feeds)))
        lg = res["logits"]
        nxt = int(np.argmax(lg.reshape(-1, lg.shape[-1])[-1]))
        for l in range(layers):
            past[f"past_k_{l}"], past[f"past_v_{l}"] = res[f"present_k_{l}"], res[f"present_v_{l}"]
        if nxt == EOS:
            break
        out.append(nxt)
        feed = [nxt]
    pieces = [inv[i] for i in out if not inv[i].startswith("<|")]
    text = "".join(pieces).replace("▁", " ").strip()
    json.dump({"prompt_ids": ids, "tokens": out, "text": text}, open(os.path.join(OUT, "transcribe_ref.json"), "w"), indent=1)
    return text


def main():
    pcm, said = speech(sys.argv[1])
    f = features(pcm)
    print("features", f.shape, "reference text:", said)
    if "--ort" in sys.argv:
        i = sys.argv.index("--ort")
        print("ORT:", ort(f, sys.argv[i + 1], sys.argv[i + 2]))


if __name__ == "__main__":
    main()
