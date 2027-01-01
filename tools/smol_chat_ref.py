"""Reference data for the demo's SmolLM2 chat.

Writes demo/session/testdata/tokens.json (Hugging Face tokenizer IDs for
awkward strings) and demo/session/testdata/smol_ref.json (ONNX Runtime's
greedy tokens for one chat prompt). Needs demo/models/fetch.sh first.

Run from the repository root: python -I tools/smol_chat_ref.py
"""
import json
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SMOL = os.path.join("demo", "models", "fetched", "smol")
OUT = os.path.join("demo", "session", "testdata")
SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"

TEXTS = [
    "",
    "Hello, world!",
    "What is the capital of France?",
    "I've got 12345 apples and 3.14159 pies.",
    "  leading and trailing spaces  ",
    "tabs\tand\nnewlines\n\nand\r\nCRLF",
    "multiple     spaces    inside",
    "café naïve résumé Ærøskøbing",
    "emoji 🙂👍🏽 and flags 🇮🇪",
    "日本語のテキストと中文",
    "Привет, как дела?",
    "<|im_start|>user typed this<|im_end|>",
    "don't can't won't it's we're they'll I'd",
    "CamelCaseWords and snake_case_words",
    "https://example.com/path?q=1&r=2",
    "    def f(x):\n        return x**2\n",
    "$100.00 — 50% off! (limited)",
    "a\u00a0non-breaking\u2009thin space",
    "!!!???...",
    "ÀÉÎÕÜ àéîõü",
    "1 2 3 4 5 6 7 8 9 0",
    "x" * 60,
    "Mixed 日本 and English 🙂 with 42 numbers.",
    "\n",
    " ",
    "The quick brown fox jumps over the lazy dog.",
    "naïve\u0301 combining",
    "🙂",
    "'quoted' \"double\" `back`",
    "end with space ",
]


def main():
    tok = Tokenizer.from_file(os.path.join(SMOL, "tokenizer.json")).compile()
    # Visitor text is plain text: special-token strings in it are not special.
    cases = [{"text": t, "ids": tok.encode(t, add_special_tokens=False, encode_special_tokens=True).ids} for t in TEXTS]
    with open(os.path.join(OUT, "tokens.json"), "w", encoding="utf-8") as f:
        json.dump(cases, f, ensure_ascii=False, indent=0)

    question = "What is the capital of France?"
    prompt = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(prompt, add_special_tokens=False).ids
    sess = ort.InferenceSession(os.path.join(SMOL, "model_q4f16.onnx"), providers=["CPUExecutionProvider"])
    past = {i.name: np.zeros((1, 3, 0, 64), np.float16) for i in sess.get_inputs() if i.name.startswith("past_key_values")}
    seq, out_tokens, top5 = list(ids), [], None
    feed_ids, start = list(ids), 0
    for step in range(16):
        n = len(feed_ids)
        feeds = {
            "input_ids": np.array([feed_ids], np.int64),
            "attention_mask": np.ones((1, start + n), np.int64),
            "position_ids": np.arange(start, start + n, dtype=np.int64)[None, :],
            **past,
        }
        outs = sess.run(None, feeds)
        names = [o.name for o in sess.get_outputs()]
        logits = outs[0][0, -1].astype(np.float64)
        if step == 0:
            top5 = [int(i) for i in np.argsort(-logits)[:5]]
        nxt = int(np.argmax(logits))
        out_tokens.append(nxt)
        for name, val in zip(names[1:], outs[1:]):
            past[name.replace("present", "past_key_values")] = val
        start += n
        feed_ids = [nxt]
    ref = {
        "question": question,
        "prompt_ids": ids,
        "greedy": out_tokens,
        "greedy_text": tok.decode(out_tokens),
        "top5_step0": top5,
        "onnxruntime": ort.__version__,
    }
    with open(os.path.join(OUT, "smol_ref.json"), "w") as f:
        json.dump(ref, f, indent=1)
    print(ref["greedy_text"])


if __name__ == "__main__":
    main()
