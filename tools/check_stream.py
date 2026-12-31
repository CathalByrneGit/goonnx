"""Run independent, stateful Silero VAD comparisons from the repository root."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort


def generate(session, rate, dest):
    rng = np.random.default_rng(rate)
    size, overlap = rate * 32 // 1000, rate * 4 // 1000
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros(overlap, dtype=np.float32)
    inputs, scores, states = [], [], []
    for frame in range(96):
        samples = np.arange(size) + frame * size
        # Six blocks, with silence at both ends and an abrupt change of level.
        level = [0, .003, .1, .6, .05, 0][frame // 16]
        audio = level * (np.sin(samples * 2 * np.pi * 220 / rate)
                         + .25 * rng.uniform(-1, 1, size))
        chunk = np.concatenate((context, audio.astype("float32")))
        context = chunk[-overlap:]
        score, state = session.run(None, {"input": chunk[None], "state": state,
                                          "sr": np.array(rate, dtype=np.int64)})
        inputs.append(chunk)
        scores.append(score)
        states.append(state)
    for name, array in (("x", inputs), ("scores", scores), ("states", states)):
        np.save(dest / f"{rate}_{name}.npy", np.stack(array))


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    with tempfile.TemporaryDirectory() as temp:
        for rate in (8000, 16000):
            generate(session, rate, Path(temp))
        subprocess.run(["go", "test", "-count=1", "-v", "-run", "^TestSileroStream$", "."],
                       check=True, env=dict(os.environ, SILERO_MODEL=str(path),
                                            SILERO_REFERENCES=temp))
