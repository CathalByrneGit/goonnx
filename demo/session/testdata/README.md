# Test data

- `speech.wav`: LibriSpeech dev-clean utterance 1272-128104-0000 ("Mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel"), from Hugging Face's `hf-internal-testing/librispeech_asr_dummy`. LibriSpeech is by Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, from LibriVox recordings, under CC BY 4.0.
- `speech_features.npy`: Hugging Face's `CohereAsrFeatureExtractor` features for that clip, dither off. `transcribe_ref.json`: ONNX Runtime's greedy transcript. Both are written by `tools/transcribe_ref.py`.
- `tokens.json`, `smol_ref.json`: tokenizer and ONNX Runtime references for the chat model, written by `tools/smol_chat_ref.py`.
