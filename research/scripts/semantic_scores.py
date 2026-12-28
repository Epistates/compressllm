"""CPU scoring for the two pinned exports in docs/semantic-pilot.md. Local files only."""
import math

import numpy as np
import onnxruntime as ort
from safetensors.numpy import load_file
from tokenizers import Tokenizer


def encoder(path, *, gemma, token_counts=None):
    ort.disable_telemetry_events()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>" if gemma else "[PAD]"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    filename = "model_q4.onnx" if gemma else "model_qint8_arm64.onnx"
    session = ort.InferenceSession(str(path / "onnx" / filename), sess_options=opts,
                                   providers=["CPUExecutionProvider"])
    if not gemma:
        # This ONNX file ends at the transformer. Apply the published CLS scoring head.
        dense, norm, output = (load_file(str(path / part / "model.safetensors"))
                               for part in ("2_Dense", "3_LayerNorm", "4_Dense"))

    def batch(inputs):
        tokens = tokenizer.encode_batch(inputs)
        arrays = dict(input_ids=np.array([t.ids for t in tokens], dtype=np.int64),
                      attention_mask=np.array([t.attention_mask for t in tokens], dtype=np.int64))
        if token_counts is not None:
            if any(t.overflowing for t in tokens):
                raise ValueError("truncated model input")
            token_counts.update(zip(inputs, arrays["attention_mask"].sum(axis=1).tolist(), strict=True))
        if gemma:
            for modality in ("audio", "image", "video"):
                arrays[modality + "_features"] = np.zeros((0, 512), np.float32)
            vectors = session.run(["sentence_embedding"], arrays)[0]
            return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        h = session.run(None, arrays)[0][:, 0, :] @ dense["linear.weight"].T
        h = h * (1 + np.vectorize(math.erf)(h / np.sqrt(2))) / 2
        h = (h - h.mean(axis=1, keepdims=True)) / np.sqrt(h.var(axis=1, keepdims=True) + 1e-5)
        h = h * norm["norm.weight"] + norm["norm.bias"]
        return (h @ output["linear.weight"].T + output["linear.bias"]).ravel()

    return batch


def predict(batch, items, size=16):
    items = sorted(items, key=lambda x: (len(x) if isinstance(x, str) else sum(map(len, x)), x))
    result = {}
    for start in range(0, len(items), size):
        chunk = items[start:start + size]
        values = batch(chunk)
        if not np.isfinite(values).all():
            raise ValueError("invalid model output")
        result.update(zip(chunk, values, strict=True))
    return result


def score_lines(root, pairs):
    queries = {q: "task: question answering | query: " + q for q, _ in pairs}
    docs = {d: "title: none | text: " + d for _, d in pairs}
    vectors = predict(encoder(root / "gemma", gemma=True), set(queries.values()) | set(docs.values()))
    cosine = {(q, d): vectors[queries[q]] @ vectors[docs[d]] for q, d in pairs}
    rerank = encoder(root / "ettin", gemma=False)
    return cosine, predict(rerank, pairs), lambda windows: predict(rerank, windows, 12)
