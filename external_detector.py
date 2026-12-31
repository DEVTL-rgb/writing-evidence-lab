"""冻结的中文 BERT 检测基线。只在本机对固定样本推理，不读取标签或调整阈值。

首次运行 python external_detector.py --download
后续运行 python external_detector.py
可另设 --input、--output、--info、--model-dir 和 --threads。
"""
import argparse
import csv
import hashlib
import json
import platform
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tokenizers


ROOT = Path(__file__).resolve().parent
SOURCE = "https://huggingface.co/Eslzzyl/aigc-detector-zh-onnx"
REVISION = "e6c77fd62955fac134e76deb5396806f6d35fd30"
WEIGHTS = "onnx/model_quantized.onnx"
VOCAB = "tokenizer.json"
SHA256 = {
    WEIGHTS: "57e5ec316f7ce764e94ba4f301cf492f3f22f22ea0cd3b385ebad847a42de40c",
    VOCAB: "e3664152464ac6604e88e0b5348cb0819f5e2b75dc0a3f976dd4ab5058441b01",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_asset(folder, remote, download):
    """下载固定版本的两份资源，不执行远程 Python 文件。"""
    path = folder / Path(remote).name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"缺少 {path}，请指定 --download 或 --model-dir")
        folder.mkdir(exist_ok=True, parents=True)
        url = f"{SOURCE}/resolve/{REVISION}/{remote}"
        print("Downloading", remote, flush=True)
        temp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=180) as response, temp.open("wb") as file:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                file.write(chunk)
        if digest(temp) != SHA256[remote]:
            raise ValueError(f"下载内容不完整或文件校验失败，未载入 {temp}")
        temp.replace(path)
    if digest(path) != SHA256[remote]:
        raise ValueError(f"模型资源校验失败，未载入 {path}")
    return path


def read_inputs(path):
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig") as src:
        for number, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            uid, text = row["uid"], row["text"]
            if not isinstance(uid, str) or not uid.strip() or uid in seen:
                raise ValueError(f"第 {number} 行 uid 为空、类型错误或重复")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"第 {number} 行 text 为空或类型错误")
            rows.append((uid, text))
            seen.add(uid)
    if not rows:
        raise ValueError("输入文件没有可测样本")
    return rows


def infer_one(session, encoding):
    inputs = {"input_ids": encoding.ids, "attention_mask": encoding.attention_mask,
              "token_type_ids": encoding.type_ids}
    feed = {name: np.asarray([values], dtype=np.int64) for name, values in inputs.items()}
    logits = session.run(None, feed)[0]
    if logits.shape != (1, 2) or not np.isfinite(logits).all():
        raise ValueError("检测器输出维度或数值异常")
    # 模型卡规定 logits 第 0 列为 Human_Written，第 1 列为 AI_Generated。
    z = logits[0].astype(np.float64)
    exp_z = np.exp(z - z.max())
    return float(exp_z[1] / exp_z.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/eval_inputs.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/external_scores.csv")
    parser.add_argument("--info", type=Path, help="默认与输出同目录的 external_info.json")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/external")
    parser.add_argument("--download", action="store_true", help="缺少资源时从指定提交下载")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    info = args.info or args.output.with_name("external_info.json")
    if len({p.resolve() for p in (info, args.input, args.output)}) != 3 or args.threads <= 0:
        parser.error("输入、输出、元数据文件应各不相同，且线程数须为正数")
    rows = read_inputs(args.input)
    input_hash = digest(args.input)
    weights = checked_asset(args.model_dir, WEIGHTS, args.download)
    vocab = checked_asset(args.model_dir, VOCAB, args.download)

    tok = tokenizers.Tokenizer.from_file(str(vocab))
    tok.enable_truncation(max_length=512, direction="right")
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(weights), sess_options=opts, providers=["CPUExecutionProvider"])

    start = time.perf_counter()
    cache, results = {}, []
    for i, (uid, text) in enumerate(rows, 1):
        enc = tok.encode(text)
        # 每条单独推理，避免动态量化的标度受批内其他样本影响。
        key = (tuple(enc.ids), tuple(enc.attention_mask), tuple(enc.type_ids))
        if key not in cache:
            cache[key] = infer_one(session, enc)
        score = cache[key]
        results.append((uid, score, int(score > 0.5), len(enc.ids), int(bool(enc.overflowing))))
        if i % 100 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} rows, {len(cache)} runs, {time.perf_counter()-start:.1f}s", flush=True)

    elapsed = time.perf_counter() - start
    if input_hash != digest(args.input):
        raise ValueError("推理期间输入文件发生变化，结果未写入")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    info.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["uid", "score", "pred_default", "tokens", "truncated"])
        writer.writerows(results)

    meta = {
        "model": SOURCE, "revision": REVISION, "sha256": SHA256,
        "original": "https://huggingface.co/yuchuantian/AIGC_detector_zhv3",
        "architecture": "BertForSequenceClassification, dynamic INT8 ONNX",
        "training_overlap": "未掌握完整训练集清单，不能排除与 HC3 存在交集。",
        "meaning": "score 为 AI_Generated 类 softmax 输出，未校准，不能解释为作者身份的概率。",
        "pred_default": "1 if score > 0.5 else 0", "positive_index": 1,
        "token_limit_including_specials": 512, "truncation_side": "right",
        "input_sha256": input_hash, "output_sha256": digest(args.output),
        "rows": len(rows), "truncated_rows": sum(row[-1] for row in results),
        "unique_model_inputs": len(cache), "batch_size": 1,
        "seconds_tokenization_and_inference": round(elapsed, 4),
        "provider": session.get_providers()[0], "threads": args.threads,
        "python": platform.python_version(), "numpy": np.__version__,
        "onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__,
    }
    info.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
