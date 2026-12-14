"""Сравнение с большой мультимодальной моделью: Qwen2.5-Omni-3B без дообучения (zero-shot).

Модель сама смотрит кадры видео и слушает звук, а мы спрашиваем у неё эмоцию.
Вместо свободного ответа берём вероятности шести слов-эмоций для первого токена ответа —
так получаются вероятности классов в том же формате, что у наших моделей
(results/preds_qwen_<режим>_emotion6.csv), и их можно сравнивать и объединять.

Режимы: av (видео + звук), video (только кадры), audio (только звук).
Проверяем на тех же 13 тестовых актёрах, что и наши модели.

Нужна видеокарта NVIDIA (~6 ГБ видеопамяти, модель грузится в 4 битах) и отдельное окружение:
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install "transformers>=4.52,<4.58" accelerate bitsandbytes av librosa soundfile pandas scikit-learn
Модель: huggingface Qwen/Qwen2.5-Omni-3B (~12 ГБ).

  python -m src.qwen.zero_shot --crema C:/datasets/CREMA-D --model C:/models/Qwen2.5-Omni-3B --mode av
Можно прервать и продолжить: уже обработанные клипы пропускаются.
"""

import argparse
import time
from pathlib import Path

import av
import librosa
import numpy as np
import pandas as pd
import torch

from src.common.crema_d import parse_clip_id
from src.common.labels import classes, to_scheme

LABELS = classes("emotion6")  # anger, disgust, fear, happy, neutral, sad
WORDS = {"anger": "anger", "disgust": "disgust", "fear": "fear",
         "happy": "happy", "neutral": "neutral", "sad": "sad"}
PROMPT = {
    "av": "Watch the person's face and listen to their voice.",
    "video": "Watch the person's face. There is no sound.",
    "audio": "Listen to the person's voice.",
}
QUESTION = (" Which emotion does the person express? Answer with exactly one word from this list: "
            "anger, disgust, fear, happy, neutral, sad.")
N_FRAMES = 8


def read_frames(path: Path, n: int = N_FRAMES) -> np.ndarray:
    """n равномерно взятых кадров видео, массив (n, H, W, 3)."""
    with av.open(str(path)) as c:
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    return np.stack([frames[i] for i in idx])


def load_model(model_dir: str):
    from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration
    proc = Qwen2_5OmniProcessor.from_pretrained(model_dir)
    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        model_dir, device_map="cuda", torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    return proc, model


def label_token_ids(tok) -> list[int]:
    ids = [tok.encode(WORDS[c], add_special_tokens=False)[0] for c in LABELS]
    if len(set(ids)) != len(ids):
        raise RuntimeError("У слов-эмоций совпадает первый токен")
    return ids


def predict(proc, model, ids, mode, video, audio) -> np.ndarray:
    content = []
    if mode in ("av", "video"):
        content.append({"type": "video", "video": "clip"})
    if mode in ("av", "audio"):
        content.append({"type": "audio", "audio": "clip"})
    content.append({"type": "text", "text": PROMPT[mode] + QUESTION})
    conv = [{"role": "system", "content": [{"type": "text", "text": "You are an expert in human emotions."}]},
            {"role": "user", "content": content}]
    text = proc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    kw = {}
    if mode in ("av", "video"):
        kw["videos"] = [video]
        kw["fps"] = 2.0
    if mode in ("av", "audio"):
        kw["audio"] = [audio]
    inputs = proc(text=text, return_tensors="pt", padding=True, **kw).to(model.device)
    for k, v in inputs.items():
        if torch.is_floating_point(v):
            inputs[k] = v.to(torch.bfloat16)
    with torch.no_grad():
        logits = model(**inputs).logits[0, -1].float()
    return torch.softmax(logits[ids], dim=0).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--crema", required=True, help="Папка CREMA-D (с AudioWAV и VideoFlash)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    ap.add_argument("--mode", default="av", choices=list(PROMPT))
    ap.add_argument("--split", default="data/splits/crema_d_split.csv")
    ap.add_argument("--part", default="test", help="test, val или all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    split = pd.read_csv(args.split)
    clips = split if args.part == "all" else split[split.split == args.part]
    if args.limit:
        clips = clips.head(args.limit)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out = Path(args.out) / f"preds_qwen_{args.mode}_emotion6.csv"
    done = set(pd.read_csv(out).clip_id) if out.exists() else set()
    todo = clips[~clips.clip_id.isin(done)]
    print(f"Клипов: {len(clips)}, уже готово: {len(done)}, осталось: {len(todo)}", flush=True)

    proc, model = load_model(args.model)
    ids = label_token_ids(proc.tokenizer)
    root, t0 = Path(args.crema), time.time()
    for i, row in enumerate(todo.itertuples(), 1):
        try:
            video = read_frames(root / "VideoFlash" / f"{row.clip_id}.flv") if args.mode != "audio" else None
            audio = librosa.load(root / "AudioWAV" / f"{row.clip_id}.wav", sr=16000)[0] if args.mode != "video" else None
            p = predict(proc, model, ids, args.mode, video, audio)
        except Exception as e:  # битый файл не должен останавливать весь прогон
            print(f"{row.clip_id}: ошибка {e}", flush=True)
            continue
        rec = {"clip_id": row.clip_id, "actor": row.actor, "split": row.split,
               "y_true": to_scheme(parse_clip_id(row.clip_id)["emotion"], "emotion6"),
               "y_pred": LABELS[int(p.argmax())], **{f"p_{c}": float(v) for c, v in zip(LABELS, p)}}
        pd.DataFrame([rec]).to_csv(out, mode="a", header=not out.exists(), index=False)
        if i % 50 == 0 or i == len(todo):
            print(f"{i}/{len(todo)}, {(time.time() - t0) / i:.2f} с на клип", flush=True)


if __name__ == "__main__":
    main()
