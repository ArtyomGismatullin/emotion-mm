"""Модель 1 (лицо), шаг 1: Action Units для каждого клипа -> data/features/face_au.csv

Два бэкенда:
  openface — OpenFace 2.0, утилита FeatureExtraction (собрать по инструкции из
             https://github.com/TadasBaltrusaitis/OpenFace/wiki). Выдаёт по кадру
             интенсивности AUxx_r (0..5) и наличие AUxx_c (0/1).
  pyfeat   — Py-Feat (pip install py-feat). API между версиями меняется:
             если упадёт, сверьтесь с https://py-feat.org.

Покадровые AU сворачиваются в один вектор на клип: mean / std / max по интенсивностям
и доля кадров с AU для наличия. Кадры, где лицо не найдено, отбрасываются.

Windows: готовая сборка OpenFace 2.2.0 (OpenFace_2.2.0_win_x64.zip со страницы релизов).
Детектор по умолчанию (CE-CLM) требует отдельно скачать CEN patch experts
(download_models.ps1 в папке OpenFace). Без них работает детектор CLNF из коробки:
  --openface-model model/main_clnf_general.txt
Путь к модели — относительно папки с FeatureExtraction.exe.

Примеры:
  python -m src.face.extract_au --backend openface --openface-bin C:/tools/OpenFace/FeatureExtraction.exe          --openface-model model/main_clnf_general.txt --limit 20
  python -m src.face.extract_au --backend pyfeat --limit 20   # быстрый пробный прогон
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


def aggregate_au_frames(frames: pd.DataFrame) -> dict:
    """Свернуть покадровую таблицу AU в признаки клипа.

    Понимает колонки OpenFace (AU01_r, AU01_c, success, confidence)
    и Py-Feat (AU01, AU02, ...).
    """
    frames = frames.rename(columns=lambda c: c.strip())  # в CSV OpenFace имена с пробелами
    if "success" in frames.columns:
        frames = frames[frames["success"] == 1]
    feats = {"n_frames": len(frames)}
    if frames.empty:
        return feats
    intensity = [c for c in frames.columns if c.startswith("AU") and (c.endswith("_r") or c[2:].isdigit())]
    presence = [c for c in frames.columns if c.startswith("AU") and c.endswith("_c")]
    for c in intensity:
        base = c[:-2] if c.endswith("_r") else c
        feats[f"{base}_mean"] = frames[c].mean()
        feats[f"{base}_std"] = frames[c].std(ddof=0)
        feats[f"{base}_max"] = frames[c].max()
    for c in presence:
        feats[f"{c[:-2]}_rate"] = frames[c].mean()
    return feats


LFS_POINTER_MAX_BYTES = 1024  # непрокачанный файл Git LFS — текстовый указатель на ~130 байт


def run_openface(video_path: str, openface_bin: str, model: str = "") -> pd.DataFrame:
    cmd = [openface_bin, "-f", str(Path(video_path).resolve()), "-aus", "-q"]
    if model:
        cmd += ["-mloc", model]
    with tempfile.TemporaryDirectory() as tmp:
        # запускаем из папки OpenFace: пути к моделям у него относительные
        subprocess.run(cmd + ["-out_dir", tmp], check=True, capture_output=True,
                       cwd=Path(openface_bin).resolve().parent)
        csv = next(Path(tmp).glob("*.csv"))
        return pd.read_csv(csv)


_PYFEAT_DETECTOR = None


def run_pyfeat(video_path: str, skip_frames: int = 5) -> pd.DataFrame:
    global _PYFEAT_DETECTOR
    if _PYFEAT_DETECTOR is None:
        from feat import Detector  # ленивый импорт: тяжёлая библиотека
        _PYFEAT_DETECTOR = Detector()
    fex = _PYFEAT_DETECTOR.detect_video(video_path, skip_frames=skip_frames)
    return pd.DataFrame(fex.aus)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="data/crema_d_index.csv")
    ap.add_argument("--out", default="data/features/face_au.csv")
    ap.add_argument("--backend", choices=["openface", "pyfeat"], default="openface")
    ap.add_argument("--openface-bin", default="FeatureExtraction")
    ap.add_argument("--openface-model", default="",
                    help="Модель детектора лица, например model/main_clnf_general.txt (без CEN-файлов)")
    ap.add_argument("--limit", type=int, default=0, help="Обработать только первые N клипов (для проверки)")
    args = ap.parse_args()

    index = pd.read_csv(args.index, keep_default_na=False)
    index = index[index.video_path != ""]
    if args.limit:
        index = index.head(args.limit)

    done = set()
    out = Path(args.out)
    if out.exists():  # продолжаем с места остановки: обработка всех клипов долгая
        done = set(pd.read_csv(out)["clip_id"])
    out.parent.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(index.itertuples(), 1):
        if row.clip_id in done:
            continue
        if Path(row.video_path).stat().st_size < LFS_POINTER_MAX_BYTES:
            print(f"[{i}] {row.clip_id}: файл не скачан (указатель Git LFS), выполните git lfs pull")
            continue
        try:
            frames = (run_openface(row.video_path, args.openface_bin, args.openface_model)
                      if args.backend == "openface"
                      else run_pyfeat(row.video_path))
            feats = {"clip_id": row.clip_id, **aggregate_au_frames(frames)}
        except Exception as e:  # один битый файл не должен ронять весь прогон
            print(f"[{i}] {row.clip_id}: ошибка {e}")
            continue
        pd.DataFrame([feats]).to_csv(out, mode="a", header=not out.exists(), index=False)
        if i % 50 == 0:
            print(f"[{i}/{len(index)}] готово")
    print(f"Сохранено: {out}")


if __name__ == "__main__":
    main()
