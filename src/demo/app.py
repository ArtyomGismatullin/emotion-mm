"""MVP-демо (роль 4): видео с вебкамеры + звук -> эмоция / валентность.

Заготовка. План:
  1. Gradio-интерфейс: gr.Video(sources=["webcam"]) — короткая запись 3–5 секунд.
  2. Из записи вытащить аудиодорожку (ffmpeg) и кадры.
  3. Прогнать те же экстракторы, что и при обучении (AU и eGeMAPS).
  4. Загрузить обученные модели (сохранить их через joblib в train_tabular.run),
     получить вероятности и слить их с весом из results/metrics_late_*.json.
  5. Показать вероятности классов столбиками.

  pip install gradio
  python -m src.demo.app
"""


def predict(video_path: str) -> dict:
    raise NotImplementedError("Заполнить после того, как обе модели обучены и сохранены")


if __name__ == "__main__":
    import gradio as gr

    gr.Interface(fn=predict, inputs=gr.Video(sources=["webcam"]), outputs=gr.Label(num_top_classes=3),
                 title="Эмоции по лицу и голосу").launch()
