import os
from typing import List, Dict, Optional

from PIL import Image
import numpy as np
from ultralytics import YOLO

from label_studio_ml.model import LabelStudioMLBase
from label_studio_ml.response import ModelResponse
from label_studio_ml.utils import get_image_size


class NewModel(LabelStudioMLBase):
    """Custom ML Backend model for YOLO object detection"""

    def __init__(self, **kwargs):
        super(NewModel, self).__init__(**kwargs)
        # Путь к файлу весов внутри контейнера (или смонтированной папки)
        model_path = os.getenv("YOLO_MODEL_PATH", "/app/models/exp.pt")
        # Загружаем модель YOLO один раз при старте
        self.model = YOLO(model_path)
        # Кэшируем информацию о классах из label_config
        self.labels = self._extract_labels()

    def _extract_labels(self) -> List[str]:
        labels = []
        for tag_name, tag_info in self.parsed_label_config.items():
            if tag_info["type"] == "RectangleLabels":
                for label in tag_info.get("labels", []):
                    if isinstance(label, dict):
                        # Если это словарь (старый формат)
                        labels.append(label.get("value", label.get("label", "")))
                    elif isinstance(label, str):
                        # Новый формат: просто строка с названием метки
                        labels.append(label)
                    else:
                        print(f"Неожиданный тип метки: {type(label)} - {label}")
        return labels

    def _yolo_results_to_predictions(self, results, task, image_shape) -> List[Dict]:
        predictions = []
        img_height, img_width = image_shape[:2]
        print(f"[DEBUG] Image size: {img_width}x{img_height}")
        
        detections = results[0].boxes
        if detections is None:
            print("[DEBUG] No detections found by YOLO")
            return predictions

        print(f"[DEBUG] Number of raw detections: {len(detections)}")
        
        boxes = detections.xyxy.cpu().numpy()
        confs = detections.conf.cpu().numpy()
        class_ids = detections.cls.cpu().numpy().astype(int)

        print(f"[DEBUG] Available labels in model: {self.model.names}")
        print(f"[DEBUG] Labels expected from config: {self.labels}")

        for box, conf, cls_id in zip(boxes, confs, class_ids):
            label_name = self.model.names.get(cls_id, f"class_{cls_id}")
            print(f"[DEBUG] Detection: class={label_name} (id={cls_id}), confidence={conf:.3f}, box={box}")
            
            if self.labels and label_name not in self.labels:
                print(f"[DEBUG] Skipping because {label_name} not in {self.labels}")
                continue

            # ... остальной код без изменений (преобразование координат)
            x1, y1, x2, y2 = box
            x_rel = float(x1 / img_width)
            y_rel = float(y1 / img_height)
            w_rel = float((x2 - x1) / img_width)
            h_rel = float((y2 - y1) / img_height)
            score = float(conf)

            result_item = {
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "value": {
                    "x": x_rel * 100,
                    "y": y_rel * 100,
                    "width": w_rel * 100,
                    "height": h_rel * 100,
                    "rectanglelabels": [label_name]
                },
                "score": score
            }
            predictions.append(result_item)

        print(f"[DEBUG] Final predictions count: {len(predictions)}")
        return predictions

    def predict(self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs) -> ModelResponse:
        all_predictions = []
        for task in tasks:
            image_url = task.get('data', {}).get('image')
            if not image_url:
                print(f"Пропуск задачи {task.get('id')}: нет поля image")
                # Добавляем пустое предсказание, чтобы сохранить соответствие по количеству задач
                all_predictions.append({"result": [], "score": 0.0})
                continue

            try:
                local_path = self.get_local_path(image_url, task_id=task.get('id'))
                with Image.open(local_path) as img:
                    img_width, img_height = img.size

                results = self.model(local_path, imgsz=640, verbose=False)
                # _yolo_results_to_predictions теперь должна возвращать список результатов (каждый результат - это dict для одного бокса)
                results_list = self._yolo_results_to_predictions(results, task, (img_height, img_width))
                
                # Вычисляем общий score для задачи (например, максимальный среди боксов)
                max_score = max([res['score'] for res in results_list]) if results_list else 0.0
                
                # Формируем предсказание для одной задачи
                task_prediction = {
                    "result": results_list,   # список результатов (каждый соответствует одному боксу)
                    "score": max_score
                }
                all_predictions.append(task_prediction)
                
            except Exception as e:
                print(f"Ошибка при обработке задачи {task.get('id')}: {e}")
                # В случае ошибки добавляем пустое предсказание, чтобы количество совпадало
                all_predictions.append({"result": [], "score": 0.0})
                continue

        return ModelResponse(predictions=all_predictions)

    def fit(self, event, data, **kwargs):
        """
        Опционально: вызывается при создании/изменении аннотаций.
        Здесь можно реализовать дообучение, но для YOLO это может быть долго.
        """
        print(f"fit() вызван с event={event}, data={data}")
        # Сохраняем в кэш информацию о последнем событии (необязательно)
        self.set('last_event', event)
        print('fit() completed.')