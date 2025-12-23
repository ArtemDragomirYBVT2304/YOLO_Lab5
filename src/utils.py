import cv2
import numpy as np
from pathlib import Path
import albumentations as A


class Augmentor:
    """Класс для аугментации данных"""

    def __init__(self):
        self.transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.RandomGamma(p=0.2),
            A.RGBShift(p=0.2),
            A.Blur(blur_limit=3, p=0.1),
            A.MedianBlur(blur_limit=3, p=0.1),
            A.ToGray(p=0.1),
            A.CLAHE(p=0.1),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    def augment_image(self, image, bboxes, class_labels):
        """Аугментация одного изображения"""
        augmented = self.transform(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels
        )
        return augmented['image'], augmented['bboxes'], augmented['class_labels']


def create_sample_predictions(model, test_images_dir, output_dir, num_samples=5):
    """Создание примеров предсказаний"""
    import random
    from ultralytics import YOLO

    # Получаем случайные тестовые изображения
    test_images = list(Path(test_images_dir).glob("*.jpg"))
    if len(test_images) > num_samples:
        sample_images = random.sample(test_images, num_samples)
    else:
        sample_images = test_images

    # Создаем предсказания
    for img_path in sample_images:
        results = model(str(img_path))

        # Визуализируем результаты
        for r in results:
            im_array = r.plot()
            output_path = output_dir / f"pred_{img_path.name}"
            cv2.imwrite(str(output_path), im_array)

    print(f"Создано {len(sample_images)} примеров предсказаний")


def calculate_f1_score(precision, recall):
    """Расчет F1-score"""
    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)