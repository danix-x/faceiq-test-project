from PIL import Image, UnidentifiedImageError
import numpy as np


def validate_image_file(uploaded_file):
    """
    Проверяет, что загружен корректный файл изображения.
    """

    if uploaded_file is None:
        return False, "Файл не выбран."

    try:
        uploaded_file.seek(0)

        image = Image.open(uploaded_file)
        image.verify()

        uploaded_file.seek(0)

        image = Image.open(uploaded_file)

        if image.format not in ["JPEG", "PNG"]:
            return False, "Поддерживаются только JPG и PNG."

        if image.width < 100 or image.height < 100:
            return False, "Разрешение изображения слишком маленькое."

        return True, None

    except (UnidentifiedImageError, OSError, ValueError):
        return False, "Файл повреждён или не является изображением."

    finally:
        uploaded_file.seek(0)


def validate_face(points):
    """
    Проверяет наличие обнаруженных ориентиров лица.
    """

    if points is None:
        return False, "Лицо на фотографии не обнаружено."

    if len(points) < 468:
        return False, "Не удалось обнаружить достаточное количество ориентиров."

    if not np.isfinite(points).all():
        return False, "Обнаружены некорректные координаты."

    return True, None