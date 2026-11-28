import numpy as np


def distance(a, b):
    return float(np.linalg.norm(a - b))


def perpendicular_distance(point, line_start, line_end):
    """
    Перпендикулярное расстояние от точки до прямой,
    проходящей через line_start и line_end.
    """
    line = line_end - line_start
    line_length = np.linalg.norm(line)

    if line_length == 0:
        return 0.0

    vector = point - line_start

    cross = line[0] * vector[1] - line[1] * vector[0]

    return float(abs(cross) / line_length)


def analyze_profile(points):
    """
    Геометрический анализ фотографии в профиль.

    Используемые ориентиры MediaPipe:
    10  - верхняя часть лба
    1   - кончик носа
    13  - область верхней губы
    14  - область нижней губы
    152 - подбородок
    """

    if points is None or len(points) <= 152:
        raise ValueError("Недостаточно ориентиров для анализа профиля.")

    if not np.isfinite(points).all():
        raise ValueError("Обнаружены некорректные координаты.")

    forehead = points[10]
    nose = points[1]
    upper_lip = points[13]
    lower_lip = points[14]
    chin = points[152]

    face_height = distance(forehead, chin)

    if face_height < 1:
        raise ValueError("Не удалось определить высоту лица.")

    # Наклон условной линии лоб — подбородок
    dx = chin[0] - forehead[0]
    dy = chin[1] - forehead[1]

    axis_tilt = np.degrees(np.arctan2(dx, dy))

    # Расстояния от ориентиров до линии лоб — подбородок
    nose_projection = perpendicular_distance(
        nose, forehead, chin
    )

    upper_lip_projection = perpendicular_distance(
        upper_lip, forehead, chin
    )

    lower_lip_projection = perpendicular_distance(
        lower_lip, forehead, chin
    )

    # Расстояния между ключевыми точками
    nose_to_forehead = distance(nose, forehead)
    nose_to_chin = distance(nose, chin)
    lip_distance = distance(upper_lip, lower_lip)

    # Положительное значение означает, что подбородок находится позади носа
    # относительно направления лица; знак нормализуем для обоих профилей.
    mouth_center_x = (upper_lip[0] + lower_lip[0]) / 2
    facing_direction = np.sign(nose[0] - mouth_center_x) or 1.0
    chin_recession = (
        facing_direction * (nose[0] - chin[0]) / face_height
    )

    # Нормализация относительно высоты лица
    results = {
        "face_height": round(face_height, 2),

        "axis_tilt": round(float(axis_tilt), 2),

        "nose_projection": round(
            nose_projection / face_height, 4
        ),

        "upper_lip_projection": round(
            upper_lip_projection / face_height, 4
        ),

        "lower_lip_projection": round(
            lower_lip_projection / face_height, 4
        ),

        "nose_to_forehead": round(
            nose_to_forehead / face_height, 4
        ),

        "nose_to_chin": round(
            nose_to_chin / face_height, 4
        ),

        "chin_recession": round(float(chin_recession), 4),

        "lip_distance": round(
            lip_distance / face_height, 4
        )
    }

    return results
