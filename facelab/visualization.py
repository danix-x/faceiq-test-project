import cv2
import numpy as np


def draw_landmarks(image, points):
    result = image.copy()

    for x, y in points:
        cv2.circle(
            result,
            (int(x), int(y)),
            2,
            (214, 255, 104),
            -1
        )

    return result


def draw_measurements(image, points):
    result = image.copy()

    colors = {
        "width": (255, 90, 90),
        "height": (80, 180, 255),
        "eyes": (80, 220, 130),
        "mouth": (220, 120, 255),
        "nose": (255, 210, 70)
    }

    def draw_line(p1, p2, color, label):
        p1 = tuple(np.round(p1).astype(int))
        p2 = tuple(np.round(p2).astype(int))

        cv2.line(result, p1, p2, color, 3)

        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2

        cv2.putText(
            result,
            label,
            (mid_x + 5, mid_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA
        )

        cv2.circle(result, p1, 5, color, -1)
        cv2.circle(result, p2, 5, color, -1)

    # Ширина лица
    draw_line(
        points[234],
        points[454],
        colors["width"],
        "Width"
    )

    # Высота лица
    draw_line(
        points[10],
        points[152],
        colors["height"],
        "Height"
    )

    # Расстояние между внешними уголками глаз
    draw_line(
        points[33],
        points[263],
        colors["eyes"],
        "Eyes"
    )

    # Расстояние между внутренними уголками глаз
    draw_line(
        points[133],
        points[362],
        colors["eyes"],
        "Inner eyes"
    )

    # Ширина рта
    draw_line(
        points[61],
        points[291],
        colors["mouth"],
        "Mouth"
    )

    # Центральная ось лица
    center_x = (
        points[1][0] + points[168][0]
    ) / 2

    top_y = points[10][1]
    bottom_y = points[152][1]

    cv2.line(
        result,
        (int(center_x), int(top_y)),
        (int(center_x), int(bottom_y)),
        colors["nose"],
        2,
        cv2.LINE_AA
    )

    # Кончик носа
    cv2.circle(
        result,
        tuple(np.round(points[1]).astype(int)),
        6,
        colors["nose"],
        -1
    )

    return result


def draw_metric_image(image, points, lines):
    result = image.copy()

    for line in lines:
        p1 = points[line["start"]]
        p2 = points[line["end"]]

        p1 = tuple(np.round(p1).astype(int))
        p2 = tuple(np.round(p2).astype(int))

        color = line.get("color", (80, 200, 255))

        cv2.line(
            result,
            p1,
            p2,
            color,
            3,
            cv2.LINE_AA
        )

        cv2.circle(result, p1, 5, color, -1)
        cv2.circle(result, p2, 5, color, -1)

        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2

        cv2.putText(
            result,
            line["label"],
            (mid_x + 5, mid_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA
        )

    return result


def get_metric_images(image, points):
    center_x = (points[1][0] + points[168][0]) / 2

    # Вспомогательная точка центральной оси
    nose_axis = np.vstack([
        points,
        [center_x, points[1][1]]
    ])

    return {
        "Ширина / высота лица": draw_metric_image(
            image,
            points,
            [
                {
                    "start": 234,
                    "end": 454,
                    "label": "Width",
                    "color": (80, 180, 255)
                },
                {
                    "start": 10,
                    "end": 152,
                    "label": "Height",
                    "color": (255, 170, 70)
                }
            ]
        ),

        "Расстояние между глазами / ширина лица":
            draw_metric_image(
                image,
                points,
                [
                    {
                        "start": 33,
                        "end": 263,
                        "label": "Eye distance",
                        "color": (80, 220, 130)
                    }
                ]
            ),

        "Расстояние между внутренними уголками глаз / ширина лица":
            draw_metric_image(
                image,
                points,
                [
                    {
                        "start": 133,
                        "end": 362,
                        "label": "Inner eye distance",
                        "color": (80, 220, 130)
                    }
                ]
            ),

        "Ширина рта / ширина лица":
            draw_metric_image(
                image,
                points,
                [
                    {
                        "start": 61,
                        "end": 291,
                        "label": "Mouth width",
                        "color": (220, 120, 255)
                    }
                ]
            ),

        "Смещение кончика носа от оси / ширина лица":
            draw_metric_image(
                image,
                nose_axis,
                [
                    {
                        "start": 1,
                        "end": len(nose_axis) - 1,
                        "label": "Nose offset",
                        "color": (255, 210, 70)
                    }
                ]
            ),

        "Ширина челюсти / ширина скул":
            draw_metric_image(
                image,
                points,
                [
                    {
                        "start": 172,
                        "end": 397,
                        "label": "Jaw width",
                        "color": (255, 150, 100)
                    },
                    {
                        "start": 234,
                        "end": 454,
                        "label": "Cheek width",
                        "color": (80, 180, 255)
                    }
                ]
            )
    }

def project_point_to_line(point, line_start, line_end):
    """Находит проекцию точки на прямую."""
    line = line_end - line_start
    length_squared = np.dot(line, line)

    if length_squared == 0:
        return line_start.copy()

    t = np.dot(point - line_start, line) / length_squared

    return line_start + t * line


def draw_profile_measurements(image, points):
    """
    Рисует измерительные линии для профильного изображения.
    """

    result = image.copy()

    forehead = points[10].astype(int)
    nose = points[1].astype(int)
    upper_lip = points[13].astype(int)
    lower_lip = points[14].astype(int)
    chin = points[152].astype(int)

    # Основная линия: лоб — подбородок
    cv2.line(
        result,
        tuple(forehead),
        tuple(chin),
        (0, 180, 255),
        2
    )

    # Точки проекций на основную линию
    nose_projection = project_point_to_line(
        points[1], points[10], points[152]
    ).astype(int)

    upper_projection = project_point_to_line(
        points[13], points[10], points[152]
    ).astype(int)

    lower_projection = project_point_to_line(
        points[14], points[10], points[152]
    ).astype(int)

    # Перпендикуляры от носа и губ
    cv2.line(
        result,
        tuple(nose),
        tuple(nose_projection),
        (255, 80, 80),
        2
    )

    cv2.line(
        result,
        tuple(upper_lip),
        tuple(upper_projection),
        (80, 255, 80),
        2
    )

    cv2.line(
        result,
        tuple(lower_lip),
        tuple(lower_projection),
        (80, 255, 80),
        2
    )

    # Отображение ориентиров
    landmarks = [
        (forehead, "Forehead"),
        (nose, "Nose"),
        (upper_lip, "Upper lip"),
        (lower_lip, "Lower lip"),
        (chin, "Chin")
    ]

    for point, label in landmarks:
        cv2.circle(result, tuple(point), 5, (255, 255, 0), -1)

        cv2.putText(
            result,
            label,
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # Отображение точек проекций
    for point in [nose_projection, upper_projection, lower_projection]:
        cv2.circle(result, tuple(point), 4, (255, 0, 255), -1)

    return result
