import numpy as np


def distance(a, b):
    return float(np.linalg.norm(a - b))


def analyze_front(points):
    face_left = points[234]
    face_right = points[454]

    forehead = points[10]
    chin = points[152]

    left_eye = points[33]
    right_eye = points[263]

    left_inner_eye = points[133]
    right_inner_eye = points[362]

    left_mouth = points[61]
    right_mouth = points[291]

    nose_tip = points[1]
    nose_bridge = points[168]

    face_width = distance(face_left, face_right)
    face_height = distance(forehead, chin)

    if face_width < 1 or face_height < 1:
        raise ValueError("Некорректные размеры лица")

    center_x = (nose_tip[0] + nose_bridge[0]) / 2

    pairs = [
        ("Внешние уголки глаз", 33, 263),
        ("Внутренние уголки глаз", 133, 362),
        ("Уголки рта", 61, 291),
        ("Контур лица", 234, 454),
        ("Носовые ориентиры", 129, 358),
    ]

    symmetry = []

    for name, left_id, right_id in pairs:
        left = points[left_id]
        right = points[right_id]

        x_difference = abs(
            (left[0] - center_x) +
            (right[0] - center_x)
        )

        y_difference = abs(left[1] - right[1])

        normalized_difference = (
            np.sqrt(
                x_difference ** 2 +
                y_difference ** 2
            ) / face_width
        )

        symmetry.append({
            "zone": name,
            "difference": normalized_difference
        })

    eye_distance = distance(left_eye, right_eye)

    inner_eye_distance = distance(
        left_inner_eye,
        right_inner_eye
    )

    mouth_width = distance(left_mouth, right_mouth)
    mouth_opening_ratio = distance(points[13], points[14]) / face_height
    jaw_width = distance(points[172], points[397])

    measurements = {
        "Ширина / высота лица": face_width / face_height,

        "Расстояние между глазами / ширина лица":
            eye_distance / face_width,

        "Расстояние между внутренними уголками глаз / ширина лица":
            inner_eye_distance / face_width,

        "Ширина рта / ширина лица":
            mouth_width / face_width,

        "Смещение кончика носа от оси / ширина лица":
            abs(nose_tip[0] - center_x) / face_width,

        "Ширина челюсти / ширина скул": jaw_width / face_width
    }

    return {
        "symmetry": symmetry,
        "measurements": measurements,
        "mouth_opening_ratio": float(mouth_opening_ratio)
    }


