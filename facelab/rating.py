"""
Математическая оценка пропорций лица по ориентирам MediaPipe FaceMesh.

Модуль считает набор безразмерных метрик (отношений расстояний),
сравнивает каждую с антропометрическим «идеалом» и сворачивает
отклонения в итоговый балл 0–10.

Важно: это эвристика на основе 2D-геометрии фотографии, а не
объективная оценка внешности. Балл зависит от ракурса, освещения,
оптики и точности landmark-модели.
"""

from dataclasses import dataclass
import math

import numpy as np


# ---------------------------------------------------------------------------
# Спецификации метрик
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MetricSpec:
    key: str
    label: str
    group: str
    ideal: float
    sigma_low: float
    sigma_high: float
    weight: float
    unit: str = ""
    decimals: int = 3
    hint: str = ""
    critical: bool = True


# Идеалы — усреднённые антропометрические ориентиры для взрослого лица.
# sigma_low / sigma_high — допустимое отклонение вниз / вверх, после
# которого балл начинает заметно падать.
FRONT_SPECS = (
    MetricSpec(
        "fwhr", "Соотношение ширины и высоты средней трети", "Пропорции",
        ideal=1.85, sigma_low=0.20, sigma_high=0.22, weight=1.2,
        decimals=2, hint="Ширина скул / высота от бровей до верхней губы",
    ),
    MetricSpec(
        "face_ratio", "Отношение ширины лица к высоте", "Пропорции",
        ideal=0.85, sigma_low=0.06, sigma_high=0.06, weight=0.8,
        decimals=3, hint="Бизигоматическая ширина / высота лоб–подбородок",
    ),
    MetricSpec(
        "mid_lower_ratio", "Баланс средней и нижней трети", "Пропорции",
        ideal=0.95, sigma_low=0.08, sigma_high=0.09, weight=0.9,
        decimals=3, hint="Высота средней трети / высота нижней трети",
    ),
    MetricSpec(
        "midface_ratio", "Пропорция средней трети", "Пропорции",
        ideal=0.94, sigma_low=0.08, sigma_high=0.08, weight=1.0,
        decimals=3, hint="Межзрачковое расстояние / высота от линии глаз до верхней губы",
    ),
    MetricSpec(
        "philtrum_ratio", "Баланс нижней трети", "Пропорции",
        ideal=0.27, sigma_low=0.06, sigma_high=0.065, weight=0.8,
        decimals=3, hint="Длина фильтрума / высота нижней трети",
    ),
    MetricSpec(
        "intercanthal_ratio", "Посадка глаз", "Глаза",
        ideal=1.20, sigma_low=0.12, sigma_high=0.14, weight=1.1,
        decimals=3, hint="Расстояние между внутренними уголками / ширина глаза",
    ),
    MetricSpec(
        "canthal_tilt", "Кантальный наклон", "Глаза",
        ideal=5.0, sigma_low=4.0, sigma_high=5.0, weight=1.0,
        unit="°", decimals=1, hint="Средний наклон линии глаз, положительный — внешний уголок выше",
    ),
    MetricSpec(
        "eye_aspect", "Раскрытие глаз", "Глаза",
        ideal=0.33, sigma_low=0.07, sigma_high=0.075, weight=0.6,
        decimals=3, hint="Высота глаза / ширина глаза", critical=False,
    ),
    MetricSpec(
        "nose_face_ratio", "Пропорция носа", "Нос и рот",
        ideal=0.290, sigma_low=0.035, sigma_high=0.038, weight=0.8,
        decimals=3, hint="Ширина крыльев носа / ширина лица",
    ),
    MetricSpec(
        "mouth_nose_ratio", "Пропорция рта", "Нос и рот",
        ideal=1.38, sigma_low=0.18, sigma_high=0.20, weight=0.9,
        decimals=2, hint="Ширина рта / ширина крыльев носа",
    ),
    MetricSpec(
        "jaw_face_ratio", "Ширина челюсти", "Челюсть",
        ideal=0.83, sigma_low=0.06, sigma_high=0.065, weight=1.2,
        decimals=3, hint="Бигониальная ширина / бизигоматическая ширина",
    ),
    MetricSpec(
        "chin_mouth_ratio", "Пропорция подбородка", "Челюсть",
        ideal=0.95, sigma_low=0.12, sigma_high=0.14, weight=0.7,
        decimals=2, hint="Ширина подбородка / ширина рта",
    ),
    MetricSpec(
        "symmetry", "Симметрия", "Симметрия",
        ideal=0.0, sigma_low=0.008, sigma_high=0.018, weight=1.3,
        decimals=4, hint="Среднее относительное отклонение парных ориентиров",
    ),
)

PROFILE_SPECS = (
    MetricSpec(
        "nose_projection", "Выступание носа", "Профиль",
        ideal=0.160, sigma_low=0.040, sigma_high=0.045, weight=1.0,
        decimals=3, hint="Проекция кончика носа / высота лица",
    ),
    MetricSpec(
        "chin_recession", "Положение подбородка", "Профиль",
        ideal=0.150, sigma_low=0.040, sigma_high=0.050, weight=1.1,
        decimals=3, hint="Горизонтальное выступание носа над подбородком; больше — слабее подбородок",
    ),
    MetricSpec(
        "upper_lip_projection", "Проекция верхней губы", "Профиль",
        ideal=0.110, sigma_low=0.040, sigma_high=0.040, weight=0.7,
        decimals=3, hint="Перпендикулярное расстояние до линии лоб–подбородок",
    ),
    MetricSpec(
        "lower_lip_projection", "Проекция нижней губы", "Профиль",
        ideal=0.110, sigma_low=0.040, sigma_high=0.040, weight=0.7,
        decimals=3, hint="Перпендикулярное расстояние до линии лоб–подбородок",
    ),
)


# Границы тиров. score_low включается, score_high не включается.
# percentile_low / percentile_high — условная доля населения для полосы.
TIER_TABLE = (
    ("sub3", "Sub-3", "Нижний сегмент", 0.0, 3.0, 0.0, 1.0,
     "Выраженные отклонения от усреднённых пропорций."),
    ("sub5", "Sub-5", "Ниже среднего", 3.0, 5.0, 1.0, 10.0,
     "Заметные отклонения от усреднённых пропорций."),
    ("ltn", "LTN", "Low-tier normie", 5.0, 6.0, 10.0, 35.0,
     "Обычные пропорции с несколькими слабыми зонами."),
    ("mtn", "MTN", "Mid-tier normie", 6.0, 7.0, 35.0, 65.0,
     "Сбалансированные пропорции без выраженных дефектов."),
    ("htn", "HTN", "High-tier normie", 7.0, 8.0, 65.0, 85.0,
     "Хорошо выраженные пропорции и симметрия."),
    ("chadlite", "Chadlite", "Chadlite", 8.0, 8.7, 85.0, 95.0,
     "Сильные пропорции, близкие к модельным."),
    ("chad", "Chad", "Chad", 8.7, 9.4, 95.0, 99.0,
     "Очень высокое соответствие идеалам."),
    ("gigachad", "Gigachad", "Gigachad", 9.4, 10.01, 99.0, 99.9,
     "Практически идеальное совпадение всех метрик."),
)


# ---------------------------------------------------------------------------
# Геометрические помощники
# ---------------------------------------------------------------------------

def _pt(points, index):
    return np.asarray(points[index], dtype=float)


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def _mid(a, b):
    return (a + b) / 2.0


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def _canthal_tilt(outer, inner):
    """Наклон линии глаз в градусах; плюс — внешний уголок выше внутреннего."""
    dx = abs(float(inner[0] - outer[0]))
    dy = float(inner[1] - outer[1])
    return math.degrees(math.atan2(dy, dx))


def _signed_distance(point, origin, normal):
    return float(np.dot(point - origin, normal))


# ---------------------------------------------------------------------------
# Извлечение метрик
# ---------------------------------------------------------------------------

def _front_metrics(points):
    if points is None or len(points) < 468:
        raise ValueError("Недостаточно ориентиров для оценки анфаса.")

    points = np.asarray(points, dtype=float)

    if not np.isfinite(points).all():
        raise ValueError("Обнаружены некорректные координаты.")

    p = lambda index: _pt(points, index)

    face_left = p(234)
    face_right = p(454)
    forehead = p(10)
    glabella = p(9)
    chin = p(152)

    face_width = _dist(face_left, face_right)
    face_height = _dist(forehead, chin)

    if face_width < 1 or face_height < 1:
        raise ValueError("Не удалось определить размеры лица.")

    upper_lip = p(13)
    lower_lip = p(14)
    subnasale = p(94)
    upper_lip_top = p(0)

    # --- Трети лица ---
    middle_third = _dist(glabella, subnasale)
    lower_third = _dist(subnasale, chin)
    mid_lower_ratio = middle_third / max(lower_third, 1e-6)

    # --- Глаза ---
    if len(points) >= 478:
        # Ирис-центры дают устойчивее межзрачковое расстояние.
        right_eye_center = p(468)
        left_eye_center = p(473)
    else:
        right_eye_center = _mid(p(33), p(133))
        left_eye_center = _mid(p(362), p(263))

    ipd = _dist(right_eye_center, left_eye_center)
    eye_line_center = _mid(right_eye_center, left_eye_center)

    eye_width_right = _dist(p(33), p(133))
    eye_width_left = _dist(p(362), p(263))
    eye_width = _mean([eye_width_right, eye_width_left])

    eye_height_right = _dist(p(159), p(145))
    eye_height_left = _dist(p(386), p(374))
    eye_height = _mean([eye_height_right, eye_height_left])

    intercanthal = _dist(p(133), p(362))
    canthal_tilt = _mean([
        _canthal_tilt(p(33), p(133)),
        _canthal_tilt(p(263), p(362)),
    ])

    # --- Нос и рот ---
    nose_width = _dist(p(129), p(358))
    mouth_width = _dist(p(61), p(291))

    # --- Челюсть и подбородок ---
    jaw_width = _dist(p(172), p(397))
    chin_width = _dist(p(176), p(400))

    # --- Симметрия относительно оси лоб–подбородок ---
    axis = chin - forehead
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-6:
        raise ValueError("Не удалось построить ось лица.")

    axis = axis / axis_norm
    normal = np.array([-axis[1], axis[0]])
    origin = _mid(forehead, chin)

    symmetry_pairs = (
        (33, 263),
        (133, 362),
        (61, 291),
        (234, 454),
        (129, 358),
        (172, 397),
    )

    asymmetries = []

    for left_index, right_index in symmetry_pairs:
        left = p(left_index)
        right = p(right_index)

        lateral_left = _signed_distance(left, origin, normal)
        lateral_right = _signed_distance(right, origin, normal)
        along = float(np.dot(left - right, axis))

        asymmetry = math.hypot(
            (lateral_left + lateral_right) / 2.0,
            along / 2.0,
        ) / face_width

        asymmetries.append(asymmetry)

    symmetry = _mean(asymmetries)

    # --- Контроль качества съёмки ---
    nose_offset = abs(_signed_distance(p(1), origin, normal)) / face_width
    roll = math.degrees(math.atan2(float(axis[0]), float(axis[1])))
    mouth_opening = _dist(upper_lip, lower_lip) / face_height

    values = {
        "fwhr": face_width / max(_dist(glabella, upper_lip), 1e-6),
        "face_ratio": face_width / face_height,
        "mid_lower_ratio": mid_lower_ratio,
        "midface_ratio": ipd / max(_dist(eye_line_center, upper_lip), 1e-6),
        "philtrum_ratio": _dist(subnasale, upper_lip_top) / max(_dist(subnasale, chin), 1e-6),
        "intercanthal_ratio": intercanthal / max(eye_width, 1e-6),
        "canthal_tilt": canthal_tilt,
        "eye_aspect": eye_height / max(eye_width, 1e-6),
        "nose_face_ratio": nose_width / face_width,
        "mouth_nose_ratio": mouth_width / max(nose_width, 1e-6),
        "jaw_face_ratio": jaw_width / face_width,
        "chin_mouth_ratio": chin_width / max(mouth_width, 1e-6),
        "symmetry": symmetry,
    }

    quality = {
        "yaw_offset": nose_offset,
        "roll_deg": roll,
        "mouth_opening": mouth_opening,
        "face_width_px": face_width,
        "face_height_px": face_height,
    }

    return values, quality


def _profile_metrics(profile_results):
    if not profile_results:
        return {}

    nose_projection = profile_results.get("nose_projection")

    # На анфасе проекция носа близка к нулю; такие данные бесполезны
    # и только занижали бы оценку.
    if nose_projection is None or float(nose_projection) < 0.06:
        return {}

    keys = (
        "nose_projection",
        "chin_recession",
        "upper_lip_projection",
        "lower_lip_projection",
    )

    return {
        key: float(profile_results[key])
        for key in keys
        if key in profile_results and profile_results[key] is not None
    }


# ---------------------------------------------------------------------------
# Скоринг
# ---------------------------------------------------------------------------

def _metric_score(value, spec):
    delta = float(value) - spec.ideal
    sigma = spec.sigma_high if delta >= 0 else spec.sigma_low

    if sigma <= 0:
        return 10.0 if abs(delta) < 1e-9 else 0.0

    z = delta / sigma

    # Гауссово ядро: 10 в идеале, ~6 при 1σ, ~1.4 при 2.5σ.
    return 10.0 * math.exp(-0.5 * z * z)


def _confidence(quality, has_front, has_profile):
    """Насколько данным можно доверять (не качество лица, а качество входа)."""
    score = 100.0

    yaw = quality.get("yaw_offset", 0.0)
    if yaw > 0.025:
        score -= min(30.0, (yaw - 0.025) / 0.035 * 30.0)

    roll = abs(quality.get("roll_deg", 0.0))
    if roll > 4.0:
        score -= min(25.0, (roll - 4.0) / 10.0 * 25.0)

    mouth = quality.get("mouth_opening", 0.0)
    if mouth > 0.045:
        score -= min(20.0, (mouth - 0.045) / 0.03 * 20.0)

    if quality.get("face_width_px", 0.0) < 160:
        score -= 10.0

    if not has_front:
        score -= 15.0

    if not has_profile:
        score -= 5.0

    return float(max(0.0, min(100.0, score)))


def _tier_for_score(score):
    for key, label, name, low, high, p_low, p_high, description in TIER_TABLE:
        if low <= score < high:
            span = max(high - low, 1e-6)
            percentile = p_low + (score - low) / span * (p_high - p_low)
            return {
                "key": key,
                "label": label,
                "name": name,
                "description": description,
                "score_low": low,
                "score_high": high,
                "percentile": float(min(99.9, max(0.0, percentile))),
            }

    last = TIER_TABLE[-1]
    return {
        "key": last[0],
        "label": last[1],
        "name": last[2],
        "description": last[7],
        "score_low": last[3],
        "score_high": last[4],
        "percentile": last[6],
    }


def _format_value(value, spec):
    return f"{value:.{spec.decimals}f}{spec.unit}"


# ---------------------------------------------------------------------------
# Публичный API
# ---------------------------------------------------------------------------

def rate_face(front_points=None, profile_results=None):
    """
    Возвращает словарь с итоговой оценкой.

    Ключи результата:
      score        — итоговый балл 0–10
      tier         — словарь тира (label, name, percentile, description)
      confidence   — 0–100, надёжность входных данных
      components   — список метрик с баллами и весами
      groups       — средний балл по группам
      quality      — служебные показатели ракурса/мимики
      notes        — текстовые предупреждения
      has_front / has_profile — какие ракурсы участвовали
    """
    components = []
    quality = {}
    notes = []

    has_front = front_points is not None
    has_profile_input = bool(profile_results)

    if has_front:
        values, quality = _front_metrics(front_points)
        specs = FRONT_SPECS
    else:
        values = {}
        specs = ()

    for spec in specs:
        if spec.key not in values:
            continue

        value = float(values[spec.key])
        score = _metric_score(value, spec)

        components.append({
            "key": spec.key,
            "label": spec.label,
            "group": spec.group,
            "value": value,
            "value_text": _format_value(value, spec),
            "ideal": spec.ideal,
            "ideal_text": _format_value(spec.ideal, spec),
            "score": score,
            "weight": spec.weight,
            "hint": spec.hint,
            "critical": spec.critical,
        })

    profile_values = _profile_metrics(profile_results)
    has_profile = bool(profile_values)

    if has_profile_input and not has_profile:
        notes.append(
            "Профиль не похож на снимок в профиль: метрики профиля "
            "исключены из оценки."
        )

    for spec in PROFILE_SPECS:
        if spec.key not in profile_values:
            continue

        value = float(profile_values[spec.key])
        score = _metric_score(value, spec)

        components.append({
            "key": spec.key,
            "label": spec.label,
            "group": spec.group,
            "value": value,
            "value_text": _format_value(value, spec),
            "ideal": spec.ideal,
            "ideal_text": _format_value(spec.ideal, spec),
            "score": score,
            "weight": spec.weight,
            "hint": spec.hint,
            "critical": spec.critical,
        })

    if not components:
        raise ValueError("Нет данных для оценки лица.")

    total_weight = sum(item["weight"] for item in components)
    arithmetic = sum(item["score"] * item["weight"] for item in components) / total_weight

    # Геометрическое среднее сильнее реагирует на «провальные» зоны:
    # лицо оценивается по слабейшему звену, а не только по сумме.
    log_sum = sum(
        item["weight"] * math.log(max(item["score"], 0.5))
        for item in components
    )
    geometric = math.exp(log_sum / total_weight)

    base_score = 0.6 * arithmetic + 0.4 * geometric

    # Штраф за две слабейшие структурные метрики: одна провальная зона
    # (например, выраженная асимметрия или узкая челюсть) не должна
    # компенсироваться остальными идеальными пропорциями.
    critical_scores = sorted(
        item["score"] for item in components if item.get("critical", True)
    )
    weakest = critical_scores[:2] or [base_score]
    weakest_score = sum(weakest) / len(weakest)

    score = 0.8 * base_score + 0.2 * weakest_score
    score = float(max(0.0, min(10.0, score)))

    groups = {}

    for item in components:
        groups.setdefault(item["group"], []).append(item)

    group_scores = {
        group: float(
            sum(item["score"] * item["weight"] for item in items)
            / sum(item["weight"] for item in items)
        )
        for group, items in groups.items()
    }

    confidence = _confidence(quality, has_front, has_profile)

    if not has_front:
        notes.append(
            "Анфас не загружен: оценка построена только по профилю "
            "и менее надёжна."
        )

    if has_front:
        yaw = quality.get("yaw_offset", 0.0)
        if yaw > 0.045:
            notes.append(
                "Лицо заметно повёрнуто: пропорции в ширину искажены, "
                "оценка может быть занижена."
            )

        roll = abs(quality.get("roll_deg", 0.0))
        if roll > 8.0:
            notes.append(
                "Заметный наклон головы: часть метрик может быть искажена."
            )

        if quality.get("mouth_opening", 0.0) > 0.045:
            notes.append(
                "Открыт рот или активная мимика: метрики нижней трети "
                "менее надёжны."
            )

    if not has_profile:
        notes.append(
            "Профиль не загружен: оценка построена только по анфасу."
        )

    tier = _tier_for_score(score)

    ranked = sorted(components, key=lambda item: item["score"], reverse=True)
    strengths = [item for item in ranked if item["score"] >= 7.0][:3]
    weaknesses = [
        item for item in reversed(ranked) if item["score"] < 6.5
    ][:3]

    summary_parts = [
        f"Итог: {tier['label']} — {score:.2f}/10, "
        f"условно {tier['percentile']:.0f}-й перцентиль."
    ]

    if strengths:
        summary_parts.append(
            "Сильные стороны: "
            + ", ".join(
                f"{item['label']} ({item['score']:.1f})"
                for item in strengths
            )
            + "."
        )

    if weaknesses:
        summary_parts.append(
            "Слабые зоны: "
            + ", ".join(
                f"{item['label']} ({item['score']:.1f})"
                for item in weaknesses
            )
            + "."
        )
    else:
        summary_parts.append("Выраженных слабых зон не найдено.")

    summary = {
        "text": " ".join(summary_parts),
        "strengths": strengths,
        "weaknesses": weaknesses,
    }

    return {
        "score": score,
        "tier": tier,
        "confidence": confidence,
        "components": components,
        "groups": group_scores,
        "quality": quality,
        "notes": notes,
        "summary": summary,
        "has_front": has_front,
        "has_profile": has_profile,
    }
