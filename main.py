import streamlit as st
import numpy as np

from PIL import Image

from facelab.config import IMAGE_SIZE
from facelab.vision import init_detector, detect_face

from facelab.analysis import analyze_front

from facelab.visualization import (
    draw_landmarks,
    draw_measurements,
    get_metric_images
)

from facelab.components import show_metric_card

from facelab.validation import (
    validate_image_file,
    validate_face
)

from facelab.profile_analysis import analyze_profile
from facelab.visualization import draw_profile_measurements
from facelab.rating import rate_face

def apply_styles():
    st.markdown("""
    <style>
    .stApp {
        background-color: #101010;
    }

    h1, h2, h3 {
        color: #e8e8e8;
    }

    [data-testid="stMetric"] {
        background: #1c1c1c;
        padding: 16px;
        border-radius: 12px;
        border: 1px solid #303030;
    }
    </style>
    """, unsafe_allow_html=True)


def render_upload_section():
    st.subheader("Загрузка фотографий")

    col1, col2 = st.columns(2)

    with col1:
        front_file = st.file_uploader(
            "01 — Анфас",
            type=["jpg", "jpeg", "png"],
            key="front"
        )

    with col2:
        profile_file = st.file_uploader(
            "02 — Профиль",
            type=["jpg", "jpeg", "png"],
            key="profile"
        )

    return front_file, profile_file


def process_image(image_file, detector):
    image = Image.open(image_file).convert("RGB")

    rgb, points = detect_face(image, detector)

    return rgb, points


def render_detected_landmarks(
    front_file,
    profile_file,
    front_rgb,
    front_points,
    profile_rgb,
    profile_points
):
    st.divider()
    st.subheader("Обнаруженные ориентиры")

    columns = st.columns(
        2 if front_file and profile_file else 1
    )

    column_index = 0

    if front_file:
        with columns[column_index]:
            st.markdown("**Анфас**")

            st.image(
                draw_measurements(front_rgb, front_points),
                width=IMAGE_SIZE
            )

            st.markdown("""
            **Обозначения:**

            - 🔴 Красный — ширина лица.
            - 🔵 Голубой — высота лица.
            - 🟢 Зелёный — расстояния между глазами.
            - 🟣 Фиолетовый — ширина рта.
            - 🟡 Жёлтый — центральная ось лица.
            """)

        column_index += 1

    if profile_file:
        with columns[column_index]:
            st.markdown("**Профиль**")

            st.image(
                draw_landmarks(profile_rgb, profile_points),
                width=IMAGE_SIZE
            )


def render_symmetry(front_results):
    st.divider()
    st.subheader("Анализ симметрии")

    st.caption(
        "Относительные геометрические различия "
        "между парными ориентирами."
    )

    for item in front_results["symmetry"]:
        value = item["difference"]
        st.write(f"**{item['zone']}**")
        st.metric(
            "Различие относительно ширины лица",
            f"{value * 100:.2f}%"
        )


def render_measurements(front_results, front_rgb, front_points):
    st.divider()
    st.subheader("Геометрические пропорции")

    metric_images = get_metric_images(
        front_rgb,
        front_points
    )

    measurements = front_results["measurements"]

    items = list(measurements.items())

    for i in range(0, len(items), 2):
        cols = st.columns(2)

        for j, (name, value) in enumerate(items[i:i + 2]):
            with cols[j]:
                show_metric_card(
                    name,
                    value,
                    metric_images[name]
                )


def render_geometry_summary(front_results, profile_results):
    """Показывает нейтральную сводку геометрических измерений."""
    st.divider()
    st.header("Статистика геометрии лица")

    usable_front = front_results
    if front_results is not None and front_results.get("mouth_opening_ratio", 0) > 0.045:
        ratio = front_results["mouth_opening_ratio"]
        st.warning(
            f"Анфас не включён в сводку: активная мимика (открытие рта/высота лица {ratio:.3f}) "
            "может искажать ориентиры."
        )
        usable_front = None

    available = int(usable_front is not None) + int(profile_results is not None)
    if available == 0:
        st.info("Нет пригодных ракурсов для статистики.")
        return

    st.metric("Ракурсов в сводке", f"{available}/2")

    if usable_front is not None:
        differences = [item["difference"] for item in usable_front["symmetry"]]
        mean_difference = float(np.mean(differences))
        median_difference = float(np.median(differences))
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Среднее различие парных ориентиров", f"{mean_difference * 100:.2f}% ширины лица")
        with col2:
            st.metric("Медианное различие парных ориентиров", f"{median_difference * 100:.2f}% ширины лица")
        st.markdown("**Пропорции анфаса**")
        st.write(" · ".join(
            f"{name}: {value:.3f}"
            for name, value in usable_front["measurements"].items()
        ))

    if profile_results is not None:
        st.markdown("**Нормированные показатели профиля**")
        profile_metrics = {
            "Выступание носа": profile_results["nose_projection"],
            "Положение верхней губы": profile_results["upper_lip_projection"],
            "Положение нижней губы": profile_results["lower_lip_projection"],
            "Отступ подбородка за носом": profile_results["chin_recession"],
        }
        st.write(" · ".join(f"{name}: {value:.3f}" for name, value in profile_metrics.items()))
        st.caption(f"Наклон оси лица на фото: {profile_results['axis_tilt']:+.1f}°.")

    st.caption("Это измерения ориентиров на 2D-фотографиях; они не являются оценкой внешности.")


def _tier_color(tier_key):
    if tier_key in ("sub3", "sub5"):
        return "red"

    if tier_key in ("ltn", "mtn"):
        return "orange"

    if tier_key == "htn":
        return "blue"

    return "green"


def render_face_rating(front_points, profile_results):
    st.divider()
    st.header("Оценка лица")

    st.caption(
        "Эвристическая оценка по геометрии ориентиров. Балл показывает "
        "соответствие измеренных пропорций усреднённым антропометрическим "
        "ориентирам, а не объективную ценность внешности."
    )

    try:
        rating = rate_face(front_points, profile_results)
    except ValueError as error:
        st.info(f"Оценка недоступна: {error}")
        return

    tier = rating["tier"]
    score = rating["score"]
    confidence = rating["confidence"]

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Итоговый балл", f"{score:.2f} / 10")
        st.progress(min(max(score / 10.0, 0.0), 1.0))

    with col2:
        st.metric("Тир", tier["label"])
        st.caption(tier["name"])

    with col3:
        st.metric("Условный перцентиль", f"{tier['percentile']:.0f}-й")
        st.caption(f"Надёжность данных: {confidence:.0f}%")

    color = _tier_color(tier["key"])
    st.markdown(f":{color}[**{tier['label']}**] — {tier['description']}")

    for note in rating["notes"]:
        st.warning(note)

    st.subheader("Вывод")
    st.info(rating["summary"]["text"])

    st.subheader("Средние баллы по группам")

    group_items = list(rating["groups"].items())
    columns = st.columns(len(group_items))

    for column, (group, group_score) in zip(columns, group_items):
        with column:
            st.metric(group, f"{group_score:.2f} / 10")

    st.subheader("Разбивка по метрикам")

    grouped = {}
    for item in rating["components"]:
        grouped.setdefault(item["group"], []).append(item)

    for group, items in grouped.items():
        st.markdown(
            f"**{group}** · средний балл {rating['groups'][group]:.2f}"
        )

        rows = [
            {
                "Показатель": item["label"],
                "Значение": item["value_text"],
                "Идеал": item["ideal_text"],
                "Балл": round(item["score"], 2),
                "Вес": item["weight"],
            }
            for item in items
        ]

        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            column_config={
                "Балл": st.column_config.ProgressColumn(
                    "Балл",
                    min_value=0.0,
                    max_value=10.0,
                    format="%.2f",
                    color="#4f8cff"
                ),
                "Вес": st.column_config.NumberColumn(
                    "Вес",
                    format="%.1f"
                )
            }
        )

    with st.expander("Как считается оценка"):
        st.markdown(
            """
            Каждая метрика сравнивается с идеалом через гауссово ядро:

            `балл_i = 10 · exp(−0.5 · ((x_i − ideal_i) / σ_i)²)`

            Затем считаются взвешенное среднее и взвешенное геометрическое
            среднее. Итог дополнительно штрафуется за две слабейшие
            структурные метрики:

            `итог = 0.8 · (0.6 · среднее + 0.4 · геометрическое) + 0.2 · слабейшие`
            """
        )
        st.caption(
            "Идеалы, допуски и веса заданы в facelab/rating.py. "
            "Границы тиров можно изменить в TIER_TABLE."
        )


def render_profile_analysis(results, profile_rgb, profile_points):
    st.subheader("Анализ профиля")

    st.caption(
        "Все расстояния указаны относительно высоты лица. "
        "Это приблизительные 2D-измерения по ориентирам MediaPipe."
    )

    st.subheader("Геометрия профиля")

    profile_visualization = draw_profile_measurements(
        profile_rgb,
        profile_points
    )

    st.image(
        profile_visualization,
        caption="Измерительные ориентиры профиля",
        #use_container_width=True
        width=IMAGE_SIZE
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Наклон линии лица",
            f"{results['axis_tilt']}°"
        )

        st.metric(
            "Выступание носа",
            results["nose_projection"]
        )

        st.metric(
            "Расстояние нос — лоб",
            results["nose_to_forehead"]
        )

        st.metric(
            "Расстояние нос — подбородок",
            results["nose_to_chin"]
        )

        st.metric(
            "Отступ подбородка за носом / высота лица",
            results["chin_recession"]
        )

    with col2:
        st.metric(
            "Положение верхней губы",
            results["upper_lip_projection"]
        )

        st.metric(
            "Положение нижней губы",
            results["lower_lip_projection"]
        )

        st.metric(
            "Расстояние между губами",
            results["lip_distance"]
        )

        st.metric(
            "Высота лица в пикселях",
            f"{results['face_height']:.1f}"
        )

    st.info(
        "Измерения зависят от положения головы, перспективы, "
        "освещения и точности обнаружения ориентиров. "
        "Они не являются медицинскими или эстетическими оценками."
    )

def main():
    st.set_page_config(
        page_title="FaceLab",
        page_icon="◈",
        layout="wide"
    )

    apply_styles()

    st.title("◈ FaceLab")
    st.caption("Локальный анализ геометрии лица")

    st.divider()

    front_file, profile_file = render_upload_section()

    if not front_file and not profile_file:
        st.info("Загрузите фотографию анфас или профиль.")
        return


    try:
        detector = init_detector()

        front_rgb = None
        front_points = None

        profile_rgb = None
        profile_points = None

        front_results = None

        # АНФАС
        profile_results = None

        if front_file:

            valid, error = validate_image_file(front_file)

            if not valid:
                st.error(f"Ошибка фотографии анфаса: {error}")
                return

            front_rgb, front_points = process_image(
                front_file,
                detector
            )

            """
            valid, error = validate_face(front_points)

            if not valid:
                st.error(f"Ошибка фотографии анфаса: {error}")
                return
            """

            front_results = analyze_front(front_points)

        # ПРОФИЛЬ
        if profile_file:
            """
            valid, error = validate_image_file(profile_file)

            if not valid:
                st.error(f"Ошибка фотографии профиля: {error}")
                return
            """

            profile_rgb, profile_points = process_image(
                profile_file,
                detector
            )

            if profile_points is not None:
                try:
                    profile_results = analyze_profile(profile_points)
                    render_profile_analysis(profile_results, profile_rgb, profile_points)

                except ValueError as error:
                    st.warning(f"Не удалось выполнить анализ профиля: {error}")

            valid, error = validate_face(profile_points)

            if not valid:
                st.error(f"Ошибка фотографии профиля: {error}")
                return

        st.success("Изображения успешно обработаны.")

        # ОБНАРУЖЕННЫЕ ОРИЕНТИРЫ
        render_detected_landmarks(
            front_file,
            profile_file,
            front_rgb,
            front_points,
            profile_rgb,
            profile_points
        )

        # АНАЛИЗ АНФАСА
        if front_results:
            render_symmetry(front_results)

            render_measurements(
                front_results,
                front_rgb,
                front_points
            )


        render_geometry_summary(front_results, profile_results)

        # МАТЕМАТИЧЕСКАЯ ОЦЕНКА
        render_face_rating(front_points, profile_results)

        # ИНФОРМАЦИЯ О ПРОФИЛЕ

        # ПРЕДУПРЕЖДЕНИЕ
        st.divider()

        st.warning(
            "Измерения выполняются по двумерной фотографии. "
            "Наклон головы, перспектива, освещение и особенности "
            "обнаружения ориентиров могут влиять на результат. "
            "Показатели не являются медицинской оценкой "
            "или объективной оценкой внешности."
        )

    except Exception as error:
        st.error(f"Ошибка анализа: {error}")


if __name__ == "__main__":
    main()
