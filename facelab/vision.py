import numpy as np
import mediapipe as mp
import streamlit as st

from .config import MODEL_PATH


@st.cache_resource
def init_detector():
    base_options = mp.tasks.BaseOptions(
        model_asset_path=MODEL_PATH
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1
    )

    return mp.tasks.vision.FaceLandmarker.create_from_options(
        options
    )


def detect_face(image, detector):
    try:
        rgb = np.array(image.convert("RGB"))

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if not result.face_landmarks:
            return None, None

        landmarks = result.face_landmarks[0]

        height, width = rgb.shape[:2]

        points = np.array([
            [lm.x * width, lm.y * height]
            for lm in landmarks
        ])

        return rgb, points

    except Exception:
        return None, None
