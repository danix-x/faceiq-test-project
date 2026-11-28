import glob
import os

from PIL import Image

from facelab.vision import init_detector, detect_face
from facelab.rating import rate_face, _front_metrics
from facelab.profile_analysis import analyze_profile


PROFILE_IMAGES = {
    "photo_2026-11-24_23-27-49.jpg",
    "side-segmented-restored-1794718609770-Zy0XtHMx6acbwb0gxQGwFeHLBUKJyz.jpg",
}


def main():
    detector = init_detector()
    files = sorted(glob.glob("face_images/*"))

    for path in files:
        name = os.path.basename(path)
        rgb, points = detect_face(Image.open(path), detector)

        if points is None:
            print(f"\n{name}: NO FACE")
            continue

        if name in PROFILE_IMAGES:
            try:
                profile = analyze_profile(points)
            except Exception as error:
                print(f"\n{name}: profile error {error}")
                continue

            result = rate_face(None, profile)
            print(f"\n=== PROFILE {name} ===")
            print(
                f"score={result['score']:.2f} tier={result['tier']['label']} "
                f"conf={result['confidence']:.0f} pct={result['tier']['percentile']:.0f}"
            )
            for item in result["components"]:
                print(
                    f"  {item['key']:<22} {item['value']:>8.4f} "
                    f"(ideal {item['ideal']:>6.3f}) -> {item['score']:>5.2f}"
                )
            continue

        try:
            values, quality = _front_metrics(points)
        except Exception as error:
            print(f"\n{name}: {error}")
            continue

        result = rate_face(points)

        print(f"\n=== {name} ===")
        print(
            f"score={result['score']:.2f} tier={result['tier']['label']} "
            f"conf={result['confidence']:.0f} pct={result['tier']['percentile']:.0f} "
            f"yaw={quality['yaw_offset']:.3f} roll={quality['roll_deg']:+.1f} "
            f"mouth={quality['mouth_opening']:.3f} w={quality['face_width_px']:.0f}"
        )
        for item in result["components"]:
            print(
                f"  {item['key']:<22} {item['value']:>8.4f} "
                f"(ideal {item['ideal']:>6.3f}) -> {item['score']:>5.2f}"
            )


if __name__ == "__main__":
    main()
