import glob
import os

import numpy as np
from PIL import Image

from facelab.vision import init_detector, detect_face
from facelab.profile_analysis import analyze_profile


def d(a, b):
    return float(np.linalg.norm(a - b))


def mid(a, b):
    return (a + b) / 2


def main():
    det = init_detector()
    for path in sorted(glob.glob("face_images/*")):
        name = os.path.basename(path)
        rgb, pts = detect_face(Image.open(path), det)
        if pts is None:
            continue

        p = lambda i: np.asarray(pts[i], dtype=float)
        W = d(p(234), p(454))
        H = d(p(10), p(152))
        thirds = (d(p(10), p(9)), d(p(9), p(94)), d(p(94), p(152)))
        ipd = d(p(468), p(473)) if len(pts) >= 478 else d(mid(p(33), p(133)), mid(p(362), p(263)))
        eye_line = mid(p(468), p(473)) if len(pts) >= 478 else mid(mid(p(33), p(133)), mid(p(362), p(263)))
        ew = (d(p(33), p(133)) + d(p(362), p(263))) / 2
        ic = d(p(133), p(362))

        print(f"\n{name}")
        print(f"  W={W:.0f} H={H:.0f} W/H={W/H:.3f}")
        print(f"  thirds={thirds[0]:.0f},{thirds[1]:.0f},{thirds[2]:.0f} "
              f"mid/lower={thirds[1]/max(thirds[2],1e-6):.3f} "
              f"upper/H={thirds[0]/H:.3f} lower/H={thirds[2]/H:.3f}")
        print(f"  ipd={ipd:.1f} eye-subnasale={d(eye_line,p(94)):.1f} "
              f"ratio={ipd/max(d(eye_line,p(94)),1e-6):.3f} "
              f"eye-upperlip={d(eye_line,p(13)):.1f} "
              f"ratio2={ipd/max(d(eye_line,p(13)),1e-6):.3f}")
        print(f"  eyeW={ew:.1f} intercanthal={ic:.1f} ratio={ic/max(ew,1e-6):.3f}")
        print(f"  noseW={d(p(129),p(358)):.1f} mouthW={d(p(61),p(291)):.1f} "
              f"nose/W={d(p(129),p(358))/W:.3f} mouth/nose={d(p(61),p(291))/max(d(p(129),p(358)),1e-6):.3f}")
        print(f"  jaw={d(p(172),p(397)):.1f} jaw/W={d(p(172),p(397))/W:.3f}")
        for a, b in [(148, 377), (175, 199), (176, 400), (150, 379), (149, 378), (171, 396), (170, 395), (169, 394), (135, 364), (58, 288), (93, 323)]:
            print(f"    chin {a}-{b}: {d(p(a),p(b)):.1f} /mouth={d(p(a),p(b))/max(d(p(61),p(291)),1e-6):.3f} /W={d(p(a),p(b))/W:.3f}")
        print(f"  fwhr={W/max(d(p(9),p(13)),1e-6):.3f}")
        try:
            pr = analyze_profile(pts)
            print(f"  profile: {pr}")
        except Exception as e:
            print(f"  profile error: {e}")


if __name__ == "__main__":
    main()
