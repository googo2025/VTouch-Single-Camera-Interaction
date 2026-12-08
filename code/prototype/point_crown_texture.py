"""Crown spoke contrast from the archived five-scale star method."""

from collections import deque
from math import isfinite
from statistics import median

import cv2
import numpy as np


PATCH_RADIUS = 32
SEARCH_PAD = 39
SCALES = (57, 61, 65, 69, 73)
MIN_REFERENCE_CONTRAST_DN = 1.
MIN_MATCH = .12
DEFAULT_CROWN_THRESHOLD = .35
CROWN_RELEASE_MARGIN = .04


class CrownTexture:
    def __init__(self, half_image, highpass):
        self.half_image = half_image
        self.highpass = highpass
        self.search = None
        self.templates = []
        self.history = deque(maxlen=3)
        self.threshold = None
        self.last_stamp = None
        self.pressed = False
        self.pending = 0

    def reset_press(self):
        self.history.clear()
        self.pressed = False
        self.pending = 0

    def set_reference(self, images, neutral_uv):
        reference = np.median(np.asarray(images), axis=0).astype(np.uint8)
        x, y = np.rint((np.asarray(neutral_uv) - .5) / 2.).astype(int)
        k = PATCH_RADIUS
        pattern = self.highpass(reference)[y-k:y+k+1, x-k:x+k+1].copy()
        gy, gx = np.ogrid[-k:k+1, -k:k+1]
        radius2 = gx**2 + gy**2
        if pattern.shape != radius2.shape:
            return
        # Measure the reference outside the central bright spot; a spot alone
        # cannot establish a sunflower reference.
        annulus = (radius2 >= 10**2) & (radius2 <= k**2)
        if float(np.std(pattern[annulus])) < MIN_REFERENCE_CONTRAST_DN:
            return
        support = (radius2 <= k**2).astype(np.uint8)
        for width in SCALES:
            template = cv2.resize(pattern, (width, width), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(support, (width, width), interpolation=cv2.INTER_NEAREST) > 0
            detail = template[mask]
            detail -= detail.mean()
            self.templates.append((width, template, mask, detail, float(np.dot(detail, detail))))
        # Cache the reference scale templates. Compute the same archived
        # high-pass signal on the search region with a Gaussian filter margin.
        side = k + SEARCH_PAD
        margin = 16
        self.search = (slice(y-side-margin, y+side+margin+1),
                       slice(x-side-margin, x+side+margin+1))
        self.margin = margin

    def measure(self, image):
        crop = self.half_image(image)[self.search]
        margin = self.margin
        region = self.highpass(crop)[margin:-margin, margin:-margin]
        best = None
        for width, pattern, mask, detail, energy in self.templates:
            correlation = cv2.matchTemplate(region, pattern, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(correlation)
            if energy > 0 and (best is None or score > best[0]):
                local = region[v:v+width, u:u+width][mask]
                gain = float(np.dot(local-local.mean(), detail) / energy)
                best = score, gain
        return best

    def observe(self, image, stamp, reference_ready, threshold=None):
        threshold = DEFAULT_CROWN_THRESHOLD if threshold is None else threshold
        if self.search is None:
            state = "unknown" if reference_ready else "calibrating"
            return dict(crown_state=state, crown_pressed=None, crown_signal=None,
                        crown_match=None, crown_release=False, crown_threshold=threshold)
        measurement = self.measure(image)
        score, gain = measurement if measurement is not None else (None, None)
        attenuation = 1. - gain if score is not None and score >= MIN_MATCH else float("nan")
        if threshold != self.threshold or (self.last_stamp is not None and not 0 < stamp-self.last_stamp <= .36):
            self.reset_press()
        self.threshold, self.last_stamp = threshold, stamp
        if not isfinite(attenuation):
            self.reset_press()
            return dict(crown_state="unknown", crown_pressed=None, crown_signal=None,
                        crown_match=score, crown_release=False, crown_threshold=threshold)

        self.history.append(max(0., attenuation))
        amplitude = median(self.history)
        release = False
        if self.pressed:
            self.pending = self.pending+1 if amplitude < threshold-CROWN_RELEASE_MARGIN else 0
            if self.pending >= 2:
                self.pressed, self.pending, release = False, 0, True
        else:
            self.pending = self.pending+1 if amplitude >= threshold else 0
            if self.pending >= 3:
                self.pressed, self.pending = True, 0
        state = "active" if self.pressed else "returning" if release else "quiet"
        return dict(crown_state=state, crown_pressed=self.pressed, crown_signal=amplitude, crown_match=score,
                    crown_release=release, crown_threshold=threshold)
