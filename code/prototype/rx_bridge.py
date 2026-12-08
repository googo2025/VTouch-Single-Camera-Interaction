"""Causal joystick axis filter from the prototype."""
import math

class RxAxes:
    def __init__(self, full_scale=20.):
        self.full_scale = full_scale
        self.reset()

    def reset(self):
        self.xy = (0., 0.)
        self.stamp = None

    def update(self, dx, dy, stamp):
        scale = max(self.full_scale, math.hypot(dx, dy))
        # Restore the dead zone and causal smoothing from Interaction Studio.
        # The camera installation places physical forward along +v.
        target = tuple(math.copysign(max(0., (abs(value) - .08) / .92), value)
                       for value in (dx / scale, dy / scale))
        delta = .05 if self.stamp is None else stamp - self.stamp
        if not 0. < delta <= .36:
            self.reset()
            delta = .05
        gain = 1. - math.exp(-min(delta, .3) / .08)
        self.xy = tuple(previous + gain * (value - previous)
                        for previous, value in zip(self.xy, target))
        self.stamp = stamp
        return self.xy, any(target)
