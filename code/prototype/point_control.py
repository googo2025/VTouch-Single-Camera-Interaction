"""Hold the last measured joystick output across brief crown-point dropout."""

import math

from rx_bridge import RxAxes


REFERENCE_FRAMES = 8
RELEASE_FRAMES = 5
POINT_VERSION = 'point-crown-hotspot-controller-v14'
DIRECTIONS = ('right', 'up_right', 'up', 'up_left', 'left', 'down_left', 'down', 'down_right')


class PointControl:
    def __init__(self):
        self.axes = RxAxes(full_scale=60.)
        self.state = dict(label='等待中立参考', ready=False, calibrating=False, reference_frames=0,
                          point_uv=None, reference_uv=None, delta_uv_px=None, point_valid=False,
                          point_quality=None,
                          crown_pressed=None, crown_signal=None, crown_state='unknown',
                          crown_match=None, crown_release=False, crown_threshold=None,
                          arcs=[], arc_recovery=None, hotspot=None, analysis=None,
                          held=False, misses=0, release_frames=RELEASE_FRAMES,
                          joystick_enabled=False, joystick_blocked_by=None,
                          x=0., y=0., direction=None, notice='')

    def reset_output(self):
        if self.state['joystick_enabled']:
            self.axes.reset()
        self.state.update(joystick_enabled=False, x=0., y=0., direction=None)

    def observe(self, measurement, stamp, joystick_blocked_by=None):
        state = self.state
        valid = bool(measurement['reference_ready'] and measurement.get('point_valid')
                     and measurement['uv'] is not None and measurement['delta_uv_px'] is not None)
        state.update(ready=measurement['reference_ready'], calibrating=measurement['calibrating'],
                     reference_frames=measurement['progress'], reference_uv=measurement['neutral_uv'],
                     point_valid=valid,
                     crown_pressed=measurement.get('crown_pressed'),
                     crown_signal=measurement.get('crown_signal'),
                     crown_state=measurement.get('crown_state', 'unknown'),
                     crown_match=measurement.get('crown_match'),
                     crown_release=bool(measurement.get('crown_release')),
                     crown_threshold=measurement.get('crown_threshold'),
                     joystick_blocked_by=joystick_blocked_by,
                     arcs=measurement.get('arcs', []), arc_recovery=measurement.get('arc_recovery'),
                     hotspot=measurement.get('hotspot'), analysis=measurement.get('analysis'),
                     point_quality={key: measurement.get(key) for key in (
                         'contrast_dn', 'equiv_radius_px', 'competitor_ratio', 'cross_scale_spread_px')
                     } if valid else None)
        if valid:
            state.update(held=True, misses=0, point_uv=measurement['uv'], delta_uv_px=measurement['delta_uv_px'],
                         label='顶心亮点跟踪中')
        elif not state['ready']:
            state.update(held=False, misses=0, label='采集中立参考')
        elif state['held']:
            state['misses'] += 1
            if state['misses'] >= RELEASE_FRAMES:
                state.update(held=False, label='光点已丢失')
            else:
                state['label'] = '光点暂时丢失'
        if not state['held']:
            state.update(point_uv=None, delta_uv_px=None)

        can_output = state['ready'] and state['crown_pressed'] is True and joystick_blocked_by is None
        if can_output and valid:
            (x, y), moving = self.axes.update(*measurement['delta_uv_px'], stamp)
            direction = DIRECTIONS[round(math.atan2(y, x) / (math.pi / 4)) % 8] if moving else None
            state.update(joystick_enabled=True, x=x, y=y, direction=direction)
        elif can_output and state['held'] and state['joystick_enabled']:
            state['label'] = '光点暂失，保持摇杆输出'
        else:
            self.reset_output()
        return state
