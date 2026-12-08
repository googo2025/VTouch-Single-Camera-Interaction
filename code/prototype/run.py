"""Internal-camera prototype CLI and optional optical preview."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from point_control import PointControl
from point_native_worker import NativePoint
from hotspot_remote import HotspotRemote


def draw(image, state, tracked):
    canvas = image.copy()
    for region in (state.get("hotspot") or {}).get("area_regions", []):
        points = np.asarray(region.get("polygon", []), np.int32)
        if points.ndim == 2 and len(points) >= 3:
            cv2.polylines(canvas, [points], True, (64, 231, 192), 2, cv2.LINE_AA)
        uv = region.get("uv")
        if uv:
            cv2.circle(canvas, tuple(round(v) for v in uv), 4, (64, 231, 192), -1, cv2.LINE_AA)
    for ring in state.get("arcs", []):
        for u, v in ring.get("points", []):
            cv2.circle(canvas,(round(u),round(v)),2,(220,200,70),-1)
    point = tracked.get("point_uv")
    if point:
        cv2.circle(canvas, tuple(round(v) for v in point), 6, (0, 225, 255), -1)
    gesture = state.get("gesture") or "idle"
    label = f"{gesture}  |  crown {tracked['crown_state']}  |  X {tracked['x']:+.2f} Y {tracked['y']:+.2f}"
    cv2.rectangle(canvas,(0,0),(1280,45),(14,26,34),-1)
    cv2.putText(canvas,label,(14,31),cv2.FONT_HERSHEY_SIMPLEX,.7,(233,240,242),1,cv2.LINE_AA)
    return canvas


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int)
    parser.add_argument("--timestamps",type=Path,help="Original CSV with frame_id and t_perf_ns")
    parser.add_argument("--analysis",choices=("hotspot","rings"),default="hotspot")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--show",action="store_true",help="Display the optical cues. Press q to stop.")
    parser.add_argument("--frames",type=int)
    parser.add_argument("--crown-threshold",type=float,default=.35)
    parser.add_argument("--heat-percent",type=float,default=25.)
    parser.add_argument("--second-percent",type=float,default=40.)
    parser.add_argument("--press-area",type=float,default=9000.)
    parser.add_argument("--press-p80",type=float,default=6.5)
    parser.add_argument("--slide-percent",type=float,default=50.)
    args=parser.parse_args()
    if args.timestamps is not None and args.video is None:
        parser.error("--timestamps refers to offline video")
    stamps = None
    if args.timestamps:
        with args.timestamps.open(encoding="utf-8-sig",newline="") as stream:
            rows=list(csv.DictReader(stream))
        stamps=[int(r["t_perf_ns"]) for r in rows]
        if any(int(r["frame_id"])!=i for i,r in enumerate(rows)) or any(b<=a for a,b in zip(stamps,stamps[1:])):
            parser.error("Invalid video clock indices")
    opt = NativePoint()
    route = HotspotRemote()
    joystick = PointControl()
    settings = dict(area_px=args.press_area,depth_px=args.press_p80,slide_percent=args.slide_percent)
    cap = cv2.VideoCapture(args.camera if args.video is None else str(args.video))
    if not cap.isOpened():
        raise RuntimeError("Could not open internal-camera input")
    if args.camera is not None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if args.video is not None and stamps is None and (not math.isfinite(fps) or fps<=0):
        raise RuntimeError("The video has no valid fps. Supply its clock CSV.")
    start = time.perf_counter()
    count = 0
    try:
        with args.output.open("w",encoding="utf8") as report:
            while args.frames is None or count < args.frames:
                ok, image = cap.read()
                if not ok:
                    break
                if image.shape != (720,1280,3):
                    raise RuntimeError("Expected 1280 × 720 internal camera frames")
                if stamps is not None:
                    if count >= len(stamps):
                        raise RuntimeError("Video has more frames than its clock file")
                    stamp = (stamps[count]-stamps[0])*1e-9
                else:
                    stamp = count/fps if args.video is not None else time.perf_counter()-start
                row = opt.step(image.tobytes(),stamp,args.analysis,args.heat_percent,
                               args.second_percent,args.crown_threshold)
                hotspot=row.get("hotspot")
                contact=route.observe(hotspot,row["neutral_uv"],stamp,settings) if hotspot is not None else {}
                tracked=joystick.observe(row,stamp,contact.get("joystick_blocked_by"))
                public=dict(frame_id=count,time_s=stamp,gesture=contact.get("gesture"),
                            contact=contact, point_uv=tracked.get("point_uv"),
                            joystick=dict(x=tracked["x"],y=tracked["y"],enabled=tracked["joystick_enabled"]),
                            crown_score=tracked.get("crown_signal"), crown_state=tracked["crown_state"],
                            reference_ready=tracked["ready"],arcs=row.get("arcs",[]))
                report.write(json.dumps(public,ensure_ascii=False,allow_nan=False)+"\n")
                count+=1
                if args.show:
                    cv2.imshow("VTouch optical input",draw(image,row|contact,tracked))
                    if cv2.waitKey(1)&0xff == ord("q"):
                        break
    finally:
        cap.release()
        opt.close_hotspot()
        if args.show:
            cv2.destroyAllWindows()
    print(f"VTouch wrote {count} causal observations to {args.output}")


if __name__ == "__main__":
    main()
