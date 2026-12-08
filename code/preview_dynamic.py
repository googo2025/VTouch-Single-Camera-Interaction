"""Build an offline review gallery directly from the published optical inputs."""
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import json
import zipfile

import cv2
import numpy as np

from dynamic_core import FeatureExtractor
from reproduce_dynamic import DEFAULT_DATA, hash_file, verified_cases


HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VTouch dynamic experiment review</title>
<style>
:root{color-scheme:dark;background:#0d1720;color:#e7eff4;font:16px system-ui,sans-serif}
body{margin:0} main{width:min(100% - 34px,1030px);margin:42px auto 56px}
h1{font-size:clamp(1.5rem,3.5vw,2.3rem);line-height:1.2;margin:0 0 14px}
p{line-height:1.55;color:#b6c6d0;margin:0 0 16px}
.toolbar,.pager{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:18px 0}
button,select{font:inherit;color:#e7eff4;background:#1a303e;border:1px solid #4d7182;padding:8px 11px;border-radius:6px}
button:disabled{opacity:.42} button:focus-visible,select:focus-visible{outline:2px solid #8de4d2}
.trial{margin:14px 0;padding:13px;background:#142330;border:1px solid #2f4657;border-radius:9px}
h2{font-size:1rem;margin:0 0 7px}
.subtitle{font-size:.85rem;margin-bottom:9px;color:#b6c6d0}
.frames{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}
figure{margin:0} img{display:block;width:100%;height:auto;aspect-ratio:16/9;background:#030b10}
figcaption{color:#b6c6d0;margin-top:4px;font-size:.78rem}
output{color:#96dccc} a{color:#96dccc}
</style></head><body><main>
<h1>VTouch dynamic experiment review</h1>
<p>One representative causal window from every machine trial. The full release records all 27,744 scored windows. D2 shows a moving example.</p>
<p>每组为一个机器试次，展示一对用于评分的历史帧和当前帧。D2展示有轴向位移的样本。热图为亮度偏置补偿后的图像变化。</p>
<div class="toolbar"><label for="family">Action family / 动作类别</label>
<select id="family"><option value="">All actions / 全部</option><option>D1</option><option>D2</option><option>D3</option><option>D4</option></select>
<button id="prev" type="button">Previous / 上一页</button><button id="next" type="button">Next / 下一页</button>
<output id="status" aria-live="polite"></output></div>
<div id="gallery"></div>
<div class="pager"><button id="previousBottom" type="button">Previous / 上一页</button><button id="nextBottom" type="button">Next / 下一页</button></div>
</main><script id="dataset" type="application/json">
"""

TAIL = """
</script><script>
const rows=JSON.parse(document.querySelector("#dataset").textContent);
const results=document.querySelector("#gallery");
const family=document.querySelector("#family");
let page=0;
function make(parent, tag, text) {
  const element=document.createElement(tag);
  if (text !== undefined) element.textContent=text;
  parent.append(element);
  return element;
}
function refresh(scroll=false) {
  const picked=family.value ? rows.filter(row=>row.family===family.value) : rows;
  const pages=Math.ceil(picked.length/20);
  page=Math.max(0,Math.min(page,pages-1));
  results.replaceChildren();
  for (const row of picked.slice(page*20,page*20+20)) {
    const trial=make(results,"section"); trial.className="trial";
    make(trial,"h2",row.trial+" · "+row.title);
    const info=make(trial,"p","Plan "+row.plan+" · "+row.count+" scored windows · "+row.label+" · "+row.delta+" s");
    info.className="subtitle";
    const frames=make(trial,"div"); frames.className="frames";
    row.images.forEach((bytes,index)=>{
      const group=make(frames,"figure");
      const pic=make(group,"img"); pic.loading="lazy"; pic.width=160; pic.height=90;
      pic.src="data:image/jpeg;base64,"+bytes;
      pic.alt=row.captions[index];
      make(group,"figcaption",row.captions[index]);
    });
  }
  document.querySelector("#status").textContent=picked.length+" trials · page "+(page+1)+" of "+pages;
  for (const name of ["prev","previousBottom"]) document.getElementById(name).disabled=page===0;
  for (const name of ["next","nextBottom"]) document.getElementById(name).disabled=page+1>=pages;
  if(scroll) window.scrollTo({top:0});
}
family.addEventListener("change",()=>{page=0;refresh()});
for (const name of ["prev","previousBottom"]) document.getElementById(name).onclick=()=>{page--;refresh(true)};
for (const name of ["next","nextBottom"]) document.getElementById(name).onclick=()=>{page++;refresh(true)};
refresh();
</script></body></html>
"""


def as_jpeg(image):
    ok, bytes_ = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("Internal image failed to encode")
    return b64encode(bytes_).decode("ascii")


def representative(case, bundle):
    row = case["row"]
    path = row["frame_asset"]
    payload = bundle.read(path)
    if sha256(payload).hexdigest() != row["frame_asset_sha256"]:
        raise ValueError(f"Unexpected digest: {path}")
    selected = np.flatnonzero(case["y"] != 0)
    if not len(selected):
        selected = np.arange(len(case["y"]))
    index = selected[len(selected)//2]
    current, previous = case["pairs"][index]
    with np.load(BytesIO(payload), allow_pickle=False) as frames:
        ids, gray = frames["frame_id"], frames["gray"]
    ivec = np.searchsorted(ids,[previous,current])
    if not np.array_equal(ids[ivec],[previous,current]):
        raise ValueError(f"Representative endpoints unavailable: {path}")
    a,b = gray[ivec]
    visual = FeatureExtractor(np.median(gray[:3], axis=0).astype(np.uint8))
    difference = b.astype(np.float32) - a
    difference -= np.median(difference[visual.samples])
    heat = cv2.applyColorMap(np.uint8(np.clip(np.abs(difference)*12,0,255)), cv2.COLORMAP_INFERNO)
    family = row["family"]
    return dict(trial=row["trial"],plan=row["plan"],family=family[:2],title=family,
                count=row["pairs"],label={-1:"Specimen axial −",0:"Zero axial target",1:"Specimen axial +"}[case["y"][index]],
                delta=f'{(case["clock"][current]-case["clock"][previous])*1e-9:.3f}',
                images=[as_jpeg(x) for x in (a,b,heat)],
                captions=[f"Earlier frame {previous}",f"Current frame {current}","Bias-corrected change"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data",type=Path,default=DEFAULT_DATA)
    args=parser.parse_args()
    cv2.setNumThreads(1)
    cases, manifest=verified_cases(args.data)
    if hash_file(args.frames)!=manifest["archive_sha256"]:
        raise ValueError("Input archive checksum differs from the public manifest")
    with zipfile.ZipFile(args.frames) as bundle:
        rows=[representative(case,bundle) for case in cases]
    encoded=json.dumps(rows,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(HEAD+encoded+TAIL,encoding="utf8")
    print(f"Reviewed {len(rows)} trial groups. Saved {args.output.stat().st_size:,} bytes.")


if __name__=="__main__":
    main()
