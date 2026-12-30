from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import asdict, fields as dataclass_fields
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .detectors import CLASS_COLORS, class_order_for
from .mapping import Pose, SpatialDetection


def _plant_columns(
    poses: list[Pose],
    detections: list[SpatialDetection],
    map_size: tuple[int, int] | None = None,
    map_width_m: float = 35.0,
    row_offset_m: float = 1.20,
    taxonomy: str | None = None,
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[SpatialDetection]] = {}
    for item in detections:
        grouped.setdefault((item.frame, item.side), []).append(item)

    class_order = class_order_for([item.class_name for item in detections], taxonomy)
    plants: list[dict[str, object]] = []
    for pose in poses:
        match = re.search(r"panoramic(\d+)", pose.frame, flags=re.IGNORECASE)
        frame_label = match.group(1) if match else Path(pose.frame).stem
        for side, side_label, offset in (("left", "L", row_offset_m), ("right", "R", -row_offset_m)):
            items = grouped.get((pose.frame, side), [])
            counts = Counter(item.class_name for item in items)
            cubes = [
                {"class_name": item.class_name, "confidence": round(item.confidence, 6),
                 "x": item.x, "y": item.y, "z": item.z, "track_id": item.track_id,
                 "position_source": item.position_source}
                for class_name in class_order
                for item in sorted(
                    (candidate for candidate in items if candidate.class_name == class_name),
                    key=lambda candidate: candidate.confidence,
                    reverse=True,
                )
            ]
            plants.append(
                {
                    "plant_id": f"P{frame_label}-{side_label}",
                    "observation_id": f"{pose.frame}:{side}",
                    "frame": pose.frame,
                    "frame_label": frame_label,
                    "side": side,
                    "x": round(pose.x - math.sin(pose.yaw) * offset, 6),
                    "y": round(pose.y + math.cos(pose.yaw) * offset, 6),
                    "total": len(items),
                    "counts": {name: counts.get(name, 0) for name in class_order},
                    "cubes": cubes,
                    "map_px": round(
                        pose.map_px - math.sin(pose.yaw) * offset * map_size[0] / map_width_m
                        if map_size else pose.map_px,
                        3,
                    ),
                    "map_py": round(
                        pose.map_py - math.cos(pose.yaw) * offset * map_size[0] / map_width_m
                        if map_size else pose.map_py,
                        3,
                    ),
                    "assignment_source": "frame_side_proxy",
                }
            )
    return plants


def _rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    return tuple(int(value[index : index + 2], 16) for index in (0, 2, 4))


def write_csv_files(output_dir: Path, poses: list[Pose], detections: list[SpatialDetection], row_offset_m: float = 1.20, taxonomy: str | None = None) -> None:
    with (output_dir / "trajectory.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = list(asdict(poses[0]).keys()) if poses else ["frame", "x", "y", "z", "yaw", "map_px", "map_py", "source", "route"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(item) for item in poses)

    with (output_dir / "detections.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [field.name for field in dataclass_fields(SpatialDetection)]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(item.to_dict() for item in detections)

    class_order = class_order_for([item.class_name for item in detections], taxonomy)
    observation_rows = []
    plant_rows = []
    for plant in _plant_columns(poses, detections, row_offset_m=row_offset_m, taxonomy=taxonomy):
        counts = plant["counts"]
        observation_rows.append(
            {
                "observation_id": plant["observation_id"],
                "frame": plant["frame"],
                "side": plant["side"],
                "x": plant["x"],
                "y": plant["y"],
                "detection_count": plant["total"],
                **{name: counts[name] for name in class_order},
                "assignment_source": plant["assignment_source"],
            }
        )
        plant_rows.append(
            {
                "plant_id": plant["plant_id"],
                "frame": plant["frame"],
                "side": plant["side"],
                "x": plant["x"],
                "y": plant["y"],
                "total": plant["total"],
                **{name: counts[name] for name in class_order},
                "assignment_source": plant["assignment_source"],
            }
        )
    with (output_dir / "observations.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "observation_id", "frame", "side", "x", "y", "detection_count",
            *class_order, "assignment_source",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(observation_rows)

    # Preserve the legacy export without treating its proxy IDs as real plants.
    with (output_dir / "plants.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "plant_id", "frame", "side", "x", "y", "total",
            *class_order, "assignment_source",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(plant_rows)


def draw_map_overlay(map_image: Image.Image, poses: list[Pose], detections: list[SpatialDetection], output_path: Path, taxonomy: str | None = None) -> None:
    canvas = map_image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.load_default(size=13)
    route_points: dict[int, list[tuple[float, float]]] = {}
    for pose in poses:
        route_points.setdefault(pose.route, []).append((pose.map_px, pose.map_py))
    for points in route_points.values():
        if len(points) > 1:
            draw.line(points, fill=(14, 116, 144, 220), width=3)
    for pose in poses:
        draw.ellipse((pose.map_px - 2, pose.map_py - 2, pose.map_px + 2, pose.map_py + 2), fill=(8, 145, 178, 240))
    for detection in detections:
        color = (*_rgb(CLASS_COLORS[detection.class_name]), 220)
        radius = 2 + int(detection.confidence)
        draw.ellipse(
            (detection.map_px - radius, detection.map_py - radius, detection.map_px + radius, detection.map_py + radius),
            fill=color,
            outline=(255, 255, 255, 230),
            width=1,
        )
    legend_x, legend_y = 12, 12
    class_order = class_order_for([item.class_name for item in detections], taxonomy)
    draw.rounded_rectangle((6, 6, 230, 28 + len(class_order) * 20), radius=8, fill=(255, 255, 255, 220), outline=(15, 23, 42, 150))
    draw.text((legend_x, legend_y), "Tomato maturity", fill=(15, 23, 42), font=font)
    for index, name in enumerate(class_order, start=1):
        color = CLASS_COLORS[name]
        y = legend_y + index * 20
        draw.ellipse((legend_x, y, legend_x + 10, y + 10), fill=(*_rgb(color), 255))
        draw.text((legend_x + 17, y - 2), name, fill=(15, 23, 42), font=font)
    canvas.save(output_path, quality=95)


def write_summary(
    output_dir: Path,
    poses: list[Pose],
    detections: list[SpatialDetection],
    detector_name: str,
    pose_source: str,
    processed_frames: int,
    taxonomy: str | None = None,
) -> dict[str, object]:
    counts = Counter(item.class_name for item in detections)
    plants = _plant_columns(poses, detections, taxonomy=taxonomy)
    limitations = [
        "detections are model predictions rather than independently verified ground truth",
        "each plant column is a frame-side proxy because individual plant IDs were not supplied",
    ]
    if pose_source == "synthetic_map_path":
        limitations.append("synthetic_map_path is generated from filename order; not surveyed positions")
    if any(d.position_source == "assumed_row_plane" for d in detections):
        limitations.append("row distance is assumed when depth is unavailable; background rows cannot be verified")
    limitations.append("track IDs are within-pass spatial association candidates, not verified unique fruit identities")
    if detector_name.startswith("color_shape_fallback"):
        limitations.insert(
            0,
            "color_shape_fallback is an engineering demonstration used when trained YOLO weights are unavailable",
        )
    class_order = class_order_for([item.class_name for item in detections], taxonomy)
    summary: dict[str, object] = {
        "taxonomy": taxonomy,
        "processed_frames": processed_frames,
        "trajectory_points": len(poses),
        "detections": len(detections),
        "plant_columns": len(plants),
        "plants_with_detections": sum(int(plant["total"] > 0) for plant in plants),
        "class_counts": {name: counts.get(name, 0) for name in class_order},
        "detector": detector_name,
        "pose_source": pose_source,
        "plant_assignment": "frame_side_proxy",
        "count_unit": "detection_observation",
        "grouping_unit": "frame_side",
        "unique_fruit_count_validated": False,
        "unique_plant_assignment_validated": False,
        "limitations": limitations,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PTRDMS | 3D Tomato Bunch View</title>
<style>
:root{--ink:#173d30;--muted:#61756b;--line:#d7e3db}*{box-sizing:border-box}body{margin:0;background:linear-gradient(145deg,#e8f2e9,#faf8ef);color:var(--ink);font:14px Inter,system-ui,sans-serif}header,main{max-width:1320px;margin:auto}header{padding:14px 20px 8px}h1{font-size:clamp(22px,3vw,32px);letter-spacing:-.04em;margin:0}h2{font-size:15px;margin:0 0 7px}header p,.note,.subtle{color:var(--muted);line-height:1.4}.wrap{padding:0 20px 18px}.panel,.card{background:#ffffffed;border:1px solid var(--line);border-radius:14px;box-shadow:0 8px 22px #31503d12}.panel{padding:12px}.controls,.legend,.count-line{display:flex;gap:8px;flex-wrap:wrap}.controls{align-items:center;margin:5px 0 7px}.legend span,.count-line span{display:inline-flex;align-items:center;gap:4px;color:var(--muted);font-size:11px}.dot{width:9px;height:9px;border-radius:50%;border:1px solid #173d3055;display:inline-block}.scene{height:min(610px,calc(100vh - 170px));min-height:410px;width:100%;display:block;border-radius:11px;border:1px solid var(--line);background:linear-gradient(#f6faf6,#edf3ed);cursor:grab}.scene:active{cursor:grabbing}.warning{margin-top:7px;color:var(--muted);font-size:11px;line-height:1.3}.detail-grid{display:grid;grid-template-columns:1fr;gap:10px;margin:0}.photo-placeholder,.photo-detail{min-height:150px;border:1px dashed var(--line);border-radius:10px;background:#f4f7f4}.photo-placeholder{display:grid;place-items:center;padding:14px;text-align:center;color:var(--muted);font-size:12px}.photo-detail[hidden]{display:none}.photo-detail{margin:0;overflow:hidden;border-style:solid}.photo-detail img{width:100%;height:150px;object-fit:contain;display:block}.photo-detail figcaption{padding:7px 9px;color:var(--muted);font-size:11px;line-height:1.35}.mini-map{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:10px;background:#eff4ef}.mini-map img{display:block;width:100%;max-height:130px;object-fit:contain;opacity:.55}.mini-point{position:absolute;width:7px;height:7px;border-radius:50%;background:#2f6f4f;border:1px solid #fff;transform:translate(-50%,-50%);cursor:pointer}.mini-point.selected{outline:2px solid #122a20;outline-offset:2px}.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin-top:8px}.card{padding:7px 8px;min-width:0}.card b{font-size:18px;display:block}.card span{color:var(--muted);font-size:10px}@media(min-width:851px){.wrap{height:calc(100vh - 70px);display:grid;grid-template-columns:minmax(0,1fr) 330px;gap:12px;overflow:hidden}.main-panel{grid-column:1;min-height:0}.detail-grid{grid-column:2;min-height:0;align-content:start}.detail-grid>.panel{padding:10px}.detail-grid .note{display:none}}@media(max-width:850px){.wrap{padding:0 14px 28px}.scene{height:460px}header{padding:14px 14px 8px}}
</style></head><body><header><h1>PTRDMS</h1></header><main class="wrap">
<section class="panel main-panel"><h2>3D ripeness observation view</h2><div class="controls" id="filters"></div><canvas class="scene" id="scene" role="img" aria-label="Three-dimensional ripeness observations grouped by source frame and side"></canvas><div class="legend" id="legend"></div><div class="warning">Dashed guides connect detections grouped at the same inspection position and viewing side.</div></section>
<section class="detail-grid"><article class="panel" id="source-panel" hidden><h2>Selected source view</h2><figure class="photo-detail" id="detail" hidden><img id="photo" alt="Annotated tomato panorama view"><figcaption><strong id="where"></strong><div id="meta"></div><div class="count-line" id="counts"></div></figcaption></figure></article><article class="panel"><h2>Row location</h2><div class="mini-map" id="mini-map"><img src="map_base.png" alt="Facility map"></div><section class="cards" id="cards"></section></article></section></main>
<script>
const DATA=__DATA__, colors=DATA.colors, plants=DATA.plants, summary=DATA.summary, evidence=DATA.evidence||{};
document.querySelector('h1').textContent='PTRDMS';
// Show individual estimated coordinates by default only when a registered
// measured range is available.  Otherwise, a relative observation layout is
// clearer and does not visually overstate assumed-row-plane positions.
let coordinateMode=summary.range_source==='registered_measured_range';
const modeButton=document.createElement('button');const updateModeButton=()=>{modeButton.textContent=coordinateMode?'Mode: estimated coordinates':'Mode: relative observation layout'};modeButton.onclick=()=>{coordinateMode=!coordinateMode;updateModeButton();draw()};updateModeButton();document.querySelector('.main-panel h2').after(modeButton);
const labels={processed_frames:'Processed frames',plant_columns:'Observation positions',detections:'Detection observations',immature:'Immature',mature_green:'Mature green',harvest_ready:'Harvest ready',overripe_or_defective:'Overripe / defective',green_mature:'Green maturity',discoloration:'Discoloration',mature:'Maturity'};
const enabled=Object.fromEntries(Object.keys(colors).map(key=>[key,true]));document.querySelector('#filters').innerHTML=Object.entries(colors).map(([key,color])=>`<label><input type="checkbox" data-k="${key}" checked><i class="dot" style="background:${color}"></i>${labels[key]}</label>`).join('');document.querySelectorAll('#filters input').forEach(node=>node.addEventListener('change',()=>{enabled[node.dataset.k]=node.checked;draw()}));
document.querySelector('#legend').innerHTML=Object.entries(colors).map(([key,color])=>`<span><i class="dot" style="background:${color}"></i>${labels[key]}</span>`).join('')+`<span><i class="dot" style="background:#2f6f4f"></i>Visual vine</span><span><i class="dot" style="background:#9ca3af"></i>Relative layout</span>`;
const metrics=[['processed_frames',summary.processed_frames],['plant_columns',summary.plant_columns],['detections',summary.detections],...Object.entries(summary.class_counts)];document.querySelector('#cards').innerHTML=metrics.map(([k,v])=>`<div class="card"><b style="color:${colors[k]||'#173d30'}">${v}</b><span>${labels[k]||k}</span></div>`).join('');
const gallery=new Map(DATA.gallery.map(item=>[`${item.frame}|${item.side}`,item]));const map=document.querySelector('#mini-map'),W=DATA.map_size.width,H=DATA.map_size.height;let selected=null;
for(const plant of plants){const p=document.createElement('button');p.className='mini-point';p.style.left=`${Math.max(0,Math.min(100,plant.map_px/W*100))}%`;p.style.top=`${Math.max(0,Math.min(100,plant.map_py/H*100))}%`;p.dataset.id=plant.plant_id;p.title=plant.plant_id;p.addEventListener('click',()=>select(plant));map.appendChild(p)}
function select(plant){selected=plant.plant_id;const item=gallery.get(`${plant.frame}|${plant.side}`),detail=document.querySelector('#detail');document.querySelector('#source-panel').hidden=false;detail.hidden=false;document.querySelector('#photo').src=item?.path||'';document.querySelector('#where').textContent=plant.plant_id;document.querySelector('#meta').textContent=`${plant.frame} | ${plant.side} side | ${plant.total} detected fruit`;document.querySelector('#counts').innerHTML=Object.entries(plant.counts).filter(([,n])=>n).map(([k,n])=>`<span><i class="dot" style="background:${colors[k]}"></i>${labels[k]} ${n}</span>`).join('')||'<span>No detected fruit</span>';document.querySelectorAll('.mini-point').forEach(p=>p.classList.toggle('selected',p.dataset.id===selected));draw()}
const canvas=document.querySelector('#scene'),ctx=canvas.getContext('2d');let yaw=-.55,zoom=1,drag=false,last=[0,0],hit=[];const minX=Math.min(...plants.map(p=>p.x)),maxX=Math.max(...plants.map(p=>p.x)),minY=Math.min(...plants.map(p=>p.y)),maxY=Math.max(...plants.map(p=>p.y));
function resize(){const r=canvas.getBoundingClientRect(),d=devicePixelRatio||1;canvas.width=r.width*d;canvas.height=r.height*d;ctx.setTransform(d,0,0,d,0,0);draw()}function project(p,w,h,scale){const x=p.x-(minX+maxX)/2,y=p.y-(minY+maxY)/2,rx=x*Math.cos(yaw)-y*Math.sin(yaw),depth=x*Math.sin(yaw)+y*Math.cos(yaw);return{x:w/2+rx*scale,y:h*.78+depth*scale*.36-(p.z||0)*scale*.44,depth}}
function vineHeight(plant){return Math.max(1.9,.82+plant.cubes.length*.38)}function fruitPosition(plant,cube,index){if(coordinateMode)return {x:cube.x,y:cube.y,z:cube.z};const base=.52+index*.36+(Number.isFinite(cube.z)?Math.min(1.5,Math.max(0,cube.z))*.12:0),side=plant.side==='left'?1:-1,angle=index*2.17+(plant.side==='left'?.5:1.1);return{x:plant.x+side*(.25+.10*(index%3))+Math.cos(angle)*.25,y:plant.y+Math.sin(angle)*.28,z:Math.min(vineHeight(plant)-.16,base)}}
function line(a,b,color,width,dash=[]){ctx.save();ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();ctx.restore()}function sphere(q,r,color){const g=ctx.createRadialGradient(q.x-r*.35,q.y-r*.4,1,q.x,q.y,r);g.addColorStop(0,'#fff');g.addColorStop(.14,color);g.addColorStop(1,'#173d30');ctx.beginPath();ctx.arc(q.x,q.y,r,0,Math.PI*2);ctx.fillStyle=g;ctx.fill();ctx.strokeStyle='#ffffff';ctx.lineWidth=1.2;ctx.stroke()}
function draw(){const w=canvas.clientWidth,h=canvas.clientHeight,scale=Math.min(w/Math.max(13,maxX-minX+5),h/10)*zoom;ctx.clearRect(0,0,w,h);ctx.fillStyle='#f5f9f5';ctx.fillRect(0,0,w,h);hit=[];const rowBase=project({x:minX-1,y:minY-1,z:0},w,h,scale);for(let i=0;i<5;i++){const a=project({x:minX-1,y:minY-1+i*(maxY-minY+2)/4,z:0},w,h,scale),b=project({x:maxX+1,y:minY-1+i*(maxY-minY+2)/4,z:0},w,h,scale);line(a,b,'#d4dfd5',1)}const ordered=[...plants].sort((a,b)=>project(a,w,h,scale).depth-project(b,w,h,scale));for(const plant of ordered){const base=project({...plant,z:0},w,h,scale),top=project({...plant,z:vineHeight(plant)},w,h,scale),isSelected=plant.plant_id===selected;if(!coordinateMode)line(base,top,isSelected?'#173d30':'#2f6f4f',isSelected?4:2.2,[4,3]);ctx.beginPath();ctx.arc(base.x,base.y,5,0,Math.PI*2);ctx.fillStyle=plant.total?'#2f6f4f':'#a7b4ac';ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1.4;ctx.stroke();for(let i=0;i<plant.cubes.length;i++){const cube=plant.cubes[i];if(!enabled[cube.class_name])continue;const pos=fruitPosition(plant,cube,i),fruit=project(pos,w,h,scale),branch=project({x:plant.x,y:plant.y,z:pos.z},w,h,scale);if(!coordinateMode)line(branch,fruit,isSelected?'#173d30':'#4f8d63',1.4);const radius=5+cube.confidence*4;sphere(fruit,radius,colors[cube.class_name]);hit.push({x:fruit.x,y:fruit.y,r:radius+4,plant})}ctx.fillStyle='#4b6054';ctx.font='10px Inter';ctx.fillText(plant.plant_id.replace('P',''),base.x+7,base.y+12)}ctx.fillStyle='#61756b';ctx.font='12px Inter';ctx.fillText(coordinateMode?'Estimated coordinates | '+(summary.range_source||'unverified source'):'Observation layout | dashed guides group detections by inspection position',16,24)}
function find(x,y){return [...hit].reverse().find(h=>Math.hypot(x-h.x,y-h.y)<=h.r)}canvas.addEventListener('mousedown',e=>{drag=true;last=[e.clientX,e.clientY]});window.addEventListener('mouseup',e=>{if(!drag)return;drag=false;const r=canvas.getBoundingClientRect(),item=find(e.clientX-r.left,e.clientY-r.top);if(item)select(item.plant)});canvas.addEventListener('mousemove',e=>{if(!drag)return;yaw+=(e.clientX-last[0])*.008;last=[e.clientX,e.clientY];draw()});canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.55,Math.min(2.2,zoom*(e.deltaY>0?.9:1.1)));draw()},{passive:false});window.addEventListener('resize',resize);resize();
</script></body></html>'''


def write_html_report(
    output_dir: Path,
    summary: dict[str, object],
    poses: list[Pose],
    detections: list[SpatialDetection],
    gallery: list[dict[str, object]],
    map_width_m: float,
    map_height_m: float,
    map_size: tuple[int, int],
    row_offset_m: float = 1.20,
    evidence: dict[str, object] | None = None,
) -> None:
    data = {
        "summary": summary,
        "colors": {name: CLASS_COLORS[name] for name in class_order_for([item.class_name for item in detections], summary.get("taxonomy"))},
        "points": [item.to_dict() for item in detections],
        "plants": _plant_columns(poses, detections, map_size, map_width_m, row_offset_m, summary.get("taxonomy")),
        "trajectory": [asdict(item) for item in poses],
        "gallery": gallery,
        "extent": {"x": map_width_m, "y": map_height_m},
        "map_size": {"width": map_size[0], "height": map_size[1]},
        "evidence": evidence or {},
    }
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    (output_dir / "index.html").write_text(HTML_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
