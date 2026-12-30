"""Render three pitch angles per aisle side from 2:1 equirectangular panoramas."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def pixel_rays(u, v, size, fov, pitch):
    """Return (right, up, outward) relative to the level side view. Pixel centres start at 0."""
    if size < 2 or not 0 < fov < 180 or not -90 <= pitch <= 90:
        raise ValueError("Invalid image size, field of view or pitch")
    scale = 2 * math.tan(math.radians(fov / 2)) / size
    a = (np.asarray(u) - (size - 1) / 2) * scale
    b = ((size - 1) / 2 - np.asarray(v)) * scale
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return a, s + c*b, c - s*b


def panorama_pixel(u, v, size, fov, pitch, yaw, width, height):
    """Map a single view pixel centre back to its original panorama (subpixel x, y).

    Coordinates refer to the 0-based pixel centre grid. Interpolate across the
    horizontal seam modulo width. Use both yaw and pitch from the view manifest.
    """
    if not (width == 2 * height and height > 0 and math.isfinite(yaw)):
        raise ValueError("Expected 2:1 dimensions and finite yaw")
    if not (0 <= u <= size - 1 and 0 <= v <= size - 1):
        raise ValueError("Point outside view pixel centres")
    x, y, z = pixel_rays(u, v, size, fov, pitch)
    lon = math.atan2(x, z) + math.radians(yaw % 360)
    lat = math.atan2(y, math.hypot(x, z))
    px = ((0.5 + lon / (2 * math.pi)) * width - 0.5) % width
    py = (0.5 - lat / math.pi) * height - 0.5
    return px, min(max(py, 0), height - 1)


def plane_point(u, v, size, fov, pitch, distance, camera_height):
    """Optional approximate local offset and height on a vertical row plane, in metres."""
    if not (math.isfinite(distance) and distance > 0 and math.isfinite(camera_height)):
        raise ValueError("Need a finite positive plane distance and finite camera height")
    right, up, out = pixel_rays(u, v, size, fov, pitch)
    if out <= 1e-6:
        return None
    return float(right * distance/out), float(camera_height + up * distance/out)


def render(rgb, yaw, pitch, size=1024, fov=90):
    """Positive yaw looks right, positive pitch up. Bilinear sampling wraps horizontally."""
    h, w, channels = rgb.shape
    if w != 2*h or channels != 3 or not math.isfinite(yaw):
        raise ValueError("Expected 2:1 RGB input and a finite yaw")
    out = np.empty((size, size, 3), dtype=np.uint8)
    u = np.arange(size, dtype=np.float32)[None, :]
    for start in range(0, size, 128):
        v = np.arange(start, min(start+128, size), dtype=np.float32)[:, None]
        x, y, z = pixel_rays(u, v, size, fov, pitch)
        lon = np.arctan2(x, z) + math.radians(yaw % 360)
        lat = np.arctan2(y, np.hypot(x, z))
        sx = (0.5 + lon/(2*math.pi))*w - 0.5
        sy = np.clip((0.5 - lat/math.pi)*h - 0.5, 0, h-1)
        fx, fy = np.floor(sx), np.floor(sy)
        dx, dy = (sx-fx)[..., None], (sy-fy)[..., None]
        x0, y0 = fx.astype(np.int32) % w, fy.astype(np.int32)
        x1, y1 = (x0+1) % w, np.minimum(y0+1, h-1)
        top = rgb[y0,x0]*(1-dx) + rgb[y0,x1]*dx
        bottom = rgb[y1,x0]*(1-dx) + rgb[y1,x1]*dx
        out[start:start+len(v)] = np.rint(top*(1-dy)+bottom*dy).clip(0,255)
    return Image.fromarray(out)


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def project(path, dest, forward, size, fov, tilt):
    if not (math.isfinite(forward) and 0 < tilt <= 90 and 0 < fov < 180 and 64 <= size <= 4096):
        raise ValueError("Invalid forward direction, tilt, field of view or output size")
    raw = path.read_bytes()
    with Image.open(BytesIO(raw)) as source:
        if source.width != 2*source.height:
            raise ValueError(f"{path.name} is not a 2:1 panorama")
        rgb = np.asarray(source.convert("RGB"))
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(source=path.name, sha256=sha256(raw).hexdigest(), width=rgb.shape[1],
                height=rgb.shape[0], forward_deg=forward, fov_deg=fov, size=size,
                orientation="user supplied, not calibrated", views=[])
    sheet = Image.new("RGB", (1352, 1040), "#f6f7f3")
    draw = ImageDraw.Draw(sheet)
    draw.text((25,14), "Tomato inspection   /   Perspective views", font=font(28), fill="#153f39")
    draw.text((25,54),f"{path.name}    |    Forward {forward:+g} deg (assumed)    |    FOV {fov:g} deg    |    No height calibration",font=font(18),fill="#345668")
    for j,(side,bearing) in enumerate([("left",-90),("right",90)]):
        yaw = (forward+bearing+180)%360-180
        for i,(name,pitch) in enumerate([("up",tilt),("level",0),("down",-tilt)]):
            face = render(rgb,yaw,pitch,size,fov)
            file = f"{side}_{name}.jpg"
            face.save(dest/file,quality=96,subsampling=0)
            meta["views"].append(dict(file=file,side=side,yaw_deg=yaw,pitch_deg=pitch))
            x,y = 24+i*440, 128+j*474
            draw.text((x,y-32),f"{side.upper()}     /     {name}    {pitch:+g} deg",font=font(20),fill="#15554a")
            sheet.paste(face.resize((424,424),Image.Resampling.LANCZOS if hasattr(Image,'Resampling') else Image.LANCZOS),(x,y))
    sheet.save(dest/"preview.jpg",quality=93)
    (dest/"manifest.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--forward",type=float,required=True,help="Aisle heading in the panorama, degrees right of centre")
    parser.add_argument("--size",type=int,default=1024)
    parser.add_argument("--fov",type=float,default=90)
    parser.add_argument("--tilt",type=float,default=25)
    args = parser.parse_args()
    for image in args.images:
        target = args.out/image.stem
        project(image,target,args.forward,args.size,args.fov,args.tilt)
        print(target)
