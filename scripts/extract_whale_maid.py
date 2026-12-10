import json
import math
import os
import shutil
from collections import deque
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "raw_layers")
OUT_MODEL_DIR = os.path.join(ROOT, "public", "model")
OUT_PARTS_DIR = os.path.join(OUT_MODEL_DIR, "parts")
SCRATCH_DIR = os.path.join(ROOT, "showcase", "qa", "assets")

os.makedirs(OUT_PARTS_DIR, exist_ok=True)
os.makedirs(SCRATCH_DIR, exist_ok=True)

W, H = 864, 1152
MID_X = W // 2  # 432


def clear_parts_dir():
    for fn in os.listdir(OUT_PARTS_DIR):
        if fn.endswith(".png"):
            os.remove(os.path.join(OUT_PARTS_DIR, fn))


def load_rgb(name: str) -> Image.Image:
    return Image.open(os.path.join(RAW_DIR, name)).convert("RGB")


def matte_remove_grey_bfs(
    img: Image.Image,
    tol: int = 24,
    chroma_tol: int = 32,
    remove_enclosed_holes: bool = False,
    hole_tol: int = 16,
) -> Image.Image:
    """Remove solid neutral-grey background via border BFS flood-fill + optional enclosed-pocket
    removal (for looping hair curls) + un-premultiplied edge de-fringing."""
    w, h = img.size
    px = list(img.getdata())

    corners = [px[0], px[w - 1], px[(h - 1) * w], px[h * w - 1]]
    bg_r = sum(c[0] for c in corners) / 4.0
    bg_g = sum(c[1] for c in corners) / 4.0
    bg_b = sum(c[2] for c in corners) / 4.0

    def is_bg_pixel(idx: int, t: int = tol, ct: int = chroma_tol) -> bool:
        r, g, b = px[idx]
        d = max(abs(r - bg_r), abs(g - bg_g), abs(b - bg_b))
        chroma = max(r, g, b) - min(r, g, b)
        return d <= t and chroma <= ct

    visited = bytearray(w * h)
    q = deque()
    for x in range(w):
        for y in (0, h - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append(idx)
    for y in range(h):
        for x in (0, w - 1):
            idx = y * w + x
            if not visited[idx] and is_bg_pixel(idx):
                visited[idx] = 1
                q.append(idx)

    while q:
        idx = q.popleft()
        x = idx % w
        y = idx // w
        for ni in (
            idx - 1 if x > 0 else -1,
            idx + 1 if x + 1 < w else -1,
            idx - w if y > 0 else -1,
            idx + w if y + 1 < h else -1,
        ):
            if ni >= 0 and not visited[ni] and is_bg_pixel(ni):
                visited[ni] = 1
                q.append(ni)

    # For hair/arms sheets with looping curls, also flood-fill enclosed grey background pockets
    if remove_enclosed_holes:
        for idx in range(w * h):
            if not visited[idx] and is_bg_pixel(idx, t=hole_tol, ct=26):
                visited[idx] = 1
                q.append(idx)
                while q:
                    cur = q.popleft()
                    cx = cur % w
                    cy = cur // w
                    for ni in (
                        cur - 1 if cx > 0 else -1,
                        cur + 1 if cx + 1 < w else -1,
                        cur - w if cy > 0 else -1,
                        cur + w if cy + 1 < h else -1,
                    ):
                        if ni >= 0 and not visited[ni] and is_bg_pixel(ni, t=tol, ct=chroma_tol):
                            visited[ni] = 1
                            q.append(ni)

    out = [(0, 0, 0, 0)] * (w * h)
    for idx in range(w * h):
        if visited[idx]:
            continue
        r, g, b = px[idx]
        x = idx % w
        y = idx // w
        touch_bg = False
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and visited[ny * w + nx]:
                touch_bg = True
                break
        if touch_bg:
            dist = math.sqrt((r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2)
            a = max(0.0, min(1.0, (dist - 8.0) / 36.0))
            if a <= 0.03:
                continue
            ur = int(max(0, min(255, round((r - bg_r * (1.0 - a)) / a))))
            ug = int(max(0, min(255, round((g - bg_g * (1.0 - a)) / a))))
            ub = int(max(0, min(255, round((b - bg_b * (1.0 - a)) / a))))
            out[idx] = (ur, ug, ub, int(round(a * 255)))
        else:
            out[idx] = (r, g, b, 255)

    res = Image.new("RGBA", (w, h))
    res.putdata(out)
    return res


def filter_rgba(img: Image.Image, pred) -> Image.Image:
    w, h = img.size
    px = list(img.getdata())
    out = [(0, 0, 0, 0)] * (w * h)
    for idx, (r, g, b, a) in enumerate(px):
        if a == 0:
            continue
        y, x = divmod(idx, w)
        v = pred(x, y, r, g, b, a)
        if v is True:
            out[idx] = (r, g, b, a)
        elif isinstance(v, tuple):
            out[idx] = v
    res = Image.new("RGBA", (w, h))
    res.putdata(out)
    return res


def find_bbox(img: Image.Image, alpha_thr: int = 8):
    w, h = img.size
    px = list(img.getdata())
    min_x, min_y, max_x, max_y = w, h, -1, -1
    for idx, (_, _, _, a) in enumerate(px):
        if a > alpha_thr:
            y, x = divmod(idx, w)
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
    if max_x < min_x:
        return {"x": 0, "y": 0, "w": 1, "h": 1}
    return {"x": min_x, "y": min_y, "w": max_x - min_x + 1, "h": max_y - min_y + 1}


def crop_and_save(img: Image.Image, part_id: str, pad: int = 8):
    raw_box = find_bbox(img, 6)
    x0 = max(0, raw_box["x"] - pad)
    y0 = max(0, raw_box["y"] - pad)
    x1 = min(W - 1, raw_box["x"] + raw_box["w"] - 1 + pad)
    y1 = min(H - 1, raw_box["y"] + raw_box["h"] - 1 + pad)
    cropped = img.crop((x0, y0, x1 + 1, y1 + 1))
    cropped.save(os.path.join(OUT_PARTS_DIR, f"{part_id}.png"))
    return {
        "src": f"./model/parts/{part_id}.png",
        "bounds": {"x": x0, "y": y0, "w": x1 - x0 + 1, "h": y1 - y0 + 1},
        "rawBox": raw_box,
    }


def extract_bodice(master: Image.Image, arms_rgba: Image.Image) -> Image.Image:
    """Extract navy maid bodice + stand collar + blue-gem bow tie + white shoulder ruffles
    from master_front.jpg cleanly with gap-free outer wing-ruffle contour & dense mirror-assisted
    hair-occlusion repair."""
    m_px = list(master.getdata())
    _ = arms_rgba  # arms render behind maid_bodice (zIndex 1..2 < 5), so never carve arm overlaps out

    bodice_mask = bytearray(W * H)
    hair_occl = bytearray(W * H)

    def lum_of(rgb: tuple[int, int, int]) -> float:
        return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]

    def corset_top_y(x: int) -> float:
        dx = abs(x - 432) / 70.0
        return 584.0 - 18.0 * math.sin(min(1.0, dx) * math.pi) + 6.0 * (dx ** 2)

    # 1. Trace symmetric outer boundary of the shoulder wing-ruffles (y=452..624) and corset waist (625..720)
    left_edge = {}
    right_edge = {}
    for y in range(450, 626):
        l_x = next(
            (x for x in range(280, 360)
             if lum_of(m_px[y * W + x]) > 188 and m_px[y * W + x][2] - m_px[y * W + x][0] < 24),
            None,
        )
        r_x = next(
            (x for x in range(584, 504, -1)
             if lum_of(m_px[y * W + x]) > 188 and m_px[y * W + x][2] - m_px[y * W + x][0] < 24),
            None,
        )
        if l_x is None and r_x is not None:
            l_x = 864 - r_x
        if r_x is None and l_x is not None:
            r_x = 864 - l_x
        if l_x is not None and r_x is not None:
            sym_l = min(l_x, max(284, 864 - r_x))
            sym_r = max(r_x, min(580, 864 - l_x))
            left_edge[y] = max(282, sym_l - 3)
            right_edge[y] = min(582, sym_r + 3)

    # Interpolate any missing rows in y=452..624
    for y in range(452, 625):
        if y not in left_edge:
            prev_y = max((yy for yy in left_edge if yy < y), default=None)
            next_y = min((yy for yy in left_edge if yy > y), default=None)
            if prev_y is not None and next_y is not None:
                t = (y - prev_y) / (next_y - prev_y)
                left_edge[y] = int(round(left_edge[prev_y] * (1 - t) + left_edge[next_y] * t))
                right_edge[y] = int(round(right_edge[prev_y] * (1 - t) + right_edge[next_y] * t))
            else:
                left_edge[y] = 296
                right_edge[y] = 568

    # Smooth the rounded bottom scallop tip of the shoulder wing-ruffle (y=620..638) into waist corset (639..722)
    l_624 = left_edge.get(624, 308)
    r_624 = right_edge.get(624, 556)
    for y in range(625, 642):
        t = (y - 624) / (641 - 624)
        eased = t * t * (3 - 2 * t)
        left_edge[y] = int(round(l_624 * (1 - eased) + 334 * eased))
        right_edge[y] = int(round(r_624 * (1 - eased) + 530 * eased))

    # Below y=641, hug the actual tapered dark-navy corset side seam cleanly so no white halo leaks out
    for y in range(642, 725):
        t = (y - 642) / (724 - 642)
        left_edge[y] = int(round(334 + t * 20))
        right_edge[y] = int(round(530 - t * 20))

    def top_y_limit(x: int) -> int:
        dc = abs(x - 432)
        if dc <= 42:
            return 445 + int(0.06 * dc)
        if dc <= 72:
            return int(round(456 + 10 * math.sin((dc - 42) / 30.0 * math.pi)))
        return int(round(452 + 0.008 * ((dc - 108) ** 2)))

    # Crisp geometric V-neck cutout matching collar opening so zero pink JPEG fringe remains on neck edge
    def in_vneck_opening(x: int, y: int) -> bool:
        if y >= 469:
            return False
        dx = abs(x - 432)
        if dx >= 42:
            return False
        # Clean inverted V-cone for skin neck above bow tie
        v_bottom_y = 468.0 - 0.56 * dx
        return y < v_bottom_y and (m_px[y * W + x][0] - m_px[y * W + x][2] > 2 or y < v_bottom_y - 2.5)

    for y in range(445, 725):
        x_min_lim = left_edge.get(y, 388 if y < 452 else 354)
        x_max_lim = right_edge.get(y, 476 if y < 452 else 510)
        if y < 452:
            x_min_lim = max(x_min_lim, 388)
            x_max_lim = min(x_max_lim, 476)
        for x in range(x_min_lim, x_max_lim + 1):
            if y < top_y_limit(x) or in_vneck_opening(x, y):
                continue
            idx = y * W + x
            r, g, b = m_px[idx]
            bodice_mask[idx] = 1
            dist_gem = math.hypot(x - 432, y - 487)

            # Diagonal navy suspender piping sits cleanly on the inner edge of the shoulder strap
            t_s = max(0.0, min(1.0, (y - 476) / (558 - 476))) if 468 <= y <= 558 else -1.0
            cx_l = 378.0 - 12.0 * t_s
            cx_r = 864.0 - cx_l
            on_strap = t_s >= 0.0 and (abs(x - cx_l) <= 5.5 or abs(x - cx_r) <= 5.5)

            # Dark-navy hair-curl outlines floating inside the white shoulder wing-ruffle zone
            in_wing_white_zone = (
                466 <= y <= 582
                and ((x_min_lim + 5 <= x <= 362) or (502 <= x <= x_max_lim - 5))
                and not on_strap
            )
            is_dark_navy = (r < 92 and g < 98 and b < 148 and g - r < 14)
            is_hair_outline_in_wing = in_wing_white_zone and (r < 110 and g < 118 and b < 165)

            is_sky_hair = (
                dist_gem > 22
                and not is_dark_navy
                and (
                    (b - r >= 22 and (g - r >= 8 or (b > 135 and lum_of((r, g, b)) < 228)))
                    or (b - r >= 34 and lum_of((r, g, b)) < 215)
                )
            )
            if is_sky_hair or is_hair_outline_in_wing:
                hair_occl[idx] = 1

    # Trim pure grey backdrop pixels on topmost collar/shoulder corners
    for _ in range(8):
        changed = False
        for y in range(445, 480):
            for x in range(282, 583):
                idx = y * W + x
                if not bodice_mask[idx]:
                    continue
                if any(not bodice_mask[(y + dy) * W + (x + dx)] for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                    r, g, b = m_px[idx]
                    if max(r, g, b) - min(r, g, b) < 26 and 132 < r < 192:
                        bodice_mask[idx] = 0
                        hair_occl[idx] = 0
                        changed = True
        if not changed:
            break

    # Dilate hair_occl 3px into anti-aliased blue fringe & curl outlines (stopping short of genuine navy corset/bow)
    dilated = bytearray(hair_occl)
    for y in range(447, 718):
        for x in range(284, 580):
            idx = y * W + x
            if hair_occl[idx] or not bodice_mask[idx]:
                continue
            r, g, b = m_px[idx]
            if math.hypot(x - 432, y - 487) <= 22:
                continue
            near_hair = any(
                hair_occl[(y + dy) * W + (x + dx)]
                for dy in range(-3, 4) for dx in range(-3, 4)
                if dx * dx + dy * dy <= 10
            )
            if near_hair and ((b - r >= 6 and lum_of((r, g, b)) < 236) or (y < 582 and (x <= 360 or x >= 504) and r < 135)):
                dilated[idx] = 1
    hair_occl = dilated

    # Pass 1: Mirror-fill occluded pixels from symmetric opposite side when clean
    work = list(m_px)
    still_occl = bytearray(hair_occl)
    for y in range(447, 725):
        for x in range(282, 583):
            idx = y * W + x
            if not (bodice_mask[idx] and hair_occl[idx]):
                continue
            mx = 864 - x
            if 282 <= mx <= 582:
                midx = y * W + mx
                if bodice_mask[midx] and not hair_occl[midx]:
                    work[idx] = m_px[midx]
                    still_occl[idx] = 0

    # Pass 2: Dense stride=1 interpolation along matching anatomical zone (zero checkerboard dithering!)
    def is_suspender_strap(x: int, y: int) -> bool:
        if not (468 <= y <= 558):
            return False
        t = (y - 476) / (558 - 476)
        cx_l = 378.0 - 12.0 * max(0.0, min(1.0, t))
        cx_r = 864.0 - cx_l
        return abs(x - cx_l) <= 4.5 or abs(x - cx_r) <= 4.5

    pass1_snap = list(work)
    for y in range(447, 725):
        for x in range(282, 583):
            idx = y * W + x
            if not (bodice_mask[idx] and still_occl[idx]):
                continue
            in_corset_zone = (y >= corset_top_y(x) and left_edge[y] + 10 <= x <= right_edge[y] - 10) or (y >= 628)
            if in_corset_zone:
                zone_target = (54, 59, 98)
                want_dark = True
            elif is_suspender_strap(x, y):
                zone_target = (52, 57, 95)
                want_dark = True
            else:
                zone_target = (247, 248, 254)
                want_dark = False

            acc_r = acc_g = acc_b = acc_w = 0.0
            for dy in range(-8, 9, 1):
                yy = y + dy
                if not (447 <= yy < 724):
                    continue
                for dx in range(-12, 13, 1):
                    xx = x + dx
                    if not (282 <= xx < 582):
                        continue
                    sidx = yy * W + xx
                    if not bodice_mask[sidx] or still_occl[sidx]:
                        continue
                    sr, sg, sb = pass1_snap[sidx]
                    slum = 0.299 * sr + 0.587 * sg + 0.114 * sb
                    if want_dark != (slum < 145):
                        continue
                    w = 1.0 / (1.0 + dx * dx * 0.14 + dy * dy * 0.28)
                    acc_r += sr * w
                    acc_g += sg * w
                    acc_b += sb * w
                    acc_w += w
            if acc_w > 0.0:
                work[idx] = (
                    int(round(acc_r / acc_w)),
                    int(round(acc_g / acc_w)),
                    int(round(acc_b / acc_w)),
                )
            else:
                work[idx] = zone_target

    # Neutralize warm pink skin JPEG fringe along top collar V-neck pixels
    for y in range(445, 474):
        for x in range(388, 476):
            idx = y * W + x
            if not bodice_mask[idx]:
                continue
            r, g, b = work[idx]
            if r > 175 and r - b > 3 and abs(x - 432) < 42:
                avg = int(round((r + g + b) / 3.0))
                work[idx] = (min(255, avg), min(255, avg), min(255, avg + 6))

    out = [(0, 0, 0, 0)] * (W * H)
    for y in range(445, 725):
        xl = left_edge.get(y, 388 if y < 452 else 354)
        xr = right_edge.get(y, 476 if y < 452 else 510)
        for x in range(282, 583):
            idx = y * W + x
            if not bodice_mask[idx]:
                continue
            r, g, b = work[idx]
            a = 255
            if x == xl or x == xr or y == top_y_limit(x):
                a = 185
            if y > 714:
                a = min(a, int(round(255 * max(0.0, 1.0 - (y - 714) / 11.0))))
            out[idx] = (r, g, b, a)

    res = Image.new("RGBA", (W, H))
    res.putdata(out)
    return res


def import_whale_plushie():
    """Copy the user-selected transparent prop without repainting its pixels."""
    source = os.path.join(RAW_DIR, "dolphin_prop_blue_maid.png")
    image = Image.open(source)
    if image.mode != "RGBA" or image.size != (240, 151):
        raise ValueError("Expected the user-selected 240x151 RGBA prop")
    shutil.copyfile(source, os.path.join(OUT_PARTS_DIR, "whale_plushie.png"))
    width = 196
    height = round(width * image.height / image.width)
    bounds = {"x": 594, "y": 160, "w": width, "h": height}
    preview = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    preview.alpha_composite(image.resize((width, height), Image.Resampling.LANCZOS), (bounds["x"], bounds["y"]))
    return preview, {"src": "./model/parts/whale_plushie.png", "bounds": bounds}


def extract_facial_features(master: Image.Image, face_base: Image.Image):
    """Extract crisp 7-layer eyes (strictly bounded between upper & lower lashes so zero
    rectangular skin bleed occurs!), brows, nose, and closed smile from master_front.jpg."""
    m_px = list(master.getdata())
    fb_px = list(face_base.getdata())

    def skin_at(x, y):
        return fb_px[y * W + x]

    def empty():
        return Image.new("RGBA", (W, H), (0, 0, 0, 0))

    # 1. Nose (x=426..438, y=354..374)
    nose_img = empty()
    n_px = [(0, 0, 0, 0)] * (W * H)
    for y in range(354, 375):
        for x in range(425, 439):
            idx = y * W + x
            r, g, b = m_px[idx]
            sr, sg, sb = skin_at(x, y)
            diff = abs(r - sr) + abs(g - sg) + abs(b - sb)
            if diff > 14:
                n_px[idx] = (r, g, b, min(255, int(round((diff - 10) * 6.0))))
    nose_img.putdata(n_px)

    # 2. Closed smile mouth (x=412..452, y=384..402)
    mouth_closed = empty()
    mc_px = [(0, 0, 0, 0)] * (W * H)
    for y in range(384, 403):
        for x in range(412, 453):
            idx = y * W + x
            r, g, b = m_px[idx]
            sr, sg, sb = skin_at(x, y)
            diff = abs(r - sr) + abs(g - sg) + abs(b - sb)
            if diff > 18 and (sr - r > 8 or sg - g > 10):
                mc_px[idx] = (r, g, b, min(255, int(round((diff - 14) * 5.2))))
    mouth_closed.putdata(mc_px)

    # 3. Eye decomposition strictly confined inside the real eyelid opening
    def extract_eye(x_min, x_max, y_min, y_max):
        sum_x = sum_y = cnt = 0
        ix_min, ix_max, iy_min, iy_max = W, 0, H, 0
        for y in range(y_min + 12, y_max):
            for x in range(x_min + 8, x_max - 8):
                r, g, b = m_px[y * W + x]
                if b - r > 35 and b > 100:
                    sum_x += x
                    sum_y += y
                    cnt += 1
                    ix_min = min(ix_min, x)
                    ix_max = max(ix_max, x)
                    iy_min = min(iy_min, y)
                    iy_max = max(iy_max, y)
        cx = sum_x / cnt if cnt else (x_min + x_max) / 2
        cy = sum_y / cnt if cnt else (y_min + y_max) / 2
        rx = max(14.0, (ix_max - ix_min) * 0.52)
        ry = max(15.0, (iy_max - iy_min) * 0.54)

        sclera = empty()
        iris = empty()
        hl_main = empty()
        hl_sub = empty()
        lash_up = empty()
        lash_lo = empty()
        crease = empty()

        sc_d = [(0, 0, 0, 0)] * (W * H)
        ir_d = [(0, 0, 0, 0)] * (W * H)
        hm_d = [(0, 0, 0, 0)] * (W * H)
        hs_d = [(0, 0, 0, 0)] * (W * H)
        lu_d = [(0, 0, 0, 0)] * (W * H)
        ll_d = [(0, 0, 0, 0)] * (W * H)
        cr_d = [(0, 0, 0, 0)] * (W * H)

        # Find column-wise upper lash boundary and lower eye boundary!
        # Only dark lashes (lum < 155, blue_chroma < 28) define the upper arch.
        lash_top_y = [9999] * W
        lash_bot_y = [-1] * W
        eye_bot_y = [-1] * W

        for x in range(x_min, x_max + 1):
            for y in range(y_min + 6, y_max + 1):
                r, g, b = m_px[y * W + x]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                blue_chroma = b - r
                # Upper lash band sits around cy - ry*1.15 .. cy - ry*0.25
                if y < cy - ry * 0.12 and lum < 165 and blue_chroma < 28:
                    lash_top_y[x] = min(lash_top_y[x], y)
                    lash_bot_y[x] = max(lash_bot_y[x], y)
                # Lower eye edge (iris bottom or lower lash line)
                if y >= cy and ((blue_chroma > 28 and b > 120) or (lum < 195 and blue_chroma < 24) or (b >= 235 and lum >= 236 and abs(x - cx) < rx * 1.48)):
                    # Check it's not skin blush below eye (blush has r > b + 15)
                    if r - b < 12:
                        eye_bot_y[x] = max(eye_bot_y[x], y)

        # Extract crease, upper lashes, lower lashes
        for y in range(y_min, y_max + 1):
            for x in range(x_min, x_max + 1):
                idx = y * W + x
                r, g, b = m_px[idx]
                sr, sg, sb = skin_at(x, y)
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                diff = abs(r - sr) + abs(g - sg) + abs(b - sb)
                blue_chroma = b - r

                # Skip blue bangs tip above top corner
                if y < cy - ry * 0.78 and blue_chroma > 30 and lum < 200:
                    continue

                # Double eyelid crease strictly above lash_top_y
                if y <= cy - ry * 0.96 and (lash_top_y[x] == 9999 or y < lash_top_y[x] - 2):
                    if diff > 16 and lum < 236 and r >= b - 6:
                        cr_d[idx] = (r, g, b, min(255, int(round((diff - 12) * 5.2))))
                    continue

                # Upper eyelashes (dark pixels around upper lash arch)
                if y < cy + ry * 0.18 and lum < 178 and blue_chroma < 30 and diff > 26:
                    a = min(255, int(round(max(85, (215 - lum) * 2.4))))
                    lu_d[idx] = (r, g, b, a)
                    continue

                # Lower eyelashes (warm umber/dark line along bottom eye contour; detect by skin diff!)
                if y >= cy + ry * 0.68 and y <= cy + ry * 1.12 and abs(x - cx) < rx * 1.50 and blue_chroma < 18:
                    if (sr - r > 18 or sg - g > 20) and lum < 236:
                        a = min(255, int(round(max(85, diff * 2.1))))
                        ll_d[idx] = (r, g, b, a)
                        continue

        # Build crisp sclera & iris strictly inside (lash_bot_y[x] .. eye_bot_y[x])!
        for x in range(x_min + 2, x_max - 1):
            if lash_bot_y[x] < 0 or eye_bot_y[x] <= lash_bot_y[x]:
                continue
            top_y = lash_bot_y[x] - 1
            bot_y = min(int(round(cy + ry * 0.96)), eye_bot_y[x])
            if bot_y - top_y < 5:
                continue
            # Also skip far-outer eyelash wing tips where no interior white/iris exists
            if abs(x - cx) > rx * 1.38:
                continue
            span = max(1, bot_y - top_y)
            for y in range(top_y, bot_y + 1):
                idx = y * W + x
                r, g, b = m_px[idx]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                t = (y - top_y) / span
                shadow = max(0.0, 1.0 - t / 0.36)
                sc_d[idx] = (
                    int(round(253 - shadow * 26)),
                    int(round(253 - shadow * 20)),
                    int(round(255 - shadow * 8)),
                    215 if (y == top_y or y == bot_y) else 255,
                )

                # Iris + highlights strictly inside iris ellipse AND inside eye opening!
                d_iris = math.hypot((x - cx) / rx, (y - cy) / ry)
                if d_iris <= 1.04 and y >= top_y:
                    edge_fade = 1.0 if d_iris < 0.90 else max(0.0, (1.04 - d_iris) / 0.14)
                    sat = max(r, g, b) - min(r, g, b)
                    is_main_hl = d_iris < 0.85 and lum > 224 and sat < 55 and y < cy + ry * 0.45
                    is_sub_hl = d_iris < 0.85 and y >= cy + ry * 0.18 and b > 218 and g > 185 and r > 130
                    if is_main_hl:
                        hm_d[idx] = (r, g, b, int(round(255 * edge_fade)))
                        t_y = max(0.0, min(1.0, (y - (cy - ry)) / (2 * ry)))
                        ir_d[idx] = (
                            int(round(45 + t_y * 55)),
                            int(round(88 + t_y * 95)),
                            int(round(178 + t_y * 65)),
                            int(round(255 * edge_fade)),
                        )
                    elif is_sub_hl:
                        hs_d[idx] = (r, g, b, int(round(220 * edge_fade)))
                        ir_d[idx] = (
                            int(round(r * 0.68 + 65 * 0.32)),
                            int(round(g * 0.75 + 145 * 0.25)),
                            int(round(b * 0.90 + 235 * 0.10)),
                            int(round(255 * edge_fade)),
                        )
                    else:
                        ir_d[idx] = (r, g, b, int(round(255 * edge_fade)))

        # Draw a subtle warm-umber lower lash curve hugging the bottom eye contour cleanly
        lash_lo.putdata(ll_d)
        S = 4
        lo_hi = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lo_hi)
        ly = cy + ry * 0.74
        p0 = ((cx - rx * 0.85) * S, (ly - 2.2) * S)
        p1 = (cx * S, (ly + 1.2) * S)
        p2 = ((cx + rx * 0.85) * S, (ly - 2.2) * S)
        pts = []
        for i in range(31):
            t = i / 30.0
            px_l = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
            py_l = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
            pts.append((px_l, py_l))
        ld.line(pts, fill=(118, 72, 68, 165), width=int(1.2 * S), joint="curve")
        lash_lo = Image.alpha_composite(lash_lo, lo_hi.resize((W, H), Image.Resampling.LANCZOS))

        sclera.putdata(sc_d)
        iris.putdata(ir_d)
        hl_main.putdata(hm_d)
        hl_sub.putdata(hs_d)
        lash_up.putdata(lu_d)
        crease.putdata(cr_d)
        return {
            "sclera": sclera,
            "iris": iris,
            "hl_main": hl_main,
            "hl_sub": hl_sub,
            "lash_up": lash_up,
            "lash_lo": lash_lo,
            "crease": crease,
            "center": [cx / W, cy / H],
            "cx": cx,
            "cy": cy,
            "rx": rx,
            "ry": ry,
        }

    eye_r = extract_eye(342, 415, 304, 362)
    eye_l = extract_eye(450, 524, 304, 362)

    def render_brow(pts_x, pts_y):
        S = 4
        hi = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
        d = ImageDraw.Draw(hi)
        steps = 40
        poly = []
        p0, p1, p2 = (pts_x[0] * S, pts_y[0] * S), (pts_x[1] * S, pts_y[1] * S), (pts_x[2] * S, pts_y[2] * S)
        for i in range(steps + 1):
            t = i / steps
            bx = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
            by = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
            poly.append((bx, by))
        for i in range(len(poly) - 1):
            t = i / (len(poly) - 1)
            thick = (2.6 - 0.8 * abs(t - 0.45)) * S
            d.line([poly[i], poly[i + 1]], fill=(68, 88, 148, 240), width=int(round(thick)))
        return hi.resize((W, H), Image.Resampling.LANCZOS)

    brow_r = render_brow([362, 384, 408], [298, 287, 294])
    brow_l = render_brow([456, 480, 502], [294, 287, 298])

    return {
        "nose": nose_img,
        "mouth_closed": mouth_closed,
        "eye_r": eye_r,
        "eye_l": eye_l,
        "brow_r": brow_r,
        "brow_l": brow_l,
    }


def render_expression_variants(eye_r, eye_l, mouth_cx: float, mouth_cy: float):
    S = 4

    def make_ss():
        return Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))

    def finish(img):
        return img.resize((W, H), Image.Resampling.LANCZOS)

    def render_closed_eye(cx, cy, is_left_char: bool):
        hi = make_ss()
        d = ImageDraw.Draw(hi)
        sign = 1 if is_left_char else -1
        p0 = ((cx - 25 * sign) * S, (cy + 4) * S)
        p1 = (cx * S, (cy - 10) * S)
        p2 = ((cx + 27 * sign) * S, (cy + 3) * S)
        pts = []
        for i in range(41):
            t = i / 40.0
            x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t ** 2 * p2[0]
            y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t ** 2 * p2[1]
            pts.append((x, y))
        for i in range(len(pts) - 1):
            t = i / (len(pts) - 1)
            w_px = (3.4 + 2.1 * math.sin(t * math.pi)) * S
            d.line([pts[i], pts[i + 1]], fill=(54, 42, 54, 255), width=int(round(w_px)))
        ex, ey = pts[-1]
        d.line([(ex - 3 * sign * S, ey - 1 * S), (ex + 5 * sign * S, ey - 5 * S)], fill=(54, 42, 54, 255), width=int(2.6 * S))
        return finish(hi)

    eye_r_closed = render_closed_eye(eye_r["cx"], eye_r["cy"], False)
    eye_l_closed = render_closed_eye(eye_l["cx"], eye_l["cy"], True)

    def render_starry(cx, cy):
        hi = make_ss()
        scx, scy = cx * S, (cy + 1) * S
        r_out = 7.8 * S
        r_in = 2.3 * S
        star_pts = []
        for k in range(8):
            ang = k * math.pi / 4.0
            rad = r_out if k % 2 == 0 else r_in
            star_pts.append((scx + math.cos(ang) * rad, scy + math.sin(ang) * rad))
        glow = make_ss()
        gd = ImageDraw.Draw(glow)
        gd.ellipse([scx - 8.5 * S, scy - 8.5 * S, scx + 8.5 * S, scy + 8.5 * S], fill=(95, 225, 255, 195))
        glow = glow.filter(ImageFilter.GaussianBlur(radius=2.2 * S))
        hi = Image.alpha_composite(hi, glow)
        d = ImageDraw.Draw(hi)
        d.polygon(star_pts, fill=(244, 253, 255, 255), outline=(125, 228, 255, 255))
        for dx, dy, sr in ((-6.8, -6.2, 1.8), (6.5, 5.5, 1.5)):
            px, py = scx + dx * S, scy + dy * S
            d.ellipse([px - sr * S, py - sr * S, px + sr * S, py + sr * S], fill=(255, 255, 255, 240))
        return finish(hi)

    eye_r_starry = render_starry(eye_r["cx"], eye_r["cy"])
    eye_l_starry = render_starry(eye_l["cx"], eye_l["cy"])

    mx, my = mouth_cx * S, mouth_cy * S
    mw, mh = 15.0 * S, 11.0 * S

    cavity = make_ss()
    cd = ImageDraw.Draw(cavity)
    mouth_poly = [
        (mx - mw, my - mh * 0.45),
        (mx - mw * 0.5, my - mh * 0.62),
        (mx, my - mh * 0.56),
        (mx + mw * 0.5, my - mh * 0.62),
        (mx + mw, my - mh * 0.45),
        (mx + mw * 0.85, my + mh * 0.45),
        (mx + mw * 0.42, my + mh * 0.92),
        (mx, my + mh * 1.02),
        (mx - mw * 0.42, my + mh * 0.92),
        (mx - mw * 0.85, my + mh * 0.45),
    ]
    cd.polygon(mouth_poly, fill=(142, 54, 72, 255))

    teeth = make_ss()
    td = ImageDraw.Draw(teeth)
    td.rounded_rectangle(
        [mx - mw * 0.82, my - mh * 0.68, mx + mw * 0.82, my - mh * 0.14],
        radius=3 * S,
        fill=(255, 252, 254, 255),
    )

    tongue = make_ss()
    tgd = ImageDraw.Draw(tongue)
    tgd.ellipse(
        [mx - mw * 0.72, my + mh * 0.05, mx + mw * 0.72, my + mh * 1.25],
        fill=(242, 134, 152, 255),
    )

    lip_open = make_ss()
    ld = ImageDraw.Draw(lip_open)
    ld.line(mouth_poly + [mouth_poly[0]], fill=(88, 52, 62, 255), width=int(2.1 * S), joint="curve")

    pout = make_ss()
    pd = ImageDraw.Draw(pout)
    pw, ph = 8.0 * S, 8.6 * S
    pd.ellipse([mx - pw, my - ph * 0.5, mx + pw, my + ph * 1.05], fill=(156, 62, 82, 255), outline=(88, 52, 62, 255), width=int(2.0 * S))
    pd.ellipse([mx - pw * 0.55, my + ph * 0.25, mx + pw * 0.55, my + ph * 0.92], fill=(238, 128, 146, 255))

    return {
        "eye_r_closed": eye_r_closed,
        "eye_l_closed": eye_l_closed,
        "eye_r_starry": eye_r_starry,
        "eye_l_starry": eye_l_starry,
        "mouth_cavity": finish(cavity),
        "mouth_teeth": finish(teeth),
        "mouth_tongue": finish(tongue),
        "mouth_lip_open": finish(lip_open),
        "mouth_pout": finish(pout),
    }


def build_neck_shadow(body_inner: Image.Image) -> Image.Image:
    px = list(body_inner.getdata())
    out = [(0, 0, 0, 0)] * (W * H)
    ncx, ncy, nrx, nry = 432.0, 444.0, 34.0, 22.0
    for y in range(420, 472):
        for x in range(394, 471):
            idx = y * W + x
            r, _, _, a = px[idx]
            if a < 120 or r < 150:
                continue
            d = math.hypot((x - ncx) / nrx, (y - ncy) / nry)
            if d < 1.0:
                falloff = (1.0 - d) ** 1.5
                out[idx] = (125, 86, 118, int(round(falloff * 124)))
    res = Image.new("RGBA", (W, H))
    res.putdata(out)
    return res


def main():
    clear_parts_dir()

    master = load_rgb("master_front.jpg")
    uploaded = load_rgb("original_uploaded.png")

    master.save(os.path.join(OUT_MODEL_DIR, "master_front.png"))

    print("Removing matte (with enclosed-hole cleanup for looping hair/arms)...")
    back_hair = matte_remove_grey_bfs(load_rgb("back_hair.jpg"), tol=28, chroma_tol=34, remove_enclosed_holes=True, hole_tol=26)
    arms_sleeves = matte_remove_grey_bfs(load_rgb("arms_sleeves.jpg"), tol=26, chroma_tol=32, remove_enclosed_holes=True, hole_tol=24)
    body_inner = matte_remove_grey_bfs(load_rgb("body_inner_v1.jpg"))
    skirt_pleated = matte_remove_grey_bfs(load_rgb("skirt_pleated.jpg"))
    maid_headdress = matte_remove_grey_bfs(load_rgb("maid_headdress.jpg"))
    whale_ears = matte_remove_grey_bfs(load_rgb("whale_ears.jpg"))
    face_base_raw = matte_remove_grey_bfs(load_rgb("face_base.jpg"))
    # 1) Trim temple dome slightly so forehead never peeks out past hair_bangs
    # 2) Trim neck & collarbones strictly below the dark jaw/chin outline so face_base is
    #    head-only (body_inner owns the neck for seamless Body->Neck->Head FK!)
    fb_px_list = list(face_base_raw.getdata())
    for y in range(180, 315):
        t = max(0.0, min(1.0, (315 - y) / 100.0))
        half_keep = int(round(108 - 52 * (t ** 1.4)))
        for x in range(W):
            if abs(x - MID_X) > half_keep:
                fb_px_list[y * W + x] = (0, 0, 0, 0)
            elif abs(x - MID_X) > half_keep - 4:
                idx = y * W + x
                r, g, b, a = fb_px_list[idx]
                if a > 0:
                    fade = max(0.0, (half_keep - abs(x - MID_X)) / 4.0)
                    fb_px_list[idx] = (r, g, b, int(round(a * fade)))
    for x in range(320, 545):
        # Scan down from y=375; the FIRST dark jawline/chin lineart pixel (lum < 165)
        # marks the exact bottom of the head — everything below it is neck!
        jaw_end_y = 436
        for y in range(380, 442):
            r, g, b, a = fb_px_list[y * W + x]
            if a == 0:
                jaw_end_y = y - 1
                break
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            if lum < 168:
                # Include 1px anti-aliased bottom of the dark chin lineart, then stop!
                jaw_end_y = y + 1
                break
        for y in range(jaw_end_y + 1, H):
            fb_px_list[y * W + x] = (0, 0, 0, 0)
    face_base = Image.new("RGBA", (W, H))
    face_base.putdata(fb_px_list)
    hair_sides = matte_remove_grey_bfs(load_rgb("hair_sides.jpg"), tol=26, chroma_tol=32, remove_enclosed_holes=True, hole_tol=24)
    bangs_ahoge = matte_remove_grey_bfs(load_rgb("hair_bangs_ahoge.jpg"), tol=26, chroma_tol=32, remove_enclosed_holes=True, hole_tol=24)

    arm_r = filter_rgba(arms_sleeves, lambda x, y, *_: x < MID_X)
    arm_l = filter_rgba(arms_sleeves, lambda x, y, *_: x >= MID_X)
    whale_ear_r = filter_rgba(whale_ears, lambda x, y, *_: x < MID_X)
    whale_ear_l = filter_rgba(whale_ears, lambda x, y, *_: x >= MID_X)
    hair_side_r = filter_rgba(hair_sides, lambda x, y, *_: x < MID_X)
    hair_side_l = filter_rgba(hair_sides, lambda x, y, *_: x >= MID_X)

    ahoge = filter_rgba(
        bangs_ahoge,
        lambda x, y, r, g, b, a: (
            (r, g, b, int(round(a * (1.0 - max(0.0, (y - 151) / 4.5)))))
            if y <= 155 and 312 <= x <= 465 and not (y >= 151 and abs(x - 430) > 6)
            else False
        ),
    )
    hair_bangs = filter_rgba(bangs_ahoge, lambda x, y, *_: y >= 152)

    print("Extracting repaired maid_bodice, whale_plushie, and clean 7-layer eyes...")
    maid_bodice = extract_bodice(master, arms_sleeves)
    whale_plushie, plushie_meta = import_whale_plushie()
    neck_shadow = build_neck_shadow(body_inner)

    face_feats = extract_facial_features(master, load_rgb("face_base.jpg"))
    mc_box = find_bbox(face_feats["mouth_closed"], 10)
    mouth_cx = mc_box["x"] + mc_box["w"] / 2.0
    mouth_cy = mc_box["y"] + mc_box["h"] / 2.0
    exprs = render_expression_variants(face_feats["eye_r"], face_feats["eye_l"], mouth_cx, mouth_cy)

    saved = {
        "back_hair": crop_and_save(back_hair, "back_hair", 12),
        "arm_R": crop_and_save(arm_r, "arm_R", 10),
        "arm_L": crop_and_save(arm_l, "arm_L", 10),
        "body_inner": crop_and_save(body_inner, "body_inner", 8),
        "neck_shadow": crop_and_save(neck_shadow, "neck_shadow", 6),
        "maid_bodice": crop_and_save(maid_bodice, "maid_bodice", 10),
        "skirt_pleated": crop_and_save(skirt_pleated, "skirt_pleated", 10),
        "maid_headdress": crop_and_save(maid_headdress, "maid_headdress", 10),
        "whale_ear_R": crop_and_save(whale_ear_r, "whale_ear_R", 10),
        "whale_ear_L": crop_and_save(whale_ear_l, "whale_ear_L", 10),
        "face_base": crop_and_save(face_base, "face_base", 10),
        "nose": crop_and_save(face_feats["nose"], "nose", 4),
        "eye_R_sclera": crop_and_save(face_feats["eye_r"]["sclera"], "eye_R_sclera", 6),
        "eye_L_sclera": crop_and_save(face_feats["eye_l"]["sclera"], "eye_L_sclera", 6),
        "eye_R_iris": crop_and_save(face_feats["eye_r"]["iris"], "eye_R_iris", 6),
        "eye_L_iris": crop_and_save(face_feats["eye_l"]["iris"], "eye_L_iris", 6),
        "eye_R_highlight_sub": crop_and_save(face_feats["eye_r"]["hl_sub"], "eye_R_highlight_sub", 4),
        "eye_L_highlight_sub": crop_and_save(face_feats["eye_l"]["hl_sub"], "eye_L_highlight_sub", 4),
        "eye_R_highlight_main": crop_and_save(face_feats["eye_r"]["hl_main"], "eye_R_highlight_main", 4),
        "eye_L_highlight_main": crop_and_save(face_feats["eye_l"]["hl_main"], "eye_L_highlight_main", 4),
        "eye_R_starry": crop_and_save(exprs["eye_r_starry"], "eye_R_starry", 6),
        "eye_L_starry": crop_and_save(exprs["eye_l_starry"], "eye_L_starry", 6),
        "eye_R_lashes_lower": crop_and_save(face_feats["eye_r"]["lash_lo"], "eye_R_lashes_lower", 4),
        "eye_L_lashes_lower": crop_and_save(face_feats["eye_l"]["lash_lo"], "eye_L_lashes_lower", 4),
        "eye_R_lashes_upper": crop_and_save(face_feats["eye_r"]["lash_up"], "eye_R_lashes_upper", 6),
        "eye_L_lashes_upper": crop_and_save(face_feats["eye_l"]["lash_up"], "eye_L_lashes_upper", 6),
        "eye_R_crease": crop_and_save(face_feats["eye_r"]["crease"], "eye_R_crease", 4),
        "eye_L_crease": crop_and_save(face_feats["eye_l"]["crease"], "eye_L_crease", 4),
        "eye_R_closed": crop_and_save(exprs["eye_r_closed"], "eye_R_closed", 6),
        "eye_L_closed": crop_and_save(exprs["eye_l_closed"], "eye_L_closed", 6),
        "mouth_cavity": crop_and_save(exprs["mouth_cavity"], "mouth_cavity", 6),
        "mouth_tongue": crop_and_save(exprs["mouth_tongue"], "mouth_tongue", 6),
        "mouth_teeth": crop_and_save(exprs["mouth_teeth"], "mouth_teeth", 4),
        "mouth_lip_open": crop_and_save(exprs["mouth_lip_open"], "mouth_lip_open", 6),
        "mouth_pout": crop_and_save(exprs["mouth_pout"], "mouth_pout", 6),
        "mouth_closed": crop_and_save(face_feats["mouth_closed"], "mouth_closed", 6),
        "brow_R": crop_and_save(face_feats["brow_r"], "brow_R", 6),
        "brow_L": crop_and_save(face_feats["brow_l"], "brow_L", 6),
        "hair_side_R": crop_and_save(hair_side_r, "hair_side_R", 10),
        "hair_side_L": crop_and_save(hair_side_l, "hair_side_L", 10),
        "hair_bangs": crop_and_save(hair_bangs, "hair_bangs", 10),
        "ahoge": crop_and_save(ahoge, "ahoge", 8),
        "whale_plushie": plushie_meta,
    }

    head_pivot = [0.5, 434.0 / H]
    neck_pivot = [0.5, 468.0 / H]
    eye_r_center = face_feats["eye_r"]["center"]
    eye_l_center = face_feats["eye_l"]["center"]
    mouth_center = [mouth_cx / W, mouth_cy / H]

    parts_def = [
        {"id": "back_hair", "name": "Back Hair (3-Step)", "nameZh": "后发（三段摆锤）", "group": "hair", "zIndex": 0, "pivot": [0.5, 220 / H], "meshCols": 16, "meshRows": 14, **saved["back_hair"]},
        {"id": "arm_R", "name": "Right Arm & Puff Sleeve", "nameZh": "右臂与女仆蓬蓬袖", "group": "body", "zIndex": 1, "pivot": [310 / W, 505 / H], "meshCols": 10, "meshRows": 14, **saved["arm_R"]},
        {"id": "arm_L", "name": "Left Arm & Puff Sleeve", "nameZh": "左臂与女仆蓬蓬袖", "group": "body", "zIndex": 2, "pivot": [554 / W, 505 / H], "meshCols": 10, "meshRows": 14, **saved["arm_L"]},
        {"id": "body_inner", "name": "Inner Blouse & Neck", "nameZh": "内搭衬衣与颈部躯干", "group": "body", "zIndex": 3, "pivot": neck_pivot, "meshCols": 16, "meshRows": 36, **saved["body_inner"]},
        {"id": "neck_shadow", "name": "Dynamic Chin Shadow", "nameZh": "动态下颌颈影", "group": "body", "zIndex": 4, "pivot": [0.5, 444 / H], "meshCols": 6, "meshRows": 4, "clipBy": "body_inner", **saved["neck_shadow"]},
        {"id": "maid_bodice", "name": "Navy Maid Bodice & Bow", "nameZh": "深蓝女仆衣身与宝石领结", "group": "body", "zIndex": 5, "pivot": [0.5, 515 / H], "meshCols": 14, "meshRows": 12, **saved["maid_bodice"]},
        {"id": "skirt_pleated", "name": "Maid Skirt & Ruffled Apron", "nameZh": "百褶裙与白色荷叶围裙", "group": "body", "zIndex": 6, "pivot": [0.5, 712 / H], "meshCols": 16, "meshRows": 14, **saved["skirt_pleated"]},
        {"id": "maid_headdress", "name": "Maid Lace Headdress", "nameZh": "女仆蕾丝发箍（独立物理）", "group": "accessory", "zIndex": 7, "pivot": [0.5, 190 / H], "meshCols": 12, "meshRows": 6, **saved["maid_headdress"]},
        {"id": "whale_ear_R", "name": "Right Whale Ear & Bow", "nameZh": "右鲸鱼垂耳与蝴蝶结（独立物理）", "group": "accessory", "zIndex": 8, "pivot": [314 / W, 270 / H], "meshCols": 8, "meshRows": 8, **saved["whale_ear_R"]},
        {"id": "whale_ear_L", "name": "Left Whale Ear & Bow", "nameZh": "左鲸鱼垂耳与蝴蝶结（独立物理）", "group": "accessory", "zIndex": 9, "pivot": [550 / W, 270 / H], "meshCols": 8, "meshRows": 8, **saved["whale_ear_L"]},
        {"id": "face_base", "name": "Earless Face Base", "nameZh": "无耳脸部底模（四阶贝塞尔）", "group": "head", "zIndex": 10, "pivot": head_pivot, "meshCols": 14, "meshRows": 14, **saved["face_base"]},
        {"id": "nose", "name": "Nose (+2.5D Parallax)", "nameZh": "鼻尖（高景深视差）", "group": "face", "zIndex": 11, "pivot": [432 / W, 365 / H], "meshCols": 2, "meshRows": 2, **saved["nose"]},
        {"id": "eye_R_sclera", "name": "Right Sclera (Mask)", "nameZh": "右眼眼白（蒙版）", "group": "face", "zIndex": 12, "pivot": eye_r_center, "meshCols": 8, "meshRows": 4, **saved["eye_R_sclera"]},
        {"id": "eye_L_sclera", "name": "Left Sclera (Mask)", "nameZh": "左眼眼白（蒙版）", "group": "face", "zIndex": 13, "pivot": eye_l_center, "meshCols": 8, "meshRows": 4, **saved["eye_L_sclera"]},
        {"id": "eye_R_iris", "name": "Right Iris (Jelly)", "nameZh": "右眼虹膜（果冻物理）", "group": "face", "zIndex": 14, "pivot": eye_r_center, "meshCols": 6, "meshRows": 6, "clipBy": "eye_R_sclera", **saved["eye_R_iris"]},
        {"id": "eye_L_iris", "name": "Left Iris (Jelly)", "nameZh": "左眼虹膜（果冻物理）", "group": "face", "zIndex": 15, "pivot": eye_l_center, "meshCols": 6, "meshRows": 6, "clipBy": "eye_L_sclera", **saved["eye_L_iris"]},
        {"id": "eye_R_highlight_sub", "name": "Right Sub-Sparkle", "nameZh": "右眼青光次高光", "group": "face", "zIndex": 16, "pivot": eye_r_center, "meshCols": 4, "meshRows": 4, "clipBy": "eye_R_sclera", **saved["eye_R_highlight_sub"]},
        {"id": "eye_L_highlight_sub", "name": "Left Sub-Sparkle", "nameZh": "左眼青光次高光", "group": "face", "zIndex": 17, "pivot": eye_l_center, "meshCols": 4, "meshRows": 4, "clipBy": "eye_L_sclera", **saved["eye_L_highlight_sub"]},
        {"id": "eye_R_highlight_main", "name": "Right Jelly Highlight", "nameZh": "右眼果冻主高光", "group": "face", "zIndex": 18, "pivot": eye_r_center, "meshCols": 4, "meshRows": 4, "clipBy": "eye_R_sclera", **saved["eye_R_highlight_main"]},
        {"id": "eye_L_highlight_main", "name": "Left Jelly Highlight", "nameZh": "左眼果冻主高光", "group": "face", "zIndex": 19, "pivot": eye_l_center, "meshCols": 4, "meshRows": 4, "clipBy": "eye_L_sclera", **saved["eye_L_highlight_main"]},
        {"id": "eye_R_starry", "name": "Right Starry Sparkle", "nameZh": "右眼星星眼星芒", "group": "face", "zIndex": 20, "pivot": eye_r_center, "meshCols": 4, "meshRows": 4, "clipBy": "eye_R_sclera", **saved["eye_R_starry"]},
        {"id": "eye_L_starry", "name": "Left Starry Sparkle", "nameZh": "左眼星星眼星芒", "group": "face", "zIndex": 21, "pivot": eye_l_center, "meshCols": 4, "meshRows": 4, "clipBy": "eye_L_sclera", **saved["eye_L_starry"]},
        {"id": "eye_R_lashes_lower", "name": "Right Lower Lash", "nameZh": "右眼下睫毛", "group": "face", "zIndex": 22, "pivot": eye_r_center, "meshCols": 6, "meshRows": 2, **saved["eye_R_lashes_lower"]},
        {"id": "eye_L_lashes_lower", "name": "Left Lower Lash", "nameZh": "左眼下睫毛", "group": "face", "zIndex": 23, "pivot": eye_l_center, "meshCols": 6, "meshRows": 2, **saved["eye_L_lashes_lower"]},
        {"id": "eye_R_lashes_upper", "name": "Right Upper Lash", "nameZh": "右眼上睫毛（路径变形）", "group": "face", "zIndex": 24, "pivot": eye_r_center, "meshCols": 8, "meshRows": 4, **saved["eye_R_lashes_upper"]},
        {"id": "eye_L_lashes_upper", "name": "Left Upper Lash", "nameZh": "左眼上睫毛（路径变形）", "group": "face", "zIndex": 25, "pivot": eye_l_center, "meshCols": 8, "meshRows": 4, **saved["eye_L_lashes_upper"]},
        {"id": "eye_R_crease", "name": "Right Double Eyelid", "nameZh": "右眼双眼皮褶皱", "group": "face", "zIndex": 26, "pivot": eye_r_center, "meshCols": 6, "meshRows": 2, **saved["eye_R_crease"]},
        {"id": "eye_L_crease", "name": "Left Double Eyelid", "nameZh": "左眼双眼皮褶皱", "group": "face", "zIndex": 27, "pivot": eye_l_center, "meshCols": 6, "meshRows": 2, **saved["eye_L_crease"]},
        {"id": "eye_R_closed", "name": "Right Closed Smile", "nameZh": "右眼微笑闭眼", "group": "face", "zIndex": 28, "pivot": eye_r_center, "meshCols": 8, "meshRows": 4, **saved["eye_R_closed"]},
        {"id": "eye_L_closed", "name": "Left Closed Smile", "nameZh": "左眼微笑闭眼", "group": "face", "zIndex": 29, "pivot": eye_l_center, "meshCols": 8, "meshRows": 4, **saved["eye_L_closed"]},
        {"id": "mouth_cavity", "name": "Mouth Cavity (Mask)", "nameZh": "口腔内壁（蒙版）", "group": "face", "zIndex": 30, "pivot": mouth_center, "meshCols": 8, "meshRows": 6, **saved["mouth_cavity"]},
        {"id": "mouth_tongue", "name": "Mouth Tongue", "nameZh": "舌头（蒙版裁剪）", "group": "face", "zIndex": 31, "pivot": mouth_center, "meshCols": 6, "meshRows": 4, "clipBy": "mouth_cavity", **saved["mouth_tongue"]},
        {"id": "mouth_teeth", "name": "Upper Teeth", "nameZh": "上排牙齿（蒙版裁剪）", "group": "face", "zIndex": 32, "pivot": mouth_center, "meshCols": 6, "meshRows": 2, "clipBy": "mouth_cavity", **saved["mouth_teeth"]},
        {"id": "mouth_lip_open", "name": "Open Lip Outline", "nameZh": "张口唇线（A/I/E）", "group": "face", "zIndex": 33, "pivot": mouth_center, "meshCols": 8, "meshRows": 6, **saved["mouth_lip_open"]},
        {"id": "mouth_pout", "name": "Rounded Pout O/U", "nameZh": "嘟嘴圆唇（O/U 专用）", "group": "face", "zIndex": 34, "pivot": mouth_center, "meshCols": 6, "meshRows": 6, **saved["mouth_pout"]},
        {"id": "mouth_closed", "name": "Closed Lip Line", "nameZh": "闭口微笑唇线", "group": "face", "zIndex": 35, "pivot": mouth_center, "meshCols": 8, "meshRows": 4, **saved["mouth_closed"]},
        {"id": "brow_R", "name": "Right Eyebrow (Path)", "nameZh": "右眉毛（三点曲线）", "group": "face", "zIndex": 36, "pivot": [385 / W, 290 / H], "meshCols": 8, "meshRows": 2, **saved["brow_R"]},
        {"id": "brow_L", "name": "Left Eyebrow (Path)", "nameZh": "左眉毛（三点曲线）", "group": "face", "zIndex": 37, "pivot": [479 / W, 290 / H], "meshCols": 8, "meshRows": 2, **saved["brow_L"]},
        {"id": "hair_side_R", "name": "Right Side Hair (3-Step)", "nameZh": "右侧发（独立三段摆）", "group": "hair", "zIndex": 38, "pivot": [336 / W, 200 / H], "meshCols": 10, "meshRows": 14, **saved["hair_side_R"]},
        {"id": "hair_side_L", "name": "Left Side Hair (3-Step)", "nameZh": "左侧发（独立三段摆）", "group": "hair", "zIndex": 39, "pivot": [528 / W, 200 / H], "meshCols": 10, "meshRows": 14, **saved["hair_side_L"]},
        {"id": "hair_bangs", "name": "Center Bangs & Crown", "nameZh": "中刘海与头顶发冠", "group": "hair", "zIndex": 40, "pivot": [0.5, 165 / H], "meshCols": 14, "meshRows": 12, **saved["hair_bangs"]},
        {"id": "ahoge", "name": "Bouncy Ahoge", "nameZh": "独立呆毛（高弹物理）", "group": "hair", "zIndex": 41, "pivot": [430 / W, 152 / H], "meshCols": 6, "meshRows": 6, **saved["ahoge"]},
        {"id": "whale_plushie", "name": "Whale Plushie (Toggleable)", "nameZh": "小鲸鱼玩偶（可开关挂件）", "group": "accessory", "zIndex": 42, "pivot": [692 / W, 221 / H], "meshCols": 12, "meshRows": 10, **saved["whale_plushie"]},
    ]

    manifest_parts = []
    for item in parts_def:
        p = dict(item)
        p.pop("rawBox", None)
        p["visible"] = True
        p["opacity"] = 1
        manifest_parts.append(p)

    manifest = {
        "modelName": "Whale Maid · Live2D Studio Rig",
        "version": "1.0.0-whale-maid",
        "canvasWidth": W,
        "canvasHeight": H,
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": eye_l_center,
        "eyeRCenter": eye_r_center,
        "mouthCenter": mouth_center,
        "parts": manifest_parts,
    }
    with open(os.path.join(OUT_MODEL_DIR, "rig.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Save 3-panel verification composite: [No Plushie Neutral | Plushie ON Neutral | Happy Closed + Pout]
    comp = Image.new("RGBA", (W * 3, H), (22, 28, 46, 255))

    def render_pose(ids, dx=0):
        for pid in ids:
            meta = next(x for x in manifest_parts if x["id"] == pid)
            part_img = Image.open(os.path.join(OUT_PARTS_DIR, f"{pid}.png")).convert("RGBA")
            part_img = part_img.resize((meta["bounds"]["w"], meta["bounds"]["h"]), Image.Resampling.LANCZOS)
            comp.alpha_composite(part_img, (dx + meta["bounds"]["x"], meta["bounds"]["y"]))

    neutral_no_plushie = [
        "back_hair", "arm_R", "arm_L", "body_inner", "neck_shadow", "maid_bodice", "skirt_pleated",
        "maid_headdress", "whale_ear_R", "whale_ear_L", "face_base", "nose",
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_highlight_sub", "eye_L_highlight_sub", "eye_R_highlight_main", "eye_L_highlight_main",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "eye_R_crease", "eye_L_crease", "mouth_closed", "brow_R", "brow_L",
        "hair_side_R", "hair_side_L", "hair_bangs", "ahoge",
    ]
    neutral_with_plushie = neutral_no_plushie + ["whale_plushie"]
    happy_starry_open = [
        "back_hair", "arm_R", "arm_L", "body_inner", "neck_shadow", "maid_bodice", "skirt_pleated",
        "maid_headdress", "whale_ear_R", "whale_ear_L", "face_base", "nose",
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_starry", "eye_L_starry",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "eye_R_crease", "eye_L_crease",
        "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open",
        "brow_R", "brow_L", "hair_side_R", "hair_side_L", "hair_bangs", "ahoge",
    ]

    render_pose(neutral_no_plushie, 0)
    render_pose(neutral_with_plushie, W)
    render_pose(happy_starry_open, W * 2)

    comp.save(os.path.join(SCRATCH_DIR, "verify_all_parts_3pose.png"))

    def save_on_dark(img: Image.Image, box, out_fn):
        c = img.crop(box)
        bg = Image.new("RGBA", c.size, (32, 40, 62, 255))
        bg.alpha_composite(c)
        bg.save(os.path.join(SCRATCH_DIR, out_fn))

    save_on_dark(maid_bodice, (260, 425, 604, 730), "qa_maid_bodice.png")
    save_on_dark(whale_plushie, (570, 140, 820, 310), "qa_whale_plushie.png")
    comp.crop((310, 260, 554, 450)).save(os.path.join(SCRATCH_DIR, "qa_face_neutral.png"))
    comp.crop((W * 2 + 310, 260, W * 2 + 554, 450)).save(os.path.join(SCRATCH_DIR, "qa_face_starry_open.png"))

    print(f"Done! Extracted {len(manifest_parts)} parts to {OUT_PARTS_DIR}")


if __name__ == "__main__":
    main()
