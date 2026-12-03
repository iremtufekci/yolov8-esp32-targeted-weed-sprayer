"""
Akıllı Tarım Projesi — Sıkılaştırılmış Hızlı Veri Seti Üretici (V2+ Tight Boxes)

Özellikler:
1. Orijinal 1.300 görüntünün tamamında OpenCV HSV + ExG Klorofil Maskesi ile
   gevşek/geniş etiket kutularını tam yeşil yaprak sınırına sıfıra sıfır daraltır.
2. Tüm ekranı kaplayan dev kutuları (max(w, h) > 0.68) küçültüp doğal zemine yerleştirir.
3. 360 adet çoklu yabani ot (2-6 ot/kare) sahnesi ve 150 adet boş toprak/taş negatif görüntüsü ekler.
4. Kafa karıştıran sahte crop/weed karışımı veya aşırı döndürme yapmaz (V2'nin %95.9 mAP50 formülünü korur).
5. Colab'e hızlı yüklenmesi için doğrudan Masaüstüne 'SIKILASTIRILMIS_HIZLI_VERI_SETI.zip' olarak kaydeder.
"""

import random
import shutil
import zipfile
from pathlib import Path
import cv2
import numpy as np


def imread_u(path: Path):
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_u(path: Path, img: np.ndarray, quality: int = 78):
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        enc.tofile(str(path))
    return ok


def apply_gentle_clahe(img_bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def compute_leaf_mask(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsv, np.array([24, 30, 25]), np.array([96, 255, 255]))
    b_ch, g_ch, r_ch = cv2.split(img_bgr.astype(np.int16))
    exg = 2 * g_ch - r_ch - b_ch
    mask_exg = np.where((exg >= 14) & (g_ch > r_ch + 3), 255, 0).astype(np.uint8)
    mask = cv2.bitwise_or(mask_hsv, mask_exg)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def tighten_box_to_leaves(mask: np.ndarray, xc: float, yc: float, bw: float, bh: float):
    """Gevşek çizilmiş kutunun içindeki boş toprak kenarlarını OpenCV klorofil maskesiyle kırpar."""
    h, w = mask.shape[:2]
    x1 = max(0, int((xc - bw / 2.0) * w))
    y1 = max(0, int((yc - bh / 2.0) * h))
    x2 = min(w, int((xc + bw / 2.0) * w))
    y2 = min(h, int((yc + bh / 2.0) * h))

    if x2 - x1 < 12 or y2 - y1 < 12:
        return xc, yc, bw, bh

    roi_mask = mask[y1:y2, x1:x2]
    ys, xs = np.where(roi_mask > 0)

    if len(xs) >= 35 and len(ys) >= 35:
        min_x = int(np.percentile(xs, 2))
        max_x = int(np.percentile(xs, 98))
        min_y = int(np.percentile(ys, 2))
        max_y = int(np.percentile(ys, 98))

        pad_x = max(2, int((max_x - min_x) * 0.03))
        pad_y = max(2, int((max_y - min_y) * 0.03))

        nx1 = max(0, x1 + min_x - pad_x)
        ny1 = max(0, y1 + min_y - pad_y)
        nx2 = min(w, x1 + max_x + pad_x)
        ny2 = min(h, y1 + max_y + pad_y)

        if nx2 - nx1 >= 14 and ny2 - ny1 >= 14:
            return (
                ((nx1 + nx2) / 2.0) / w,
                ((ny1 + ny2) / 2.0) / h,
                (nx2 - nx1) / w,
                (ny2 - ny1) / h,
            )

    return xc, yc, bw, bh


def generate_background(bg_type: str, size: int, rng: random.Random) -> np.ndarray:
    noise = np.random.randint(-18, 18, (size, size, 3), dtype=np.int16)
    if bg_type == "pavement":
        base_val = rng.randint(145, 185)
        bg = np.full((size, size, 3), (base_val - 5, base_val, base_val + 4), dtype=np.int16)
        bg = np.clip(bg + noise, 90, 225).astype(np.uint8)
        bg = cv2.GaussianBlur(bg, (5, 5), 0)
        step = rng.randint(95, 135)
        for y in range(step, size, step):
            cv2.line(bg, (0, y), (size, y), (75, 80, 82), rng.randint(2, 4))
        for x in range(step, size, step):
            cv2.line(bg, (x, 0), (x, size), (75, 80, 82), rng.randint(2, 4))
        return bg
    elif bg_type == "grass":
        g_val = rng.randint(95, 130)
        r_val = rng.randint(75, 115)
        b_val = rng.randint(45, 75)
        bg = np.full((size, size, 3), (b_val, g_val, r_val), dtype=np.int16)
        fine = np.random.randint(-28, 28, (size, size, 3), dtype=np.int16)
        bg = np.clip(bg + fine, 30, 190).astype(np.uint8)
        kernel = np.zeros((7, 7), dtype=np.float32)
        kernel[:, 3] = 1.0 / 7.0
        return cv2.filter2D(bg, -1, kernel)
    else:
        r_val = rng.randint(95, 135)
        g_val = rng.randint(80, 115)
        b_val = rng.randint(65, 95)
        bg = np.full((size, size, 3), (b_val, g_val, r_val), dtype=np.int16)
        bg = np.clip(bg + noise * 1.4, 35, 200).astype(np.uint8)
        return cv2.GaussianBlur(bg, (3, 3), 0)


def extract_plant_patch(img_bgr: np.ndarray, box):
    h, w = img_bgr.shape[:2]
    _, xc, yc, bw, bh = box
    x1 = max(0, int((xc - bw / 2) * w))
    y1 = max(0, int((yc - bh / 2) * h))
    x2 = min(w, int((xc + bw / 2) * w))
    y2 = min(h, int((yc + bh / 2) * h))

    if x2 - x1 < 20 or y2 - y1 < 20:
        return None

    patch = img_bgr[y1:y2, x1:x2].copy()
    ph, pw = patch.shape[:2]
    mask = compute_leaf_mask(patch)

    yy, xx = np.ogrid[:ph, :pw]
    cy, cx = ph / 2.0, pw / 2.0
    ellipse_dist = ((xx - cx) / (pw * 0.5)) ** 2 + ((yy - cy) / (ph * 0.5)) ** 2
    ellipse_mask = np.clip((1.15 - ellipse_dist) * 255, 0, 255).astype(np.uint8)

    combined = cv2.bitwise_or(mask, (ellipse_mask * 0.60).astype(np.uint8))
    alpha = cv2.GaussianBlur(combined, (9, 9), 0).astype(np.float32) / 255.0
    return patch, np.dstack([alpha, alpha, alpha])


def save_sample(img_dir: Path, lbl_dir: Path, stem: str, img: np.ndarray, boxes: list):
    imwrite_u(img_dir / f"{stem}.jpeg", img, quality=78)
    with open(lbl_dir / f"{stem}.txt", "w", encoding="utf-8") as f:
        for c, x, y, w, h in boxes:
            x = min(0.99, max(0.01, x))
            y = min(0.99, max(0.01, y))
            w = min(0.98, max(0.02, w))
            h = min(0.98, max(0.02, h))
            f.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


def main():
    print("=" * 70)
    print("SIKILASTIRILMIS HIZLI VERI SETI URETILIYOR (Dondurmesiz, Saf V2+)")
    print("=" * 70)
    rng = random.Random(2026)
    np.random.seed(2026)

    proj = Path(__file__).resolve().parent
    desktop = proj.parent
    zip_src = Path(r"C:\Users\tufek\Downloads\archive (1).zip")
    temp_dir = proj / "temp_raw_tight"
    dataset_dir = proj / "dataset"

    for d in [temp_dir, dataset_dir]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    with zipfile.ZipFile(zip_src, "r") as zf:
        zf.extractall(temp_dir)

    raw_data_dir = temp_dir / "agri_data" / "data"
    all_jpegs = sorted(raw_data_dir.glob("*.jpeg"))
    rng.shuffle(all_jpegs)

    train_img_dir = dataset_dir / "train" / "images"
    train_lbl_dir = dataset_dir / "train" / "labels"
    val_img_dir = dataset_dir / "val" / "images"
    val_lbl_dir = dataset_dir / "val" / "labels"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    split_idx = int(len(all_jpegs) * 0.82)
    train_files = all_jpegs[:split_idx]
    val_files = all_jpegs[split_idx:]

    def process_split(file_list, img_out, lbl_out, multi_count: int, neg_count: int, prefix: str):
        patches = []
        total = 0

        for img_p in file_list:
            txt_p = img_p.with_suffix(".txt")
            if not txt_p.exists():
                continue

            img = imread_u(img_p)
            if img is None:
                continue

            img_clahe = apply_gentle_clahe(img)
            img_resized = cv2.resize(img_clahe, (448, 448))
            leaf_mask = compute_leaf_mask(img_resized)

            boxes = []
            with open(txt_p, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) == 5:
                        _, x, y, w, h = map(float, p)
                        # OpenCV klorofil maskesiyle kutuyu tam yaprak sınırına sıfıra sıfır sıkılaştır
                        tx, ty, tw, th = tighten_box_to_leaves(leaf_mask, x, y, w, h)
                        boxes.append((1, tx, ty, tw, th))

            if not boxes:
                continue

            for b in boxes:
                if 0.16 <= b[3] <= 0.82 and 0.16 <= b[4] <= 0.82 and len(patches) < 400:
                    res = extract_plant_patch(img_resized, b)
                    if res is not None:
                        patches.append(res)

            max_span = max(max(b[3], b[4]) for b in boxes)
            if max_span > 0.68 and len(boxes) == 1:
                scale_factor = rng.uniform(0.40, 0.60)
                new_s = int(448 * scale_factor)
                canvas = generate_background(rng.choice(["soil", "pavement", "grass"]), 448, rng)
                small_im = cv2.resize(img_resized, (new_s, new_s))

                px = rng.randint(10, 448 - new_s - 10)
                py = rng.randint(10, 448 - new_s - 10)

                m = np.zeros((new_s, new_s), dtype=np.uint8)
                cv2.rectangle(m, (6, 6), (new_s - 6, new_s - 6), 255, -1)
                m_blur = (cv2.GaussianBlur(m, (15, 15), 0).astype(np.float32) / 255.0)[..., None]
                roi = canvas[py : py + new_s, px : px + new_s]
                canvas[py : py + new_s, px : px + new_s] = (
                    small_im * m_blur + roi * (1.0 - m_blur)
                ).astype(np.uint8)

                out_img = canvas
                out_boxes = [
                    (1, (px + x * new_s) / 448.0, (py + y * new_s) / 448.0, (w * new_s) / 448.0, (h * new_s) / 448.0)
                    for (_, x, y, w, h) in boxes
                ]
            else:
                out_img = img_resized
                out_boxes = boxes

            save_sample(img_out, lbl_out, img_p.stem, out_img, out_boxes)
            total += 1

        # Çoklu yabani ot sahneleri (Döndürmesiz, sıkı kutulu 2-6 ot/kare)
        for idx in range(1, multi_count + 1):
            bg_type = rng.choices(["pavement", "grass", "soil"], weights=[0.40, 0.35, 0.25])[0]
            canvas = generate_background(bg_type, 448, rng)
            num_weeds = rng.randint(2, 6)
            placed = []

            for _ in range(num_weeds):
                patch, alpha = rng.choice(patches)
                tw = rng.randint(50, 140)
                th = rng.randint(50, 140)
                p_res = cv2.resize(patch, (tw, th))
                a_res = cv2.resize(alpha, (tw, th))

                if rng.random() < 0.5:
                    p_res = cv2.flip(p_res, 1)
                    a_res = cv2.flip(a_res, 1)

                for _att in range(12):
                    px = rng.randint(6, 448 - tw - 6)
                    py = rng.randint(6, 448 - th - 6)
                    cx = (px + tw / 2.0) / 448.0
                    cy = (py + th / 2.0) / 448.0
                    cw = (tw * 0.85) / 448.0
                    ch = (th * 0.85) / 448.0

                    if all(abs(cx - ox) >= (cw + ow) * 0.45 or abs(cy - oy) >= (ch + oh) * 0.45 for (_, ox, oy, ow, oh) in placed):
                        roi = canvas[py : py + th, px : px + tw]
                        canvas[py : py + th, px : px + tw] = (p_res * a_res + roi * (1.0 - a_res)).astype(np.uint8)
                        placed.append((1, cx, cy, cw, ch))
                        break

            if placed:
                save_sample(img_out, lbl_out, f"{prefix}_multi_{idx:03d}", canvas, placed)
                total += 1

        # Boş toprak ve taş negatif görüntüleri (0 kutu)
        for idx in range(1, neg_count + 1):
            canvas = generate_background(rng.choice(["soil", "pavement"]), 448, rng)
            stem = f"{prefix}_neg_{idx:03d}"
            imwrite_u(img_out / f"{stem}.jpeg", canvas, quality=76)
            (lbl_out / f"{stem}.txt").write_text("", encoding="utf-8")
            total += 1

        return total

    tr_n = process_split(train_files, train_img_dir, train_lbl_dir, 300, 120, "tr")
    va_n = process_split(val_files, val_img_dir, val_lbl_dir, 60, 30, "val")

    yaml_text = """path: /content/dataset_tight/dataset
train: train/images
val: val/images

nc: 2
names:
  0: crop
  1: weed
"""
    (dataset_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    shutil.rmtree(temp_dir, ignore_errors=True)

    desktop_zip = desktop / "SIKILASTIRILMIS_HIZLI_VERI_SETI.zip"
    if desktop_zip.exists():
        desktop_zip.unlink()

    print("Hizli zip paketi Masaustune olusturuluyor: SIKILASTIRILMIS_HIZLI_VERI_SETI.zip ...")
    with zipfile.ZipFile(desktop_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in dataset_dir.rglob("*"):
            if p.is_file():
                rel = Path("dataset") / p.relative_to(dataset_dir)
                zf.write(p, str(rel).replace("\\", "/"))

    size_mb = round(desktop_zip.stat().st_size / (1024 * 1024), 1)
    print("=" * 70)
    print(f"TAMAMLANDI! Masaustune kaydedildi: {desktop_zip.name} ({size_mb} MB)")
    print(f"Egitim: {tr_n} | Dogrulama: {va_n} | Toplam: {tr_n + va_n} goruntu")
    print("=" * 70)


if __name__ == "__main__":
    main()
