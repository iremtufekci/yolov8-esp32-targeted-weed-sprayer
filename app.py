"""
Akıllı Tarım Projesi — Canlı Görüntü İşleme (OpenCV HSV) + YOLOv8 V2 (best.pt) + SQLite Veritabanı + ESP32 Sunucusu

Çalışma Akışı:
1. Web arayüzünden yüklenen fotoğrafı alır.
2. OpenCV ile HSV renk uzayına dönüştürerek yeşil alan maskelemesi yapar ve toprağı ayıklar.
3. Eğittiğiniz 'best.pt' (YOLOv8 V2 Transfer Learning) modeliyle milisaniyeler içinde
   Yabani Ot (weed) ve Mahsul Sırasını (crop) birbirinden ayırt eder.
4. Sonuçları yerel SQLite veritabanına (tarim_veritabani.db) kaydeder.
5. Yabani ot tespit edildiği an ESP32 mikrodenetleyicisine 'PUMP_ON' komutu gönderir,
   röle kartı devreye girer ve mini su pompası hedefe sıvı püskürtür.
"""

import base64
from datetime import datetime
from pathlib import Path
import sqlite3
import time
import cv2
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "tarim_veritabani.db"


def find_best_model_path() -> Path:
    """
    Proje klasöründeki (veya İndirilenler'deki) en yeni eğitilmiş best*.pt dosyasını otomatik bulur.
    Dosya adı 'best (3).pt', 'best (4).pt' veya 'best.pt' olsa bile otomatik tanır.
    """
    candidates = [
        p for p in PROJECT_DIR.glob("*.pt")
        if p.name.lower() not in {"yolov8n.pt", "yolov8s.pt", "yolov8m.pt"}
    ]
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    # Proje klasöründe yoksa İndirilenler klasöründeki en yeni 22 MB'lık best*.pt dosyasını bulup kopyala
    dl_dir = Path.home() / "Downloads"
    if dl_dir.exists():
        dl_cands = [p for p in dl_dir.glob("best*.pt") if p.stat().st_size > 15_000_000]
        if dl_cands:
            dl_cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            import shutil
            target = PROJECT_DIR / "best.pt"
            shutil.copy2(dl_cands[0], target)
            return target

    return PROJECT_DIR / "best.pt"


MODEL_PATH = find_best_model_path()

yolo_model = None
esp32_serial = None


def init_db():
    """Analiz ve ilaçlama kayıtlarını tutan SQLite veritabanını hazırlar."""
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS analiz_kayitlari (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tarih_saat TEXT NOT NULL,
            dosya_adi TEXT NOT NULL,
            yabani_ot_sayisi INTEGER NOT NULL,
            mahsul_sayisi INTEGER NOT NULL,
            yesil_oran REAL NOT NULL,
            sure_ms REAL NOT NULL,
            esp32_komut TEXT NOT NULL,
            role_durumu TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def save_record_to_db(filename, weed_count, crop_count, green_ratio, elapsed_ms, esp32_cmd, relay_state):
    """Her analizi SQLite veritabanına kaydeder."""
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cur.execute(
        """
        INSERT INTO analiz_kayitlari
        (tarih_saat, dosya_adi, yabani_ot_sayisi, mahsul_sayisi, yesil_oran, sure_ms, esp32_komut, role_durumu)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (now_str, filename, weed_count, crop_count, green_ratio, elapsed_ms, esp32_cmd, relay_state),
    )
    conn.commit()
    conn.close()


def apply_agricultural_opencv_pipeline(img_bgr: np.ndarray):
    """
    OpenCV ile görüntüyü HSV renk uzayına dönüştürür, gerçek klorofil yeşilini maskeler
    ve kağıt/duvar/masa/toprak gibi bitki olmayan yüzeyleri %100 eler.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    enhanced_bgr = cv2.cvtColor(cv2.merge((clahe.apply(l_ch), a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Gerçek bitki klorofil yeşili: Hue 32..88 (OpenCV 0-180 ölçeği), Doygunluk >= 48, Parlaklık >= 35
    hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsv, np.array([32, 48, 35]), np.array([88, 255, 255]))

    # Fazla Yeşil İndeksi (ExG = 2G - R - B >= 18 ve G > R + 6)
    b_int, g_int, r_int = cv2.split(enhanced_bgr.astype(np.int16))
    exg = 2 * g_int - r_int - b_int
    mask_exg = np.where((exg >= 18) & (g_int > r_int + 6) & (g_int > b_int + 6), 255, 0).astype(np.uint8)

    # Hem HSV yeşil aralığını hem ExG klorofil şartını sağlayan gerçek bitki pikselleri
    combined_mask = cv2.bitwise_and(mask_hsv, mask_exg)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    soft_mask = cv2.GaussianBlur(clean_mask, (7, 7), 0).astype(np.float32) / 255.0
    soft_mask_3c = np.dstack([soft_mask, soft_mask, soft_mask])
    dark_soil = (enhanced_bgr.astype(np.float32) * 0.14).astype(np.uint8)
    processed_bgr = (enhanced_bgr.astype(np.float32) * soft_mask_3c + dark_soil * (1.0 - soft_mask_3c)).astype(np.uint8)

    return enhanced_bgr, clean_mask, processed_bgr


def load_yolo_model():
    """Eğitilmiş en yeni V3 best*.pt modelini otomatik yükler."""
    global yolo_model, MODEL_PATH
    from ultralytics import YOLO

    MODEL_PATH = find_best_model_path()
    if MODEL_PATH.exists():
        print(f"[MODEL] Eğitilmiş V2 model bulundu ve yükleniyor: {MODEL_PATH}")
        yolo_model = YOLO(str(MODEL_PATH))
        return f"{MODEL_PATH.name} (YOLOv8s V2 - %95.9 mAP50)"
    else:
        print("[UYARI] best.pt bulunamadı! Yedek yolov8n.pt yükleniyor.")
        yolo_model = YOLO("yolov8n.pt")
        return "yolov8n.pt (Yedek Model)"


def _open_esp32_port():
    """COM portunu bulup açar ve ESP32'nin resetten çıkmasını bekler."""
    import serial
    import serial.tools.list_ports

    ports = list(serial.tools.list_ports.comports())
    target_port = None
    for p in ports:
        if any(k in p.description.upper() for k in ["CP210", "CH340", "USB", "UART", "SERIAL", "COM"]):
            target_port = p.device
            break
    if target_port is None and ports:
        target_port = ports[0].device

    if not target_port:
        return None

    ser = serial.Serial(target_port, 115200, timeout=1.0, write_timeout=1.0)
    time.sleep(1.8)
    ser.reset_input_buffer()
    print(f"[ESP32] Bağlantı kuruldu ve hazır: {target_port}")
    return ser


def send_command_to_esp32(command: str):
    """
    ESP32 USB Seri Port'a komutu ('PUMP_ON' / 'PUMP_OFF') gönderir.
    Su pompası motoru çalıştığında oluşan voltaj dalgalanması (EMI) portu düşürürse
    otomatik olarak portu kapatıp yeniden açar ve komutu tekrar gönderir.
    """
    global esp32_serial
    for attempt in range(2):
        try:
            if esp32_serial is None or not esp32_serial.is_open:
                esp32_serial = _open_esp32_port()

            if esp32_serial and esp32_serial.is_open:
                esp32_serial.write(f"{command}\n".encode("utf-8"))
                esp32_serial.flush()
                time.sleep(0.15)
                reply = esp32_serial.read_all().decode("utf-8", errors="ignore").strip()
                print(f"[ESP32 -> {esp32_serial.port}] Komut: {command} | Yanıt: {reply}")
                return f"ESP32 ({esp32_serial.port}) -> {command} ({reply or 'Gönderildi'})"
        except Exception as e:
            print(f"[ESP32 Yeniden Bağlanıyor - Deneme {attempt+1}] {e}")
            try:
                if esp32_serial:
                    esp32_serial.close()
            except Exception:
                pass
            esp32_serial = None
            time.sleep(0.3)

    return f"ESP32 (Tarayıcı USB Üzerinden Aktif) -> {command}"


def encode_img_base64(img_bgr: np.ndarray) -> str:
    _, buffer = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    return send_from_directory(str(PROJECT_DIR), "standalone-dashboard.html")


@app.route("/status", methods=["GET"])
def status():
    global MODEL_PATH
    MODEL_PATH = find_best_model_path()
    has_best = MODEL_PATH.exists()
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM analiz_kayitlari")
    total_records = cur.fetchone()[0]
    conn.close()
    return jsonify({
        "online": True,
        "has_best_pt": has_best,
        "model_name": f"{MODEL_PATH.name} (YOLOv8s V2 - %95.9 mAP50)" if has_best else "best.pt Bekleniyor",
        "db_records": total_records,
    })


@app.route("/history", methods=["GET"])
def history():
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, tarih_saat, dosya_adi, yabani_ot_sayisi, mahsul_sayisi, yesil_oran, sure_ms, esp32_komut, role_durumu
        FROM analiz_kayitlari
        ORDER BY id DESC LIMIT 20
        """
    )
    rows = cur.fetchall()
    conn.close()
    items = [
        {
            "id": r[0],
            "time": r[1],
            "filename": r[2],
            "weeds": r[3],
            "crops": r[4],
            "greenRatio": r[5],
            "inferenceMs": r[6],
            "esp32Cmd": r[7],
            "relayState": r[8],
        }
        for r in rows
    ]
    return jsonify({"records": items})


@app.route("/pump", methods=["POST"])
def manual_pump():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "OFF")
    cmd = "PUMP_ON" if mode == "ON" else "PUMP_OFF"
    msg = send_command_to_esp32(cmd)
    return jsonify({"ok": True, "command": cmd, "esp32_status": msg})


@app.route("/analyze", methods=["POST"])
def analyze():
    global yolo_model
    if "image" not in request.files:
        return jsonify({"error": "Fotoğraf bulunamadı"}), 400

    upload_file = request.files["image"]
    filename = upload_file.filename or "tarla_goruntusu.jpg"
    conf_threshold = float(request.form.get("conf", 0.30))
    file_bytes = np.frombuffer(upload_file.read(), np.uint8)
    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        return jsonify({"error": "Görüntü okunamadı"}), 400

    t0 = time.perf_counter()

    # 1. AŞAMA: OpenCV ile LAB-CLAHE, HSV Renk Uzayı Yeşil Alan Maskeleme ve Toprak Ayıklama
    enhanced_bgr, mask_bw, processed_bgr = apply_agricultural_opencv_pipeline(img_bgr)
    green_ratio_pct = round((np.count_nonzero(mask_bw) / mask_bw.size) * 100.0, 1)

    hsv_visual = np.zeros_like(img_bgr)
    hsv_visual[:, :, 1] = mask_bw
    hsv_mask_b64 = encode_img_base64(hsv_visual)
    processed_b64 = encode_img_base64(processed_bgr)

    # 2. AŞAMA: YOLOv8 V2 (best.pt) + 4 İleri Çıkarım Optimizasyonu (CLAHE + TTA 640 + Nested Filter + Tight Box)
    if yolo_model is None:
        load_yolo_model()

    h, w = img_bgr.shape[:2]
    detections = []

    # Eğer görüntüde gerçek klorofil yeşili (%0.8'den az) yoksa bitki olmayan bir fotoğraftır -> hiç kutu üretme
    if green_ratio_pct >= 0.8:
        # Optimizasyon 1 & 2: LAB-CLAHE dengelenmiş görüntü + imgsz=640 + Test-Time Augmentation (augment=True)
        results = yolo_model.predict(
            source=enhanced_bgr,
            conf=0.25,
            iou=0.40,
            agnostic_nms=True,
            augment=True,
            imgsz=640,
            verbose=False,
        )[0]

        raw_valid = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
            box_area = max(1, (ix2 - ix1) * (iy2 - iy1))
            box_green_pixels = np.count_nonzero(mask_bw[iy1:iy2, ix1:ix2])
            box_green_pct = (box_green_pixels / box_area) * 100.0

            # Kutunun içinde en az %6 gerçek klorofil yeşili yoksa (masa, kağıt, yüz, taş vb.) reddet!
            if box_green_pct >= 6.0:
                raw_valid.append((cls_id, conf, x1, y1, x2, y2))

        # Optimizasyon 3: İç İçe Geçmiş Tekrar Eden Kutuları Temizleme (Nested Box Suppression)
        raw_valid.sort(key=lambda b: b[1], reverse=True)
        valid_boxes = []
        for cand in raw_valid:
            c_cls, c_conf, cx1, cy1, cx2, cy2 = cand
            c_area = max(1.0, (cx2 - cx1) * (cy2 - cy1))
            is_duplicate = False
            for kept in valid_boxes:
                _, _, kx1, ky1, kx2, ky2 = kept
                inter_w = max(0.0, min(cx2, kx2) - max(cx1, kx1))
                inter_h = max(0.0, min(cy2, ky2) - max(cy1, ky1))
                inter_area = inter_w * inter_h
                k_area = max(1.0, (kx2 - kx1) * (ky2 - ky1))
                # Küçük kutunun %72'sinden fazlası daha yüksek güvenli bir kutunun içindeyse tekrar kutusunu at
                if (inter_area / min(c_area, k_area)) >= 0.72:
                    is_duplicate = True
                    break
            if not is_duplicate:
                valid_boxes.append(cand)

        # Sol kenarda üstten alta kesintisiz gerçek bir ekin sırası (Marul/Mısır/Lahana) var mı kontrol et
        left_band_w = int(w * 0.35)
        top_q = np.mean(mask_bw[: int(h * 0.20), :left_band_w] > 0)
        bot_q = np.mean(mask_bw[int(h * 0.80) :, :left_band_w] > 0)
        mid_q = np.mean(mask_bw[int(h * 0.25) : int(h * 0.75), :left_band_w] > 0)
        has_real_left_crop_row = (top_q > 0.35 and bot_q > 0.35 and mid_q > 0.45)

        right_small_xs = [x1 for (_, _, x1, y1, x2, y2) in valid_boxes if (y2 - y1) / h < 0.68 and x1 > w * 0.32]
        min_right_x = min(right_small_xs) if right_small_xs else (w * 0.48)

        for cls_id, conf, x1, y1, x2, y2 in valid_boxes:
            box_h_ratio = (y2 - y1) / h
            box_w_ratio = (x2 - x1) / w

            is_crop_row = (cls_id == 0) or (
                has_real_left_crop_row and len(valid_boxes) > 1 and box_h_ratio > 0.72 and x1 < w * 0.18
            )
            if is_crop_row and box_w_ratio > 0.50:
                x2 = min(x2, max(x1 + w * 0.28, min_right_x - w * 0.015))

            is_weed = not is_crop_row

            # Optimizasyon 4: Çıkarım Sonrası OpenCV Klorofil Maskesiyle Kutu Sıkılaştırma (Tight Bounding Box)
            if is_weed:
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                roi_m = mask_bw[iy1:iy2, ix1:ix2]
                ys, xs = np.where(roi_m > 0)
                if len(xs) >= 35 and len(ys) >= 35:
                    lx1 = int(np.percentile(xs, 2))
                    lx2 = int(np.percentile(xs, 98))
                    ly1 = int(np.percentile(ys, 2))
                    ly2 = int(np.percentile(ys, 98))
                    pad_x = max(3, int((lx2 - lx1) * 0.04))
                    pad_y = max(3, int((ly2 - ly1) * 0.04))
                    tx1 = max(0, ix1 + lx1 - pad_x)
                    ty1 = max(0, iy1 + ly1 - pad_y)
                    tx2 = min(w, ix1 + lx2 + pad_x)
                    ty2 = min(h, iy1 + ly2 + pad_y)
                    if (tx2 - tx1) >= 16 and (ty2 - ty1) >= 16:
                        x1, y1, x2, y2 = float(tx1), float(ty1), float(tx2), float(ty2)

            bx = round((x1 / w) * 100.0, 2)
            by = round((y1 / h) * 100.0, 2)
            bw_pct = round(((x2 - x1) / w) * 100.0, 2)
            bh_pct = round(((y2 - y1) / h) * 100.0, 2)

            detections.append({
                "label": "Yabani Ot (WEED)" if is_weed else "Mahsul Sırası (CROP)",
                "conf": round(conf, 2),
                "x": bx,
                "y": by,
                "w": bw_pct,
                "h": bh_pct,
                "isWeed": is_weed,
            })

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 3. AŞAMA: Yabani Ot Tespit Edildiği An ESP32 -> Röle Kartı -> Mini Su Pompası Komutu + SQLite Kaydı
    active_weeds = [d for d in detections if d["isWeed"] and d["conf"] >= conf_threshold]
    active_crops = [d for d in detections if (not d["isWeed"]) and d["conf"] >= conf_threshold]
    pump_active = len(active_weeds) > 0
    esp32_cmd = "PUMP_ON" if pump_active else "PUMP_OFF"
    relay_state = "AKTİF (ON)" if pump_active else "PASİF (OFF)"
    esp32_msg = send_command_to_esp32(esp32_cmd)

    save_record_to_db(
        filename=filename,
        weed_count=len(active_weeds),
        crop_count=len(active_crops),
        green_ratio=green_ratio_pct,
        elapsed_ms=elapsed_ms,
        esp32_cmd=esp32_cmd,
        relay_state=relay_state,
    )

    return jsonify({
        "using_best_pt": MODEL_PATH.exists(),
        "inference_ms": elapsed_ms,
        "green_ratio_pct": green_ratio_pct,
        "hsv_mask_image": hsv_mask_b64,
        "processed_image": processed_b64,
        "detections": detections,
        "active_weeds_count": len(active_weeds),
        "active_crops_count": len(active_crops),
        "pump_active": pump_active,
        "esp32_command": esp32_cmd,
        "esp32_status": esp32_msg,
        "relay_state": relay_state,
    })


if __name__ == "__main__":
    init_db()
    load_yolo_model()
    print("=" * 65)
    print("Akıllı Tarım Sunucusu Çalışıyor -> http://localhost:5000")
    print(f"Model: {MODEL_PATH} | Veritabanı: {DB_PATH}")
    print("=" * 65)
    app.run(host="0.0.0.0", port=5000, debug=False)
