# Akıllı Tarım — OpenCV HSV + YOLOv8 + ESP32 Hassas İlaçlama Sistemi

Yabani otları gerçek zamanlı olarak tespit edip yalnızca hedef yabani ota sıvı püskürten uçtan uca akıllı tarım ve hassas ilaçlama uygulaması.

## Proje Klasör Yapısı

```text
zakillitarimproje/
├── BASLAT_UYGULAMA.bat              # Tek tıkla sunucuyu ve web arayüzünü başlatır
├── app.py                           # Flask + OpenCV HSV + YOLOv8 + SQLite + ESP32 sunucusu
├── standalone-dashboard.html        # Web kontrol paneli (http://localhost:5000)
├── best.pt                          # Eğitilmiş YOLOv8s V2 modeli (%95.9 mAP@50)
├── tarim_veritabani.db              # SQLite analiz ve püskürtme kayıt veritabanı
├── esp32_pump_controller/
│   └── esp32_pump_controller.ino    # ESP32 GPIO-26 röle & mini su pompası Arduino kodu
├── egitim_ve_veriseti/
│   ├── YOLOv8_Transfer_Learning_Colab.ipynb
│   ├── build_v3_dataset.py
│   └── dataset/                     # Eğitim ve doğrulama veri seti
└── test_gorselleri/                 # Örnek tarla ve ekin/ot test fotoğrafları
```

## Çalıştırma

1. ESP32 mikrodenetleyicisini USB üzerinden bilgisayara bağlayın (Arduino IDE Seri Port Ekranı kapalı olmalıdır).
2. **`BASLAT_UYGULAMA.bat`** dosyasına çift tıklayın.
3. Tarayıcıda açılan **[http://localhost:5000](http://localhost:5000)** arayüzünden fotoğraf yükleyerek analizi ve otomatik su pompası tetiklemesini test edin.
# Otomatik Yabancı Ot Tespiti ve Hedefli İlaçlama Prototipi

Bu depo, görüntü işleme dersi kapsamında geliştirilen; özel eğitilmiş **YOLOv8** modeli (`best.pt`) ile sınırlayıcı kutu (bounding-box) alan oranı değerlendirmesi yapan ve **ESP32 + röle kontrollü pompa** ile hedefli ilaçlama gerçekleştiren prototipi içermektedir.

## Sistem Akışı ve Bileşenler

* **Görüntü İşleme ve Tespit:** Eğitilmiş `best.pt` ağırlıkları üzerinden yabancı ot tespiti ve tespit edilen bölgenin sınırlayıcı kutu alan oranına göre karar/tetikleme mantığı.
* **Gömülü Kontrol ve İlaçlama:** **ESP32** mikrodenetleyicisi ve röle sürücüsü üzerinden pompa kontrolü.
* **Klasör Yapısı:** Görüntü işleme/çıkarım betikleri, ESP32 kodları ve proje dokümantasyon/test dosyaları.

## Kullanım

1. Depoyu bilgisayarına klonla:
   ```bash
   git clone [https://github.com/iremtufekci/weed-detection-targeted-spraying-yolov8.git](https://github.com/iremtufekci/weed-detection-targeted-spraying-yolov8.git)
   cd weed-detection-targeted-spraying-yolov8
