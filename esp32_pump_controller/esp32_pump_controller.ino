#define RELAY_PIN 26        // Röle IN pininin bağlı olduğu ESP32 pini (Kart üzerinde D26 yazar)
#define STATUS_LED 2        // ESP32 üzerindeki mavi LED
#define SPRAY_TIME_MS 2000  // Ot bulunduğunda su püskürtme süresi (2 saniye)

// Çoğu röle kartı LOW ile çalışır (Active-LOW = true).
// Eğer sizin röleniz HIGH ile çalışıyorsa burayı false yapın:
bool activeLowRelay = true;

void setRelay(bool turnOn) {
  if (turnOn) {
    pinMode(RELAY_PIN, OUTPUT);
    digitalWrite(RELAY_PIN, activeLowRelay ? LOW : HIGH);
    digitalWrite(STATUS_LED, HIGH);
  } else {
    if (activeLowRelay) {
      digitalWrite(RELAY_PIN, HIGH);
      pinMode(RELAY_PIN, INPUT); // 5V röleyi 3.3V ESP32'de %100 kapatır
    } else {
      pinMode(RELAY_PIN, OUTPUT);
      digitalWrite(RELAY_PIN, LOW);
    }
    digitalWrite(STATUS_LED, LOW);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(STATUS_LED, OUTPUT);
  setRelay(false);

  // BAŞLANGIÇ TESTİ: Kodu yükleyince pompayı 1 saniye otomatik çalıştırır
  delay(500);
  setRelay(true);
  delay(1000);
  setRelay(false);

  Serial.println("ESP32 Hazir: Yabani ot komutu (PUMP_ON) bekleniyor...");
}

void loop() {
  if (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();

    if (cmd.indexOf("PUMP_ON") >= 0 || cmd == "1") {
      setRelay(true);
      Serial.println("ROLE AKTIF -> SU POMPASI CALISIYOR");
      delay(SPRAY_TIME_MS);
      setRelay(false);
      Serial.println("PUSKURTME TAMAMLANDI -> POMPA DURDU");
    } 
    else if (cmd.indexOf("PUMP_OFF") >= 0 || cmd == "0") {
      setRelay(false);
      Serial.println("ROLE PASIF -> POMPA KAPALI");
    }
  }
}