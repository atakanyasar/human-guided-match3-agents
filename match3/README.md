# Tarayıcı arayüzü

Proje kökünden `python3 backend/server.py` çalıştırın; http://127.0.0.1:8000 adresini açın. Dosyayı doğrudan açmayın. Ayrıntılar kökteki README.md dosyasındadır.

8×8 tahta, 5 renk, 28 hamle. Hedef ilk üç renkten 18'er taş ve 8 iki katmanlı sandık.

- Düz 4: roket. 2×2 kare: pervane. T/L: TNT. Düz 5+: ışık topu.
- Özel taşlar renksizdir ve normal eşleşmelere katılmaz. Seçip etkinleştirme düğmesine basın veya aynı taşa yeniden dokunun; komşusuyla değiştirmek de etkinleştirir.
- İki özel taşı değiştirmek birleşim oluşturur. Roket+roket çapraz; roket+TNT üç satır ve üç sütun; TNT+TNT dört kare yarıçapı. Pervane diğer özel taşı hedefe taşır. Işık topu+özel taş en yaygın rengi o özel taşa dönüştürür. Çift ışık topu tüm tahtayı ve sandıklardan bir katmanı temizler.

Resmi kaynaklar ve prototipin açık varsayımları kökteki RULES.md dosyasındadır. Sürüm 0.4.0; eski sürümlerle aynı deney grubunda değerlendirmeyin.
