# Royal Match referanslı kurallar — environment 0.4.0

Resmi yardım sayfaları 7 Kasım 2026 tarihinde incelendi:

- [Özel taş oluşturma ve kullanma](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/6-creating-and-using-the-power-ups/)
- [Özel taş birleşimleri](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/7-power-up-combinations/)
- [Sandık](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/351-box/)

Oluşum: düz 4 roket, kare 4 pervane, T/L 5 TNT, düz 5 ışık topu. Etkinleştirme dokunma veya değiştirmeyle yapılır. Roket kendi yönünde satır/sütun; TNT iki kare yarıçapı; pervane kalkış komşuları ve hedef; ışık topu bir renk temizler.

Birleşimler: roket+roket çapraz; roket+TNT üç satır ve üç sütun; TNT+TNT dört kare yarıçapı. İki pervane üç hedefe gider. Pervane+roket/TNT taşıdığı etkiyi hedefte uygular. Işık topu+özel taş en yaygın renkteki normal taşları özel taşlara dönüştürüp etkinleştirir. Çift ışık topu tahtayı temizler ve sandıklardan bir katman kaldırır.

## Resmi sayfaların ayrıntılandırmadığı prototip kararları

Bu ortam birebir Royal Match motoru değildir. Aşağıdaki uygulama ayrıntıları açık ve tekrarlanabilir varsayımlardır:

- TNT yarıçapları kare/Chebyshev geometriyle uygulanır (merkezde 5×5, çift TNT 9×9, tahta sınırında kesilir).
- Pervane kalkışta dört dik komşuyu temizler; hedefi varsa sandıklardan, yoksa taşlardan seed ile rastgele seçer. Çoklu pervaneler aynı etki alanında yeniden hedef seçmez.
- Dokunma veya zincirleme patlamayla tetiklenen ışık topu en yaygın normal rengi seçer; eşitlikte küçük renk indeksi. Normal taşla değiştirilirse o taşın rengini seçer.
- Işık topu+roket birleşiminde dönüşen roket yönleri seed ile belirlenir.
- Özel taşlar normal renk eşleşmelerine katılmaz; JSON board alanındaki alt renk, özel taş varken eşleştirme için kullanılmaz.
- Çakışan oluşum önceliği: ışık topu > TNT > roket > pervane. Bir bağlı eşleşme grubundan bir özel taş çıkar. Yerleşim mümkünse değişimin hedef hücresidir; değilse sıralı hücrelerin ortasıdır. Roket yönü eşleşme yönüdür.
- Sandık dalga başına en fazla bir hasar alır. Birleşim aynı dalgada çözülür; sonraki düşüş eşleşmeleri yeni dalgadır. Komşuluk hasarı yalnızca eşleşmelerden, patlama hasarı doğrudan etki alanından gelir.
- Yerçekimi sandıklarla ayrılmış sütun parçalarını doldurur; çapraz kayma yoktur. Hamlesiz tahta, sandık ilerlemesi korunarak yeniden üretilir.
- Etkinleştirme ve birleşim bir hamle harcar. Araştırma bölümü 8×8, 5 renk, 28 hamle, üç renkten 18'er taş ve 8 iki katmanlı sandık hedefi kullanır.

Bu kararlar değişirse environment sürümü artırılmalı ve deney koşulları ayrılmalıdır.
