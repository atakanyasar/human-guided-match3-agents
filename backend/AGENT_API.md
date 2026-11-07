# Agent geliştirme sözleşmesi

## Dosya sınırları

- `match3.py`: oyun kuralları. Strateji iyileştirmek için değiştirilmez.
- `agent_helpers.py`: motoru okuyan, aksiyon etkisini inceleyen sabit sensörler. API sürümü 1. Oyun kuralları değişmedikçe mevcut fonksiyonların imzası ve anlamı korunur. LLM bu dosyaya yeni helper/özellik **ekleyebilir**; var olanları değiştirmemelidir.
- `agent.py`: değiştirilebilir hamle skorlama politikası. Asıl strateji değişiklikleri `score_move` içinde yapılır. Gerektiğinde `recommend` içinde helper çağrıları eklenir. Politika değişince `POLICY_ID` artırılır.
- `server.py`: `Session(environment, seed, agent=recommend)` ile politika enjekte edilir. Ajan istemeyen bir environment `agent=None` kullanabilir. Başka oyun için o oyuna uygun helper ve politika verilir.

Bu bir geliştirme sözleşmesidir; otomatik dosya yazma kısıtlaması veya LLM çağrısı yoktur.

## Public helper API

Her karar için yeni `Match3Features(environment)` oluşturulur. Bu sınıf oyun durumunun özel bir kopyasını alır. Dışarı dönen koleksiyonlar da kopyadır. Analiz gerçek oyunu veya RNG durumunu değiştirmez.

| Çağrı | Sonuç |
| --- | --- |
| `observation()` | Oyuncunun görebildiği JSON uyumlu durum |
| `legal_actions()` | Geçerli swap/activate aksiyonları |
| `neighbors([r,c])` | Tahta içindeki dört yönlü komşular |
| `adjacent_obstacles([r,c])` | Komşu sandıkların koordinatı ve katmanları |
| `count_adjacent_obstacles([r,c])` | Sandık adedi; katman toplamı değil |
| `analyze_action(action)` | Aşağıdaki özellik sözlüğü |
| `created_specials(action)` | İlk eşleşmenin oluşturacağı özel taşlar |
| `will_create_special(action, kind=None)` | Özel taş oluşur mu? İstenirse türe göre |
| `tie_break_seed()` | Tekrarlanabilir politika eşitlik çözümü anahtarı |

Koordinatlar sıfır tabanlı `[satır,sütun]`. Geçersiz koordinat veya o durumda geçersiz aksiyon `ValueError` üretir. Özel taş türleri `rocket-h`, `rocket-v`, `bomb`, `propeller`, `color`.

`analyze_action` alanları:

- `immediateClearCount`: mevcut baseline'ın ilk etki alanındaki taş sayımı; oluşturulan özel taş hücresi çıkarılır, tüketilen birleşim çifti dahildir.
- `affectedCells`: ilk eşleşme/özel taş etki alanı; sandık hücreleri de bulunabilir.
- `createdSpecials`: `{position, type}` listesi. İlk normal eşleşmenin ürünleri; ışık topu birleşiminin dönüşümleri veya cascade ürünleri değil.
- `combinesSpecials`: iki özel taşı birleştirme aksiyonu mu?
- `adjacentObstacleCount`: aksiyonun kaynak/hedef hücrelerine komşu farklı sandık adedi; patlamayla vurulacak sandık adedi değil.

Analiz düşüş/dolum ve zincirleme patlamaları çözmez. Rastgele özel taş hedefleri, motor RNG'sinin özel kopyasıyla tek bir olası sonuçtur; beklenen değer değildir. Tam gelecek rollout'u gibi kullanılmamalıdır.

## LLM'e verilebilecek kısa talimat

> Stratejiyi `agent.py` içindeki `score_move(features)` fonksiyonunda geliştir. Motoru doğrudan çağırma ve helper özel alanlarına erişme. Eksik bir sensör varsa `agent_helpers.py` içine mevcut API'yi bozmadan ekle; anlamsal kapsamını docstring ile belirt, `analyze_action`a yeni özellik ekle ve testini yaz. Var olan helper davranışlarını, oyun kurallarını ve kayıt şemasını değiştirme. `POLICY_ID` değerini artır. Aynı seed ve aksiyonların aynı sıralamayı üretmesini ve analizlerin gerçek oyunu değiştirmemesini doğrula.

Örnek strateji deneyi (şu anda uygulanmıyor):

```python
def score_move(features):
    return (features['immediateClearCount']
            + 5 * len(features['createdSpecials'])
            + 2 * features['adjacentObstacleCount'])
```

Ağırlıklar helper dosyasına konmaz. Mevcut politika halen yalnızca anlık taş sayısını kullanır ve eşitlikleri seed ile rastgele çözer. Kayıtlar politika kimliği, helper API sürümü ve aksiyon özelliklerini içerir.
