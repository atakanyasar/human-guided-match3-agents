# CMPE 492 — Match-3 araştırma prototipi

Python 3.9+ gerekir. Harici paket gerekmez.

Proje klasöründe:

```sh
python3 backend/server.py
```

Tarayıcıda http://127.0.0.1:8000 adresini açın. HTML dosyasını doğrudan açmak artık desteklenmez. Sunucuyu kapatmak için Ctrl+C. Başka port için `--port 8001` kullanın.

## Akış ve kayıt

İki komşu taşı seçin, sonucu görmeden gerekçe yazın, onaylayın. Geçerli hamle Python motorunda uygulanır ve bölümün JSON dosyası `data/episodes/<episodeId>.json` altında atomik olarak güncellenir. Yazma başarısızsa hamle geri alınır. Çift gönderimler adım numarasıyla reddedilir. JSON dışa aktarma bütün Python kayıtlarını birleştirir.

Sayfa yenilendiğinde veya sunucu yeniden başladığında yeni oyun açılır; diskteki kararlar korunur. Yarım bölüme devam etme henüz yoktur. Aynı seed ile yeniden oynama yeni bölüm kimliği oluşturur.

Eski localStorage kayıtları silinmez, ancak yeni Python arşivine otomatik aktarılmaz. Eski arşivi dışa aktarmak için aynı tarayıcıda eski dosya adresi açıkken geliştirici konsolunda `localStorage.getItem('cmpe492.decisions.v1')` okunabilir. Bunlar 0.1.0/0.2.0 sürümleridir; yeni deneylerle birleştirmeyin.

## Mimari

- `backend/agent.py`: değiştirilebilir hamle skorlama politikası.
- `backend/agent_helpers.py`: sabit motor/sensör API'si; [LLM geliştirme sözleşmesi](backend/AGENT_API.md).
- `backend/match3.py`: arayüzsüz oyun; `reset(seed)`, `observe()`, `legal_actions()`, `step(action)`, `outcome()` ve `metadata`.
- `backend/server.py`: oyundan bağımsız Session, gerekçe kaydı, yerel HTTP API ve dosya saklama.
- `match3/`: tarayıcı arayüzü, CSS ve SVG görseller. Oyun kuralları içermez.

Environment değiştirmek için Python sözleşmesine uyan yeni sınıfı Session'a bağlayın ve oyuna özgü arayüzü değiştirin. Ortak kayıt şeması korunur. LLM entegrasyonu yoktur; manuel prompt aşaması henüz eklenmedi.

## Tekrarlanabilirlik

Yeni motor sürümü **0.4.0**. Python RNG kullanır; eski JavaScript sürümleriyle aynı seed aynı tahtayı üretmez. Bu sürümde aynı seed ve aksiyon sırası aynı sonucu üretir. Deneylerde environment sürümünü ve Python sürümünü sabitleyin.

## Kontroller

```sh
python3 -m unittest discover -s backend -p 'test_*.py'
```

Royal Match referansları, birleşimler ve prototip varsayımları: [Kurallar](RULES.md).

## Tekrar kullanılabilir gerekçeler

Hamle seçince bir veya birden fazla sebep işaretlenebilir; serbest metin de girilebilir. En az bir sebep veya metin gerekir. Hiçbiri otomatik seçilmez. Yazılan metin ayrı düğmeyle tekrar kullanılabilir seçenek olarak `data/reasons.json` dosyasına saklanır; kaydetmek hamleyi uygulamaz veya seçeneği otomatik işaretlemez.

Kararda `rationale` birleşik metni korur; ek `rationaleInput` alanı seçilen seçeneklerin kimlik/metin/kaynak bilgisini, serbest metni ve giriş biçimini (`selection`, `free-text`, `mixed`) tutar. Hazır seçenekler oyuncuyu yönlendirebilir; analizde bu giriş biçimleri ayrılmalıdır. Özel seçenekler environment bağımsız kişisel listede tutulur; farklı oyunda uygun olanlar seçilmelidir.

## Basit ajan ve seçilmeyen alternatifler

Her snapshot `agent` alanında tüm geçerli aksiyonların anlık etki puanını ve seed ile üretilen rastgele eşitlik puanını taşır. En yüksek anlık taş sayısı kazanır; eşitlik rastgele puanla çözülür. Bu baseline bölüm hedeflerini, sonraki düşüşleri, zincirleme özel taşları veya gelecek getiriyi optimize etmez. Özel taş etkileri basit etki alanı tahminidir. İnsan hamleyi seçtikten sonra en fazla üç farklı alternatif için seçmeme gerekçesi ve serbest açıklama girebilir. Boş bırakılan alternatifler etiketlenmiş sayılmaz; seçilen hamle ile aynı çiftin ters yönü ayrıca gösterilmez. `rejectedAlternatives` kayıtları aksiyon, ajan puanı ve seçmeme gerekçesini tutar. Öneriyi görmenin gösterimi etkileyebileceği deney tasarımında dikkate alınmalıdır.
