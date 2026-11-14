# CMPE492 — Araştırma Özeti

**Güncelleme:** 9 Kasım 2026 — danışman görüşmesi sonrası

**Çalışma başlığı (geçici):** Human-Guided Evolutionary Heuristic Discovery for Match-3

**Alternatif:** Learning and Improving Game-Playing Heuristics from Human Action Rationales

**Karar durumu:** İlk uygulama **Match-3** üzerinde yapılacak. İnsan gösterimleri ve hamle gerekçeleriyle rule-based scoring geliştirme, ardından oyun geri bildirimiyle **iteratif / evrimsel kod optimizasyonu** ana araştırma hattı. Kullanılacak oyun motoru, kesin baseline ve evrimsel mekanizma henüz seçilmedi.

**Bir cümlede proje:** İnsan oyuncunun seçtiği hamleleri ve nedenlerini kullanarak bir Match-3 ajanının scoring kurallarını geliştirmek; daha sonra aynı ajanın **insan açıklamaları olmadan** simülasyon geri bildirimiyle kendini ne kadar geliştirebildiğini ve insan bilgisinin ek katkısını karşılaştırmak.

# 1. Projenin çıkış noktası ve danışman görüşmesi

Önceki senior projede Unity ML-Agents üzerinde 2v2 voleybol için hierarchical reinforcement learning kullanıldı: manager alt görevleri seçiyor, RL ile eğitilmiş subtask ajanları bunları uyguluyordu. Yeni projede amaç, büyük bir RL politikasını sıfırdan eğitmekten ziyade **LLM, insan stratejik açıklamaları ve çalıştırılabilir rule-based karar mekanizmalarını** birleştirmek.

Başlangıç fikri, insanın yalnızca hangi hamleyi yaptığını değil, **neden o hamleyi tercih ettiğini** de kaydetmekti. İnsan tercihiyle rule-based botun tercihinin farklı olduğu durumlar, scoring fonksiyonunu düzeltmek ve gerekirse yeni özellikler/kurallar oluşturmak için kullanılabilir.

**9 Kasım danışman görüşmesinde üç ana öneri geldi:**

1. **Somut baseline bul:** Mevcut bir oyun ajanı veya güvenilir handcrafted/greedy scoring fonksiyonuyla performans karşılaştırması yap.
2. **Kodun iteratif gelişmesini sağla:** İlk kodu üretmekle yetinme; oyun sonuçlarına göre yeni adaylar üret, değerlendir ve seç. Genetik algoritmalar/evrimsel optimizasyon olası yöntemler.
3. **İnsan açıklaması gerçekten gerekli mi, test et:** Aynı iteratif sistemi yalnızca simülasyon geri bildirimiyle çalıştır; insan gösterimi/gerekçesiyle çalışan sürümle adil biçimde karşılaştır.

**Aşamalı beklenti:** Az sayıda açıklamalı insan hamlesinin ajanı **hızla insan seviyesine yaklaştırabileceği** hipotezini test etmek. Ardından o seviyenin ötesine geçmek için iteratif optimizasyonu incelemek. İnsan seviyesine ulaşmak **ön koşul veya garanti değil**; evrimsel optimizasyon ilk sürümden itibaren uygulanabilir.

# 2. Araştırma soruları ve hipotezler

**Ana araştırma sorusu:** *Do human action rationales accelerate the discovery and iterative improvement of game-playing heuristics compared with autonomous optimization using simulation feedback alone?*

Türkçesi: **İnsanların hamle tercihleri ve gerekçeleri, yalnızca simülasyon geri bildirimiyle çalışan otonom optimizasyona kıyasla daha hızlı veya daha iyi Match-3 stratejileri bulmayı sağlıyor mu?**

**Alt sorular:**

1. İnsan tercihleri, rule-based scoring fonksiyonunun ağırlıklarını az veriyle iyileştirebilir mi?
2. Doğal dil gerekçeleri, **yalnızca hamle kayıtlarının** sağlamadığı yeni özellikler, koşullu kurallar veya stratejiler ekliyor mu?
3. LLM/evrimsel sistem, insan açıklaması **olmadan** da performansını iteratif olarak artırabiliyor mu?
4. İnsan rehberliği **başlangıç hızını**, nihai performansı veya görülmemiş seviyelere genellemeyi değiştiriyor mu?
5. Ağırlık optimizasyonu yeterli mi; yoksa LLM'in kodun yapısını (özellikler/kurallar) değiştirmesi ek fayda sağlıyor mu?

**Hipotezler (sonuç değil):**

- **H1:** İnsan hamleleri ve gerekçeleri, sınırlı veriyle başlangıç ajanını insan performansına yaklaştırabilir.
- **H2:** İnsan gerekçeleri, action-only gösterimlere göre ek stratejik bilgi sağlayabilir.
- **H3:** İnsan açıklaması olmadan evrimsel/LLM tabanlı kod optimizasyonu da güçlü ajanlar geliştirebilir; insan rehberliğinin asıl katkısı **erken aşamada daha hızlı iyileşme** olabilir.
- **H4:** İnsan katkısı, yeterli optimizasyon bütçesinde azalabilir veya hiç ortaya çıkmayabilir. Negatif sonuç da geçerli bir araştırma bulgusudur.

**İki farklı bütçe kavramını ayır:** (a) *heuristic discovery / training* sırasında test edilen aday sayısı ve oyun sayısı; (b) ajan oynarken *move selection / search* için kullanılan rollout sayısı. **Birincisi bu sürümde öncelikli**, ikincisi zaman kalırsa ek deney.

# 3. Yöntem ve sistem tasarımı

## 3.1. İnsan hamlesi ve gerekçe verisi

Her örnekte mümkün olduğunca şunları kaydet:

- Hamle öncesi gözlemlenebilir oyun durumu (board, hedefler, kalan hamle, engeller, booster'lar).
- Geçerli hamleler, insanın seçtiği hamle ve **hamleyi neden seçtiğine ilişkin doğal dil açıklaması**.
- Aynı durumdaki mevcut rule-based ajanın önerdiği hamle ve her adayın feature/score dökümü.
- Gerçekleşen geçiş, oyun sonunda kazanma/kaybetme ve hedef ilerlemesi.

**Örnek:** 8 hamle kalmışken insan doğrudan 3 taş temizlemek yerine gelecekte hedeflere erişim sağlayacak booster hamlesini seçiyor; gerekçe: “Şimdi daha az taş temizliyor ama sonraki hamlelerde iki engeli birlikte kaldırabilirim.”

Pilot: **20–30 açıklamalı karar**; işe yararsa yaklaşık **100–150** karara genişletme (kesin veri yeterliliği değil, plan). Gerekçeler mümkünse **sonuç görülmeden** kaydedilmeli. Aynı insanın oyun performansı da ayrı bir **human baseline** olarak ölçülmeli.

## 3.2. Başlangıç rule-based scoring

Oyun motoru legal hamleleri üretir. Bot her hamleyi bir feature vektörüyle değerlendirir:

```text
score(s, a) = w_clear   * immediate_clears(s, a)
            + w_goal    * objective_progress(s, a)
            + w_booster * booster_creation(s, a)
            + w_setup   * future_setup_potential(s, a)
            - w_risk    * risk_or_resource_cost(s, a)
```

Bu fonksiyon **örnektir**; özelliklerin oyun motorunda güvenilir ve ucuz hesaplanabildiği doğrulanmalı. Bazı özellikler state'e bağlı ağırlıklarla veya koşullu kurallarla daha iyi ifade edilebilir.

### İnsan tercihiyle ağırlık güncelleme

İnsan `a_h` hamlesini, mevcut botun `a_b` hamlesi yerine seçtiğinde, amaç insan hamlesini **göreli olarak daha yüksek skorlayacak** bir güncelleme yapmak. Lineer scoring için örnek bir preference-learning güncellemesi:

```text
w <- w + eta * (features(s, a_h) - features(s, a_b))
```

Bu, perceptron/ranking tarzı **olası bir başlangıç yöntemi**; doğrudan seçilmeyen hamlenin *tüm* ağırlıklarını düşürmek doğru değildir. İnsan seçiminin her zaman optimal olduğu varsayılmamalı. İnsan gerekçeleri hangi feature'ın eksik, yanlış ağırlıklı veya hangi koşulda önemli olduğunu anlamaya yardım edebilir.

**Önemli ayrım:** Yalnızca insan hamlelerini taklit etmek, oyun performansını garanti etmez. **Human-action agreement** (insan hamlesiyle eşleşme) ile **win rate / level completion** ayrı ölçülmeli.

## 3.3. LLM'in rolü: gerekçeden kural ve kod üretimi

LLM'e `(state, chosen action, rejected bot action, scoring breakdown, human rationale)` örnekleri verilir. LLM:

- Var olan feature'ların veya ağırlıkların neden yanlış tercih ürettiğini yorumlayabilir.
- Yeni scoring özellikleri veya koşullu stratejiler önerebilir (ör. az hamle kaldığında hedef önceliğini artır).
- Sınırlı bir `evaluate_move(state, action)` arayüzüne uyan çalıştırılabilir kod üretebilir.
- Aday kodu testlerden geçmezse düzeltme önerebilir.

**Ana tercih:** Her hamlede LLM çağırmak yerine LLM'in **çalıştırılabilir scoring kodunu üretmesi**; ajan binlerce hamleyi API çağrısı olmadan oynar. Doğal dil skill'lerini doğrudan her hamlede kullanan LLM ajanı alternatif/pilot olarak kalır.

## 3.4. İteratif iyileştirme: evrimsel optimizasyon

Danışmanın önerdiği ana ekleme, kod üretiminden sonra **değerlendirme ve evrim döngüsü** kurulması:

```text
Initial heuristic(s)
        ↓
Candidate population
        ↓
Mutation / recombination (numeric GA or LLM code edits)
        ↓
Compile + validity tests
        ↓
Match-3 episodes on training seeds → fitness
        ↓
Selection + elitism
        ↺ next generation
        ↓
Final evaluation on held-out levels/seeds
```

**İki farklı evrim seçeneği:**

| Seçenek | Ne evrimleşir? | Avantaj | Sınır |
|---|---|---|---|
| **Klasik GA / evolutionary search** | Sabit feature'ların ağırlıkları `w` | Hızlı, ucuz, net baseline | Yeni özellik/strateji keşfedemez |
| **LLM-guided program evolution** | Scoring kodu, feature'lar, koşullu kurallar | Yeni stratejik yapı keşfedebilir | Kod doğrulama, güvenlik ve maliyet zorlaşır |

**Önerilen sırayla uygulama:** Önce **sabit feature + ağırlık optimizasyonu** ile çalışan döngü kur. Sonra aynı evaluator üzerinde **LLM kod mutasyonu** ekle. Klasik GA'yı ve LLM program evrimini aynı yöntemmiş gibi sunma: kod mutasyonu, seçilim ve popülasyon mekanizması ayrıca tanımlanmalı.

**Fitness:** Örneğin çok sayıda level/seed üzerinde ortalama kazanma oranı, hedef ilerlemesi ve kalan hamle. Az sayıda seed'e overfit olmaması için training, validation ve test bölümleri ayrı tutulmalı; mümkünse adayları ortak seed setlerinde karşılaştır.

## 3.5. İnsan bilgisinin optimizasyona hangi aşamada verileceği

**A — Initial guidance (öncelikli deney):** İnsan hamleleri/gerekçeleriyle başlangıç scoring kodu veya ağırlıkları geliştirilir; daha sonra her iki koşul da **aynı otonom evrimsel döngüyle** devam eder. Bu, insan bilgisinin daha iyi bir başlangıç ve daha hızlı öğrenme sağlayıp sağlamadığını ölçer.

**B — Continuous guidance (opsiyonel):** İnsan gerekçelerinden çıkarılan prensipler her nesilde LLM mutasyonlarına verilir. Bu, insan rehberliğinin optimizasyon boyunca sürmesinin katkısını test eder; fakat farklı prompt/token maliyetlerini eşitlemek gerekir.

**Kontrol:** İnsan açıklaması olmayan kol da aynı oyun kurallarını, test sonuçlarını, aday sayısını ve karşılaştırılabilir LLM bütçesini almalı. İnsan verisinin toplanma maliyeti ayrıca raporlanabilir.

# 4. Baseline'lar, deneyler ve metrikler

## 4.1. Önerilen baseline / ablation tablosu

| Ajan / koşul | İnsan hamlesi | İnsan gerekçesi | İteratif optimizasyon | Ne ölçer? |
|---|---|---|---|---|
| **Random / greedy** | Hayır | Hayır | Hayır | Teknik alt sınır |
| **Handcrafted rule-based** | Hayır | Hayır | Hayır | Başlangıç scoring baseline'ı |
| **Human-level reference** | İnsan oyuncu | İnsan oyuncu | Hayır | İnsan seviyesine ulaşma iddiası |
| **Action-only preference fitting** | Evet | Hayır | İsteğe bağlı | Yalnızca hamle tercihinden öğrenme |
| **LLM initial heuristic** | Hayır | Hayır | Hayır | Tek seferlik kod üretimi |
| **Autonomous evolution** | Hayır | Hayır | **Evet** | İnsan olmadan kendi kendine gelişme |
| **Human-guided evolution** | Evet | Evet | **Evet** | İnsan bilgisinin ek katkısı |
| **Rationale-only increment (ablation)** | Evet | Evet | Aynı | Aynı insan hamlelerine açıklama eklemenin marjinal etkisi |

**En kritik karşılaştırmalar:**

1. **Human actions vs. human actions + rationales:** Doğal dil gerekçesi gerçekten ek bilgi sağlıyor mu?
2. **Autonomous evolution vs. human-guided evolution:** İnsan verisi olmadan aynı performansa ne kadar sürede ulaşılıyor?
3. **Initial heuristic vs. evolved heuristic:** İteratif optimizasyon kendi başına ne kadar fayda sağlıyor?
4. **Human baseline vs. ajan:** İnsan seviyesine ulaşma beklentisi gerçekleşiyor mu?

**Minimum uygulanabilir deney:** (i) greedy/handcrafted, (ii) human-action-informed scoring, (iii) autonomous evolution, (iv) human-guided evolution. Mümkünse açıklama etkisini izole etmek için **action-only vs. action+rationale** karşılaştırması eklenmeli. Tüm koşulları bir ayda eşit kapsamda uygulamak zorunlu değil.

## 4.2. Ölçümler

- **Oyun başarısı:** Level completion/win rate, kalan hamle, hedef ilerlemesi, farklı mekaniklerde başarı.
- **İnsan seviyesi:** Aynı level dağılımında ve mümkün olduğunca benzer koşullarda insan oyuncunun başarı oranı; botun insan hamlesiyle eşleşme oranından ayrı.
- **İyileşme hızı:** Fitness vs. değerlendirilen aday sayısı, oyun sayısı, generation ve LLM token bütçesi. Yalnızca final skoruna bakma.
- **Genelleme:** Training'de görülmeyen seed/level/mekanik kombinasyonları, tekrarlar ve mümkünse güven aralıkları.
- **Maliyet:** Simülasyon süresi, LLM çağrısı, token, başarısız/geçersiz kod oranı.
- **Opsiyonel:** Hamle başına farklı rollout/search bütçelerinde aynı heuristikleri kıyasla; bu deney **evolution bütçesinden ayrı** tutulmalı.

**Geçerlilik:** Test seed'leri optimizasyonda kullanılmamalı. Yeni taşların gelecekteki gerçek RNG sonuçlarını ajan önceden görmemeli. İnsan açıklamaları hamle sonucu görüldükten sonra geriye dönük uydurulmasın. İnsan seçiminin her zaman doğru olduğu varsayılmasın.

# 5. Araştırılan oyun ortamları

## Clash Royale — RoyaleGym

Repo: https://github.com/RoyaleGym/RoyaleGym

Python/Gymnasium ve PettingZoo arayüzleri, kural tabanlı botlar, deterministik seed, otomatik maç değerlendirme ve replay kaydı bulunuyor. RoyaleGym dokümanı, yaklaşık 252.000 gerçek maçlık IL_Replay kümesinden yararlanabildiğini açıklıyor.

Veri: https://huggingface.co/datasets/VanguardX101/IL_Replay

Güçlü yanı derin strateji (elixir, koridor, kart döngüsü); zayıf yanı gerçek zamanlı oynanış nedeniyle insanların hamlelerini açıklayarak etiketlemesinin zor olması ve yerleşik insan oynama arayüzünün bulunmaması.

## Match-3 — seçilen başlangıç oyunu

**İlk uygulama Match-3 üzerinde yapılacak.** Sıra tabanlı karar verme, board matrisi, hedef/engel/booster çeşitliliği ve hamle öncesinde açıklama yazabilme açısından uygun. Oyun seçimi kesinleşti; hangi açık kaynak motorun kullanılacağı ve değerlendirme API’si henüz kesin değil.

| **Aday**                             | **Güçlü yön**                                 | **Temel sınırlama**                                 |
|--------------------------------------|-----------------------------------------------|-----------------------------------------------------|
| Candy Match / thefcan                | 120 seviye, zengin engeller, ayrı C# çekirdek | Çalıştırma ve lisans izni doğrulanmalı              |
| Unity Game Simulation Match-3 Sample | Elle oynama, greedy bot, basit Unity kodu     | 5 hazır seviye; simülasyon entegrasyonu kısmen TODO |
| Match3Solver                         | Python/Gymnasium, bot/otomatik test altyapısı | İnsan veri toplama arayüzü sınırlı                  |
| Unity ML-Agents Match-3              | Standart RL API ve baseline’lar               | İnsan oynama arayüzü örnekte hazır değil            |

Kaynaklar: https://github.com/thefcan/unity-match3 ; https://github.com/Unity-Technologies/Game-Simulation-Match-3-Sample ; https://github.com/Jonathan-R-Diaz/Match3Solver ; https://unity-technologies.github.io/ml-agents/Integrations-Match3/

## Diğer pilot benchmark’lar

2048, Tetris, Minesweeper, Connect Four, Battleship, MiniGrid ve küçük sıra tabanlı taktik oyunları değerlendirildi. Basit oyunlar hızlı pilot için uygun; ancak LLM’in klasik oyun stratejilerini önceden biliyor olması insan gerekçelerinin ek katkısını gizleyebilir. Özellikle satranç/Connect Four gibi güçlü çözücülü oyunlar ana araştırma için daha az çekici.

## Oyun seçimiyle ilgili son değerlendirme

**Tetris**, elle yazılmış ve optimize edilmiş scoring fonksiyonlarının tarihsel başarısını göstermek için yararlı bir örnektir; ancak projemizin hedefini doğrudan kanıtlayan benchmark değildir. Tetris'te kısa vadeli yerleşim etkileri görece kolay değerlendirilebilir ve çok güçlü klasik ajanlar vardır. Bu yüzden insan açıklamalarının değeri orada daha sınırlı çıkabilir.

**Match-3**, açıklamalı gösterim toplamak için seçilen başlangıç ortamı: sıra tabanlı, etkileşimli ve çok farklı hedef/engel/booster durumları üretilebilir. Rastgele taş düşüşü uzun vadeli aramayı belirsiz kılar; buna rağmen simülasyon ve search mümkündür.

**Clash Royale** daha zengin stratejik kararlar ve rakibe karşı adaptasyon içerir. Ancak gerçek zamanlı insan gerekçesi etiketleme, observation tasarımı ve simülatör-gerçek oyun farkı bakımından yüksek entegrasyon maliyetine sahiptir.

**Karar:** Başlangıç oyunu Match-3; kısa teknik doğrulama için küçük bir level subset'i. Projenin başarısı başka oyunda benchmark rekoru kırmak değildir.

# 6. İlgili akademik çalışmalar

### 1. Learning to Play Imperfect-Information Games by Imitating an Oracle Planner

Aalto / IEEE Transactions on Games, 2022 — Clash Royale ve Pommerman’da bir planlayıcının davranışlarından politika öğrenimi.

https://research.aalto.fi/en/publications/learning-to-play-imperfect-information-games-by-imitating-an-orac/

### 2. Few-shot Bayesian Imitation Learning with Policies as Logic over Programs

Silver ve diğerleri, 2019 — Az gösterimden mantıksal/programatik karar kuralları öğrenme.

https://arxiv.org/abs/1904.06317

### 3. Learning Web-based Procedures by Reasoning over Explanations and Demonstrations in Context

ACL 2020 — Doğal dil açıklaması + gösterim üzerinden tekrar kullanılabilir prosedür öğrenimi.

https://aclanthology.org/2020.acl-main.684/

### 4. Teaching Robots with Show and Tell

CoRL 2025 — İnsan gösterimi ve sözlü açıklamalardan çalıştırılabilir robot programları.

https://proceedings.mlr.press/v270/murray25a.html

### 5. Learning Game-Playing Agents with Generative Code Optimization

2025 — Oyun trace’leriyle LLM’in programatik politika geliştirmesi.

https://arxiv.org/abs/2508.19506

### 6. Combining Code Generating Large Language Models and Self-Play to Iteratively Refine Strategies in Games

IJCAI 2025 — Checkers üzerinde LLM’in kod yazıp self-play ile iyileştirmesi.

https://www.ijcai.org/proceedings/2025/1249

### 7. Code as Policies

Google Research / ICRA 2023 — Doğal dilden yürütülebilir kontrol kodu üretimi.

https://code-as-policies.github.io/

### 8. DeL-TaCo

ICLR 2023 — Robot öğrenmesinde gösterim ve dilsel talimatların birleşimi.

https://deltaco-robot.github.io/

### 9. Mathematical Discoveries from Program Search with Large Language Models (FunSearch)

Google DeepMind / Nature 2024 — LLM'in sabit bir algoritmik çerçeve içinde değerlendirme/öncelik fonksiyonları üretmesi ve bu fonksiyonların çok sayıda otomatik deneyle seçilmesi. **Önemli ayrım:** İyileşme sadece kodu LLM'in yazmasından değil, arama ve test döngüsünden kaynaklanır.

https://www.nature.com/articles/s41586-023-06924-6

### 10. Evolution of Heuristics (EoH)

ICML 2024 — Heuristic tasarımında doğal dil fikirlerinin ve çalıştırılabilir kodun birlikte üretilip evrimsel değerlendirme ile geliştirilmesi. İnsan gerekçelerinin başlangıç fikirleri olarak kullanılması için güçlü bir yöntemsel referans.

https://proceedings.mlr.press/v235/liu24bs.html

### 11. Klasik oyun heuristikleri: Tetris ve 2048

Dellacherie/BCTS gibi Tetris ajanları ile Expectimax kullanan 2048 ajanları, küçük sayıda anlamlı elle tasarlanmış özelliğin **arama ve/veya ağırlık optimizasyonu** ile çok güçlü davranışlar verebileceğini gösteren motivasyon örnekleridir. Tetris'teki *yüz binlerce satır*, kod uzunluğu değil, temizlenen **oyun satırı** sayısıdır; farklı Tetris kural setlerinden gelen sonuçlar doğrudan karşılaştırılmamalıdır.

2048 örneği: https://github.com/nneonneo/2048-ai

Literatür yorumu: Demonstration learning, dil ile öğrenme, program sentezi ve LLM strateji optimizasyonu ayrı ayrı çalışılmıştır. Çalışmamızın olası katkısı, insan gerekçelerinin **LLM tarafından keşfedilen heuristic fonksiyonlara** ve özellikle **sınırlı simülasyon bütçesinde** elde edilen performansa ölçülebilir etkisini izole etmektir. Doğrudan LLM+skill yaklaşımı alternatif deney olarak kalır. Yöntemin tamamen yeni olduğu henüz iddia edilmemektedir.

# 7. Bilimsel ve teknik riskler

| Risk | Önlem / değerlendirme |
|---|---|
| İnsan hamlesini taklit etmek oyun kazanmayı artırmayabilir | Human-action agreement ve win rate'i ayrı raporla |
| İnsan açıklamaları yanlış, muğlak veya zaten bilinen kurallar olabilir | Gerekçeleri sonuçtan önce topla; action-only ablation yap |
| İnsan seviyesine az örnekle ulaşılamayabilir | Bunu hipotez olarak sun; negatif sonucu analiz et |
| Baseline fazla zayıf seçilebilir | Greedy yanında handcrafted ve mümkünse optimized-weight baseline kullan |
| Evrim belirli seviyelere overfit olabilir | Ayrı training/validation/test level ve seed kümeleri kullan |
| Kod üreten LLM geçersiz veya güvensiz kod yazabilir | Dar API, statik kontroller, izole çalıştırma, timeout, otomatik test |
| İnsan ve autonomous kolları farklı bütçeler kullanabilir | Aday, oyun, token ve simülasyon bütçelerini eşitle veya ayrı raporla |
| Oyun motoru / UI entegrasyonu uzayabilir | Önce headless simülasyon + bot + metrikler; UI sonra |
| Rastgele taşları önceden bilme nedeniyle haksız avantaj | Ajanın yalnızca gözlemlenebilir bilgiyi kullanmasını sağla |
| Veri tek kişiden gelirse genelleme sınırlı olabilir | Sınırlılığı raporla; mümkünse ikinci oyuncu |

# 8. Uygulama planı (öncelik sırasıyla)

## Aşama 1 — Match-3 motoru ve baseline

- Headless olarak oyun çalıştırılabilen, geçerli hamleleri ve sonucu döndüren bir Match-3 motoru seç.
- Random/greedy ve en az bir handcrafted scoring botu çalıştır.
- Aynı level/seed koşullarında **insan performansını** ve bot performansını ölçmeye başla.
- Hamle öncesi state, legal actions, bot skorları, insan aksiyonu ve gerekçesini kaydeden veri formatını belirle.

**Çıkış koşulu:** Otomatik oyun değerlendirmesi ve karşılaştırılabilir baseline mevcut.

## Aşama 2 — İnsan tercihleriyle scoring iyileştirme

- 20–30 açıklamalı insan kararı topla.
- Rule-based botun önerisi ile insanın seçimi arasındaki farkları kaydet.
- İlk olarak basit bir preference/ranking ağırlık güncellemesi dene.
- LLM'e gerekçeleri yorumlatıp yeni feature/koşullu kural önert; action-only sürümle kıyasla.
- İnsan seviyesine yaklaşma hızını ve **gerçek oyun performansını** ayrı ölç.

**Çıkış koşulu:** İnsan verisi scoring'i değiştirebiliyor; etkisi ölçülüyor.

## Aşama 3 — İteratif / evrimsel optimizasyon

- Aday heuristik popülasyonu, fitness evaluator, selection ve mutation döngüsünü kur.
- Önce ağırlık optimizasyonunu çalıştır; sonra zaman kalırsa LLM ile kod mutasyonunu ekle.
- Aynı evrimsel döngüyü **insan rehberli başlangıç** ve **insan açıklamasız başlangıç** için çalıştır.
- Fitness vs. evaluation budget eğrilerini çıkar; en iyi ajanları görülmemiş level'larda test et.

**Çıkış koşulu:** İnsan açıklaması olmadan kendi kendine gelişebilen sistem ve insan rehberliğiyle adil karşılaştırma mevcut.

## Aşama 4 — Zaman kalırsa

- İnsan açıklamalarını her nesilde tekrar veren continuous-guidance sürümünü test et.
- LLM kod mutasyonunu klasik ağırlık GA'sıyla karşılaştır.
- Farklı hamle başına search bütçeleriyle test yap.
- İkinci insan oyuncu veya farklı mekanik/level ailesinde genelleme deneyi ekle.

# 9. Açık kararlar ve sonraki görüşme için sorular

1. **Match-3 motoru:** Hangi repo hem hızlı headless simulation hem insan oynama/veri toplama sunuyor?
2. **Baseline:** Mevcut greedy/heuristic bot yeterli mi; optimized handcrafted baseline zorunlu mu?
3. **İlk öğrenme yöntemi:** Preference-based weight update mi, doğrudan LLM ile scoring kodu mu?
4. **Evolution:** Sabit özellikler üzerinde GA mı, LLM kod mutasyonu mu, yoksa aşamalı ikisi mi?
5. **Human-guidance protokolü:** İnsan açıklamaları yalnızca başlangıçta mı yoksa her nesilde mi verilecek?
6. **Başarı ölçütü:** “İnsan seviyesine hızlı ulaşma” için kaç level ve kaç insan oyunu yeterli sayılacak?
7. **Bütçe:** Kaç aday heuristic, kaç seed ve kaç LLM çağrısı gerçekçi?

# 10. Güncel karar özeti

**Kesinleşen:**

- İlk oyun **Match-3**.
- İnsan hamlesi **ve hamleyi neden yaptığı** temel veri kaynakları.
- Rule-based scoring fonksiyonunun **insan tercihine göre ağırlık güncellemesi** önemli başlangıç mekanizması.
- **İteratif kod/heuristic iyileştirme** ve **insan açıklaması olmadan autonomous optimization** danışmanın özellikle vurguladığı deney yönleri.

**Henüz kesinleşmeyen:** Oyun motoru/repo, kesin baseline, GA ile yalnızca weight tuning mi yoksa LLM program evolution mı yapılacağı, insan açıklamasının her iterasyonda kullanılıp kullanılmayacağı.

**Önerilen ana sistem:**

```text
Match-3 environment + baseline scoring bot
                  ↓
Human (state, chosen action, why) demonstrations
                  ↓
Preference-based weight update + LLM rule/feature proposals
                  ↓
Executable scoring heuristic
                  ↓
Simulation → fitness → evolutionary improvement
                  ↓
Compare autonomous vs. human-guided optimization
                  ↓
Held-out evaluation vs. human and algorithmic baselines
```

**Araştırmanın başarısı**, insan açıklamalarının mutlaka daha iyi sonuç vermesine veya insan seviyesine mutlaka ulaşılmasına bağlı değil. Ölçülebilir karşılaştırma, kontrollü bütçe, genelleme ve gerekirse başarısızlık nedenlerinin analizi temel çıktılar.

---

*Bu belge 9 Kasım 2026 danışman görüşmesi ve son proje kararlarına göre güncellenmiştir. Repo özellikleri, lisanslar ve makalelerdeki sayısal başarı iddiaları uygulama/nihai rapor öncesinde birincil kaynaklardan doğrulanmalıdır.*
