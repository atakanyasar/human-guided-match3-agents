# CMPE492 — Araştırma Özeti (Güncellenmiş)

**Çalışma başlığı:** Human-Rationale-Guided Heuristic Discovery for Game Playing under Limited Simulation Budgets

**Alternatif:** Learning Reusable Game-Playing Skills from Human Action Rationales Using Large Language Models

Danışman görüşmesi için çalışma özeti • 7 Kasım 2026 • Karar aşamasındaki araştırma taslağı

**Durum:** Match-3 öncelikli aday; ana yöntem ve repo henüz kesinleştirilmedi. Son tartışmalarla birlikte sınırlı simülasyon bütçesi ve heuristik öğrenimi araştırma tasarımına eklendi.

**Kısa öneri:** Aynı oyun durumlarında ve eşit hesaplama bütçelerinde (1) klasik scoring/search, (2) LLM tarafından üretilen heuristic, (3) insan gerekçeleriyle yönlendirilmiş LLM heuristic yaklaşımlarını karşılaştırmak. Doğrudan skill kullanan LLM, daha küçük ölçekli bir alternatif deney olarak tutulabilir.

# 1. Projenin çıkış noktası

Önceki senior projede Unity ML-Agents üzerinde 2v2 voleybol için hierarchical reinforcement learning kullanıldı. Bir manager agent alt görevleri seçiyor, RL ile eğitilmiş subtask agent’ları görevleri gerçekleştiriyordu. Yeni çalışmada odak, klasik RL eğitimi yerine LLM ile stratejik bilgi edinme ve bu bilgiyi oyun kararlarında kullanma olarak değişiyor.

İlk yaklaşım, rule-based bir botun maç kayıtlarından elde edilen geri bildirimle LLM tarafından iteratif olarak iyileştirilmesiydi: bot oynar → hatalar analiz edilir → LLM kuralları/kodu değiştirir → aynı koşullarda yeniden değerlendirilir.

Daha sonra insanın sadece hangi hamleyi yaptığını değil, hamleyi neden seçtiğini de toplamanın araştırma açısından daha anlamlı olabileceği görüldü.

# 2. Araştırma sorusu ve güncel motivasyon

**Ana soru (güncellenmiş): Can human strategic explanations help LLMs discover better game-playing heuristics under limited simulation budgets?**

İnsan oyuncunun hamle gerekçelerinden çıkarılan stratejik bilgi, **aynı hesaplama/simülasyon bütçesiyle** çalışan oyun ajanlarının kararlarını iyileştirebilir mi?

**İkincil soru:** Do natural-language action rationales provide additional value beyond action-only demonstrations and simulation feedback?

Bu soruların ortaya çıkmasının nedeni, güçlü arama algoritmalarının birçok oyunda insan sezgilerini aşabilmesidir. Tetris gibi tam veya büyük ölçüde gözlemlenebilir ve sonuçları hızlı hesaplanan oyunlarda insan açıklamaları güçlü bir search algoritmasına ek fayda sağlamayabilir. **Match-3'te rastgele taş üretimi, farklı level hedefleri ve özel mekanikler; Clash Royale'de rakibin davranışı, zamanlama ve gizli bilgiler** kısa vadeli arama ile uzun vadeli stratejik değer arasındaki farkı daha belirgin kılabilir. Ancak iki oyun da simüle edilebilir; *simüle etmek imkânsız* demek doğru değildir.

Test edilecek alt sorular:

1. Açıklamalardan uygulanabilir, genellenebilir koşullu stratejiler veya scoring özellikleri çıkarılabilir mi?
2. Bu bilgi yalnızca hamle kayıtlarının ve LLM'in ön bilgisinin üzerine ek fayda sağlar mı?
3. Faydası **düşük simülasyon bütçesinde daha belirgin** olup bütçe arttıkça azalıyor mu?
4. LLM'in sıfırdan tasarladığı fonksiyon, elle yazılmış heuristic ve otomatik ağırlık optimizasyonu karşısında nasıl performans gösterir?
5. Farklı hedeflere ve daha önce görülmeyen level'lara genelleme var mı?

**Hipotez (kesin sonuç değil):** Stratejik açıklamalar, düşük arama bütçelerinde hamle sıralamasını ve durum değerlendirmesini iyileştirebilir; güçlü simülasyon/search bütçelerinde marjinal katkıları azalabilir. İyileşme görülmemesi de araştırmanın geçerli sonucudur.

# 3. Önerilen yöntem

## A. İnsan gösterimi ve gerekçe toplama

Oyuncu, etkileşimli puzzle/strateji oyununda hamle seçer. Oyun her karar için hamle öncesi state, legal action listesi, seçilen aksiyon, doğal dil gerekçesi, sonraki state ve bölüm sonucunu kaydeder.

**Match-3 örneği**

Durum: 8 hamle kalmış, iki engel temizlenmeli, booster kurulabilecek kombinasyon mevcut. Aksiyon: engeli hemen temizlemek yerine booster oluşturan hamle. Gerekçe: “Şimdi daha az ilerliyorum ama roketi sonraki hamlede birden fazla hedefe yöneltebilirim.”

Pilot aşamada 20–30 açıklamalı karar; doğrulanırsa 100–150 karar hedefleniyor. Gerekçeyi hamlenin sonucu görülmeden almak, geriye dönük gerekçelendirme yanlılığını azaltabilir.

## B. LLM ile stratejik skill çıkarımı

İnsan durum–aksiyon–gerekçe örnekleri toplu olarak modele verilir. Modelden tekil hamleleri ezberlemesi değil, genellenebilir koşullu karar prensipleri çıkarması istenir.

| **Skill**                | **Örnek prensip**                                                                                                      |
|--------------------------|------------------------------------------------------------------------------------------------------------------------|
| Delayed Reward Planning  | Hamle hakkı yeterliyse gelecekte güçlü kombinasyon yaratan hamleleri düşün; az kaldığında doğrudan hedefe öncelik ver. |
| Objective Prioritization | Anlık skordan çok bölümün hedeflerine katkıyı değerlendir.                                                             |
| Resource Conservation    | Booster’ları uygun fırsat oluşana kadar sakla.                                                                         |
| Board Restructuring      | Bir sonraki hamlelerde avantaj sağlayan tahta düzenlemelerini değerlendir.                                             |
| Risk Management          | Az hamle kalınca belirsiz getirili hamlelere daha az ağırlık ver.                                                      |
| Combo Planning           | Tek hamle yerine birkaç hamlelik kombinasyonları dikkate al.                                                           |

Skill’ler için uygulanma koşulu, davranış, istisna ve mümkünse karşı örnek tutulabilir. Böylece “uzun vadeli düşün” gibi muğlak önerilerden kaçınılır.

## C. Üç alternatif ajan mimarisi

**1. Doğrudan LLM + skill'ler (ilk fikir):** Güncel durum + geçerli aksiyonlar + çıkarılan stratejiler her hamlede modele verilir. En esnek seçenek; ancak büyük deneylerde API/latency maliyeti yüksektir ve güçlü arama tabanlı ajanlarla karşılaştırılması zor olabilir.

**2. LLM-generated scoring (güncel ana aday):** Oyun motoru geçerli hamleleri oluşturur. LLM yalnızca hamlelerin veya simülasyon sonrası durumların değerini hesaplayan küçük bir `evaluate(state, action)` fonksiyonu üretir. Aynı fonksiyon yüzlerce oyunda tekrar kullanılır; her hamlede LLM çağrısı gerekmez. İnsan açıklamaları fonksiyonun hangi özellikleri ve koşullu etkileşimleri değerlendireceğini yönlendirebilir.

**3. Human-guided search:** Aynı heuristic'i sınırlı budget'lı bir arama algoritmasının **move ordering**, yaprak durum değerlendirmesi veya arama bütçesi dağıtımında kullanmak. Bu yaklaşım daha güçlü olabilir, fakat adil karşılaştırma için her ajana aynı genişletilen düğüm / rollout / simülasyon çağrısı hakkı tanınmalıdır.

Basit bir scoring formu:

```text
score(s, a) = w_goal(s) * goal_progress(s, a)
            + w_combo(s) * future_combo_potential(s, a)
            + w_booster(s) * booster_value(s, a)
            - w_risk(s) * estimated_failure_risk(s, a)
```

Bu yalnızca taslak: özellikleri hesaplama maliyetini, rastgele sonuçların nasıl ele alındığını ve ağırlıkların nasıl öğrenildiğini test etmeden fonksiyonun iyi olduğu söylenemez. İnsan gerekçeleri *hangi özelliklerin ne zaman önemli olabileceğine* ilişkin hipotez sağlayabilir.

**Kapsam önerisi:** İlk sürümde tek adımlı scoring + mümkünse küçük sabit-budget search; doğrudan LLM karar vericiyi alternatif pilot olarak tut. Üç yöntemi birden tam ölçekte gerçekleştirmek zorunlu değil.

# 4. Deney tasarımı ve ölçümler (güncellendi)

## 4.1. Ana kontrol grupları

| Ajan | Kuruluşu | Ölçmek istediğimiz şey |
|---|---|---|
| Random / Greedy | Yalnızca mevcut durum veya anlık ödül | Teknik alt sınır |
| **Handcrafted scoring** | Önceden tanımlanmış birkaç özellik ve ağırlık | Klasik heuristic baseline |
| **Optimized handcrafted scoring** | Aynı özellikler; ağırlıklar grid/random/Bayesian search ile ayarlanır | LLM olmadan optimizasyonun katkısı |
| **LLM-generated scoring** | Oyun kuralları ve simülasyon geri bildirimiyle önerilen kod | Otomatik heuristic üretimi |
| **Rationale-guided LLM scoring** | Aynı üretim ve test bütçesi + insan açıklamaları | Gerekçelerin ek katkısı |

**En kritik karşılaştırma:** LLM-generated scoring ile rationale-guided LLM scoring. Klasik optimize edilmiş heuristic'e karşılaştırma, LLM'in sıradan parametre optimizasyonundan farklı bir katkı sağlayıp sağlamadığını gösterir.

**Opsiyonel ablation:** Doğrudan karar veren Base LLM / LLM + Action-Only Skills / LLM + Rationale-Based Skills. API bütçesi nedeniyle ana deneyden ayrı ve daha küçük tutulabilir.

## 4.2. Simülasyon bütçesi deneyi

Her ajan, örneğin *hamle başına* `B ∈ {0, 10, 50, 200}` simülasyon/rollout hakkıyla değerlendirilir (değerler environment'ın hızına göre belirlenecek). Aynı seed ve level dağılımı kullanılır. **Beklenen eğilim bir hipotezdir:** İnsan bilgisinin yardımı küçük B'de daha belirgin olabilir; bunun sonuçta doğrulanması gerekmez.

Bir heuristiği bulmak için harcanan **eğitim/evolution bütçesi** ile oynarken kullanılan **karar/search bütçesi** ayrı raporlanmalıdır. LLM çağrı sayısı, token, üretilen aday sayısı ve değerlendirilen oyun sayısı da eşitlenmeli veya açıkça belirtilmelidir.

## 4.3. Metrikler ve geçerlilik kontrolleri

- Win rate / level completion rate, ortalama kalan hamle, hedef ilerlemesi.
- Sabit bütçede başarı; başarıya karşı simülasyon sayısı eğrisi; aday heuristic başına kazanım.
- Değerlendirme süresi, API/token maliyeti, geçersiz aksiyon oranı.
- Görülmemiş level/seed ve mekanik kombinasyonlarına genelleme; mümkün olduğunca tekrarlı deney ve güven aralıkları.
- Rastgele yeni taşların **gelecekteki gerçek örneklerini peeking/leakage yoluyla kullanmama**: Simülasyon, normal oyuncuya açık olmayan rastgele sonuçları önceden bilmemelidir.
- İnsan açıklamalı ve açıklamasız koşullar için aynı eğitim örnekleri, aynı oyun kuralları ve karşılaştırılabilir kod üretim/test bütçesi.
- İnsan tarafından belirtilmeyen bir alternatif hamlenin mutlaka kötü olduğu varsayılmamalı; tercih öğrenmesi yapılırsa karşılaştırılan alternatifler ayrıca kaydedilmeli.

# 5. Araştırılan oyun ortamları

## Clash Royale — RoyaleGym

Repo: https://github.com/RoyaleGym/RoyaleGym

Python/Gymnasium ve PettingZoo arayüzleri, kural tabanlı botlar, deterministik seed, otomatik maç değerlendirme ve replay kaydı bulunuyor. RoyaleGym dokümanı, yaklaşık 252.000 gerçek maçlık IL_Replay kümesinden yararlanabildiğini açıklıyor.

Veri: https://huggingface.co/datasets/VanguardX101/IL_Replay

Güçlü yanı derin strateji (elixir, koridor, kart döngüsü); zayıf yanı gerçek zamanlı oynanış nedeniyle insanların hamlelerini açıklayarak etiketlemesinin zor olması ve yerleşik insan oynama arayüzünün bulunmaması.

## Match-3 — güncel ana tercih

Sıra tabanlı karar verme, board matrisi, hedef/engel/booster çeşitliliği ve hamle öncesinde açıklama yazabilme açısından daha uygun. Ancak oyun motoru ve değerlendirme API’si seçimi henüz kesin değil.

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

**Match-3**, açıklamalı gösterim toplamak için hâlâ en uygun seçim: sıra tabanlı, etkileşimli ve çok farklı hedef/engel/booster durumları üretilebilir. Rastgele taş düşüşü uzun vadeli aramayı belirsiz kılar; buna rağmen simülasyon ve search mümkündür.

**Clash Royale** daha zengin stratejik kararlar ve rakibe karşı adaptasyon içerir. Ancak gerçek zamanlı insan gerekçesi etiketleme, observation tasarımı ve simülatör-gerçek oyun farkı bakımından yüksek entegrasyon maliyetine sahiptir.

**Karar:** Ana hedef Match-3; kısa teknik doğrulama için küçük bir level subset'i. Projenin başarısı başka oyunda benchmark rekoru kırmak değildir.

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

| **Risk**                                               | **Azaltma yaklaşımı**                                  |
|--------------------------------------------------------|--------------------------------------------------------|
| LLM’in oyun stratejisini zaten biliyor olması          | Özgün level hedefleri; unseen-state değerlendirmesi    |
| İnsan gerekçelerinin yanlış/sonradan uydurulmuş olması | Aksiyondan önce etiketleme; karşı örnek analizi        |
| Gerekçelerin ek fayda getirmemesi                      | Action-only ablation ve başarısızlık analizi           |
| Skill’lerin fazla muğlak kalması                       | Uygulama koşulu, istisna ve öncelik belirtme           |
| Her hamlede LLM çağrısının pahalı olması               | Ana deneyde LLM-generated scoring; doğrudan karar ajanı yalnızca küçük pilot |
| Environment entegrasyonunun zaman alması               | Başlangıçta sade ve güvenilir oynanabilir oyun         |
| Verinin tek bir kişiden gelmesi                        | Sınırlılığı raporlama, mümkünse ikinci oyuncu          |

| Güçlü search baseline'ını geçememe | Sınırlı simülasyon bütçesinde faydayı ölç; güçlü baseline'ı geçmek zorunlu hedef değil |
| Simülasyon kaynaklı bilgi sızıntısı | RNG/seed yönetimi ve yalnızca gözlemlenebilir bilgi ile karar verme |
| Kod üreten LLM'in avantajını abartma | Eşit aday/test bütçesi; LLM'siz optimize edilmiş heuristic kontrolü |

# 8. Önerilen uygulama planı

## Aşama 1 — Oyun motoru ve adil baseline (minimum pilot)

- Match-3 ortamında insan oynama, state/action loglama ve deterministik test seed'lerini çalıştır.
- Basit greedy ve elle tasarlanmış scoring agent'larını ekle; aynı koşullarda birkaç test oyunu çalıştır.
- Mümkünse `evaluate(state, action)` veya `evaluate(next_state)` biçiminde dar bir politika arayüzü tanımla.
- 20–30 kısa insan gerekçeli karar topla; veri toplama işinin gerçekten sürdürülebilir olduğunu doğrula.

**Başarı koşulu:** İnsan ve bot aynı environment'da oynuyor; aynı seed'lerde karşılaştırılabilir sonuç alınıyor.

## Aşama 2 — LLM heuristic synthesis ve ablation

- Aynı kod arayüzüne uyan iki heuristic üret: (A) açıklamasız, (B) açıklamalı insan demonstrasyonlarıyla yönlendirilmiş.
- Kodları otomatik doğrula; başarısız adayları ele; az sayıda iterasyonla test geri bildirimi uygula.
- Aynı aday sayısı, oyun sayısı ve model bütçesiyle sonuçları karşılaştır.
- Vakit varsa el yapımı fonksiyonun ağırlıklarını random/Bayesian search ile optimize ederek ek baseline oluştur.

**Başarı koşulu:** LLM'in ürettiği politikalar oynayabiliyor; açıklamalı ve açıklamasız koşullar için ölçülebilir karşılaştırma var.

## Aşama 3 — Sınırlı search ve genelleme (zaman kalırsa)

- En az iki farklı simülasyon bütçesinde aynı heuristikleri dene.
- Eğitimde bulunmayan level/engel/hedef kombinasyonlarında test et.
- İnsan bilgisinin **hangi karar türlerinde işe yarayıp yaramadığını** niteliksel olarak incele.
- Opsiyonel olarak doğrudan LLM+skills politikasıyla küçük ölçekli karşılaştırma yap.

# 9. Danışmanla netleştirilecek kararlar

1. **Araştırma sorusu:** “Rationale-guided heuristic discovery under limited simulation budgets” yeterince net ve savunulabilir mi?
2. **Ana yöntem:** LLM-generated scoring mi, her hamlede çalışan LLM+skills mi? İlkini ana yöntem, ikincisini opsiyonel tutmak uygun mu?
3. **Environment:** Match-3 için hangi repo teknik/akademik açıdan uygun ve simülasyon bilgi sızıntısı nasıl engellenmeli?
4. **Baseline:** Greedy + handcrafted scoring + otomatik optimize edilmiş scoring yeterli mi?
5. **Ölçüm:** Sadece kazanma oranı değil, başarı–hesaplama bütçesi eğrisi ve unseen-level genelleme gerekli mi?
6. **Kapsam:** Yaklaşık bir ayda hangi deneyler zorunlu, hangileri opsiyonel tutulmalı?

# 10. Güncel karar ve öneri

**Önerilen ana hat:**

```text
Human Demonstrations + Natural-Language Rationales
                    ↓
           LLM Heuristic Synthesis
                    ↓
     Executable Move/State Scoring Function
                    ↓
    Fixed-Budget Search / Best Move Selection
                    ↓
      Simulation Feedback + Evaluation
```

**Ana oyun adayı Match-3.** Veri toplama açısından Clash Royale'den daha kolay, Tetris gibi klasik benchmark'lardan ise farklı hedef ve rastgelelik içeren bir karar problemi sunuyor. Buna rağmen Match-3'ün aramayla çözülemeyeceği varsayılmıyor. Tam tersine, **arama bütçesini kontrol ederek insan açıklamalarının marjinal faydası** test ediliyor.

**Alternatif hat:** İnsan açıklamaları → doğal dilde skill seti → LLM'in her hamlede karar vermesi. Yöntemsel olarak ilginç ancak büyük ölçekte API maliyetli; ana kapsamı riske atmamak için pilot/opsiyonel tutulması öneriliyor.

**Projenin başarı ölçütü**, insan açıklamalarının kesin olarak kazanma oranını yükseltmesi ya da güçlü mevcut algoritmaları geçmesi değildir. Başarı: güvenilir ortam, adil ablation, sınırlı hesaplama bütçesinde ölçülebilir karşılaştırma ve gerekirse negatif bulguların açıklanmasıdır.

---

*Bu belge danışman görüşmesi için güncel araştırma taslağıdır. Akademik kaynakların tam bibliyografik künyeleri, geçmiş sonuçların sayısal karşılaştırılabilirliği, repo sürümleri ve kullanım izinleri nihai rapor aşamasında doğrulanmalıdır.*
