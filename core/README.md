# Ortak deney sözleşmesi

Ortak session/kayıt katmanı Python'a taşındı: `backend/server.py` içindeki `Session`.

Environment arayüzü:

- `metadata`: JSON uyumlu `id`, `version`, `rules`, `actionSchema`.
- `reset(seed)`: aynı sürüm/seed/aksiyon sırasıyla tekrarlanabilir başlangıç.
- `observe()`: yalnızca oyuncunun görebildiği, JSON uyumlu durum.
- `legal_actions()`: terminal durumda boş liste.
- `step(action)`: geçerliyse `{ok: True, ...}`; geçersizse durumu değiştirmeden `{ok: False, message: ...}`.
- `outcome()`: `terminated`, `success` (devam ederken None), `status`, oyuna özgü `metrics`.

Snapshot ve transition kopyalanır. Gerekçe environment adımından önce alınır. Dosya yazımı başarısızsa RNG dahil environment geri alınır. Yeni environment Python deepcopy ile kopyalanabilir olmalıdır. Skill'lerin oyunlar arasında doğrudan aktarılacağı varsayılmaz.
