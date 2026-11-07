"""Reusable explanation vocabulary, independent from the environment."""
import json
from pathlib import Path
from uuid import uuid4

PATH=Path(__file__).resolve().parents[1]/'data'/'reasons.json'
DEFAULTS=[
 ('objective','Bölüm hedefine doğrudan ilerlemek istiyorum.'),
 ('obstacle','Bir engeli temizlemek veya katmanını azaltmak istiyorum.'),
 ('create-special','Özel taş oluşturmak istiyorum.'),
 ('combine-special','Özel taşları birleştirmek istiyorum.'),
 ('prepare','Sonraki hamle için daha iyi bir durum hazırlamak istiyorum.'),
 ('cascade','Zincirleme eşleşme oluşturmayı hedefliyorum.'),
 ('preserve','Özel taşı daha iyi bir fırsat için saklamak istiyorum.'),
 ('limited-moves','Az hamle kaldığı için daha doğrudan sonuç almak istiyorum.'),
 ('explore','Sonucundan emin değilim; bu hamleyi denemek istiyorum.')]


def options():
    custom=json.loads(PATH.read_text(encoding='utf8')) if PATH.exists() else []
    return [{'id':key,'text':text,'source':'preset'} for key,text in DEFAULTS]+custom


def add(text):
    if not isinstance(text,str) or not text.strip() or len(text.strip())>1000:
        raise ValueError('1–1000 karakterlik bir gerekçe yaz.')
    text=text.strip()
    existing=options()
    match=next((o for o in existing if o['text'].casefold()==text.casefold()),None)
    if match:return match
    item={'id':uuid4().hex,'text':text,'source':'custom'}
    custom=[o for o in existing if o['source']=='custom']+[item]
    PATH.parent.mkdir(parents=True,exist_ok=True)
    temp=PATH.with_suffix('.tmp')
    temp.write_text(json.dumps(custom,ensure_ascii=False,indent=2),encoding='utf8')
    temp.replace(PATH)
    return item

REJECTION_OPTIONS=[
    'Bölüm hedefine daha az katkı sağlıyor.',
    'Engellere ulaşmak için daha az faydalı.',
    'Özel taş oluşturma veya birleştirme fırsatını kaçırıyor.',
    'Sonraki hamleleri daha kötü hale getiriyor.',
    'Özel taşı erken harcıyor.',
    'Daha fazla taş temizlese de stratejik olarak daha zayıf.',
    'Getirisi belirsiz veya riskli.',
    'Bu alternatifi fark etmemiştim.',
    'İki hamleyi eşdeğer görüyorum.'
]
