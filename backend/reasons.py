"""Reusable explanation vocabulary, independent from the environment."""
import json
from pathlib import Path
from uuid import uuid4

PATH=Path(__file__).resolve().parents[1]/'data'/'reasons.json'


def options():
    custom=json.loads(PATH.read_text(encoding='utf8')) if PATH.exists() else []
    return custom


def add(text):
    if not isinstance(text,str) or not text.strip() or len(text.strip())>1000:
        raise ValueError('Enter a reason between 1 and 1000 characters.')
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
    'It contributes less to the level objective.',
    'It is less useful for reaching obstacles.',
    'It misses an opportunity to create or combine power-ups.',
    'It leaves a worse position for subsequent moves.',
    'It uses a power-up too early.',
    'It clears more tiles but is strategically weaker.',
    'Its payoff is uncertain or risky.',
    'I had not noticed this alternative.',
    'I consider the two moves equivalent.'
]
