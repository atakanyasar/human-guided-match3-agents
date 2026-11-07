"""Local UI/API server, using only the Python standard library."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit
from uuid import uuid4

from match3 import Match3
from agent import recommend
import reasons

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'episodes'
SESSIONS={}


def now():
    return datetime.now(timezone.utc).isoformat()


class Session:
    """Game-independent snapshots and decision recording."""
    def __init__(self,environment,seed,agent=recommend):
        self.agent=agent
        self.environment=environment
        self.seed=str(seed)
        self.index=0
        environment.reset(self.seed)
        self.episode={'schemaVersion':1,'episodeId':uuid4().hex,'startedAt':now(),
                      'initial':self.snapshot(),'decisions':[]}

    def snapshot(self):
        return deepcopy({'environment':self.environment.metadata,'seed':self.seed,
                         'step':self.index,'observation':self.environment.observe(),
                         'legalActions':self.environment.legal_actions(),
                         'outcome':self.environment.outcome(),
                         'agent':self.agent(self.environment) if self.agent else None})

    def commit(self,body):
        note=body.get('rationale','')
        chosen=body.get('selectedReasons',[])
        if (not isinstance(note,str) or len(note)>10000 or not isinstance(chosen,list)
                or len(chosen)>50 or any(not isinstance(o,dict) or
                    not all(isinstance(o.get(k),str) for k in ('id','text','source')) or
                    not o['text'].strip() or len(o['text'])>1000 or o['source'] not in ('preset','custom') for o in chosen)):
            return {'ok':False,'message':'Geçersiz gerekçe bilgisi.'}
        rationale='\n'.join([o['text'].strip() for o in chosen]+([note.strip()] if note.strip() else []))
        if not rationale:
            return {'ok':False,'message':'En az bir sebep seç veya kendi gerekçeni yaz.'}
        if type(body.get('expectedStep')) is not int or body['expectedStep']!=self.index:
            return {'ok':False,'message':'Oyun durumu değişti. Sayfayı yenileyip yeniden dene.'}
        annotations=body.get('rejectedAlternatives',[])
        if not isinstance(annotations,list) or len(annotations)>3:
            return {'ok':False,'message':'Geçersiz alternatif etiketleri.'}
        before=self.snapshot()
        verified=[]
        for annotation in annotations:
            if not isinstance(annotation,dict):
                return {'ok':False,'message':'Geçersiz alternatif etiketi.'}
            match=next((item for item in (before.get('agent') or {}).get('ranking',[]) if item['action']==annotation.get('action')),None)
            labels=annotation.get('reasons',[])
            note=annotation.get('note','')
            if (match is None or match['action']==body.get('action') or not isinstance(labels,list) or
                    any(not isinstance(label,str) or label not in reasons.REJECTION_OPTIONS for label in labels) or
                    not isinstance(note,str) or len(note)>10000):
                return {'ok':False,'message':'Geçersiz alternatif etiketi.'}
            if labels or note.strip():
                verified.append(dict(match,reasons=labels,note=note.strip()))
        backup=deepcopy(self.environment)
        # Capture the explanation before advancing the game.
        decision={'before':before,'action':deepcopy(body.get('action')),
                  'rationale':rationale,'rationaleInput':{'selectedReasons':deepcopy(chosen),'freeText':note.strip(),
                    'mode':'mixed' if chosen and note.strip() else 'selection' if chosen else 'free-text'},'context':deepcopy(body.get('context',{})),
                  'rejectedAlternatives':verified,'selectedAt':body.get('selectedAt'),'confirmedAt':now()}
        result=self.environment.step(decision['action'])
        if not result['ok']:
            return result
        self.index+=1
        transition={'schemaVersion':1,'before':before,'action':decision['action'],'after':self.snapshot()}
        self.episode['decisions'].append(dict(decision,transition=transition))
        try:
            DATA.mkdir(parents=True,exist_ok=True)
            path=DATA/(self.episode['episodeId']+'.json')
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(self.episode,ensure_ascii=False,indent=2),encoding='utf8')
            temp.replace(path)
        except OSError:
            self.environment=backup
            self.index-=1
            self.episode['decisions'].pop()
            return {'ok':False,'message':'Dosyaya kayıt yapılamadı; hamle uygulanmadı. Disk izinlerini kontrol et.'}
        return dict(result,persisted=True,snapshot=transition['after'])


def episodes():
    if not DATA.exists():
        return []
    return [json.loads(p.read_text(encoding='utf8')) for p in sorted(DATA.glob('*.json'))]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(ROOT/'match3'),**kwargs)

    def send_json(self,value,status=200):
        data=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/api/reasons':
            try:
                self.send_json({'options':reasons.options(),'rejectionOptions':reasons.REJECTION_OPTIONS})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'Gerekçe seçenekleri okunamadı.'},500)
        elif path=='/api/export':
            try:
                self.send_json({'schemaVersion':1,'exportedAt':now(),'episodes':episodes()})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'Kayıt dosyaları okunamadı.'},500)
        elif path=='/api/summary':
            try:
                data=episodes()
                self.send_json({'episodes':len(data),'decisions':sum(len(e['decisions']) for e in data)})
            except (OSError,ValueError,KeyError):
                self.send_json({'ok':False,'message':'Kayıt dosyaları okunamadı.'},500)
        elif path=='/' or path=='/index.html' or path in ('/app.js','/theme.css') or (path.startswith('/assets/') and path.endswith('.svg') and '..' not in path):
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        # Same-origin JSON only; the service binds to loopback.
        if self.headers.get('Origin') and self.headers['Origin']!='http://'+self.headers.get('Host',''):
            self.send_json({'ok':False,'message':'Geçersiz kaynak.'},403)
            return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>100000 or self.headers.get_content_type()!='application/json':
                raise ValueError()
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict):
                raise ValueError()
        except (ValueError,TypeError):
            self.send_json({'ok':False,'message':'Geçersiz JSON isteği.'},400)
            return
        path=urlsplit(self.path).path
        if path=='/api/reasons':
            try:
                item=reasons.add(body.get('text'))
                self.send_json({'ok':True,'option':item})
            except ValueError as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
            except OSError:
                self.send_json({'ok':False,'message':'Gerekçe seçeneği diske kaydedilemedi.'},500)
        elif path=='/api/start':
            seed=body.get('seed','pilot-001')
            if not isinstance(seed,str) or len(seed)>200:
                self.send_json({'ok':False,'message':'Geçersiz seed.'},400)
                return
            session=Session(Match3(),seed)
            sid=session.episode['episodeId']
            SESSIONS[sid]=session
            self.send_json({'ok':True,'sessionId':sid,'snapshot':session.snapshot()})
        elif path=='/api/step':
            sid=body.get('sessionId')
            session=SESSIONS.get(sid) if isinstance(sid,str) else None
            if session is None:
                self.send_json({'ok':False,'message':'Oturum bulunamadı. Bölümü yeniden başlat.'},404)
                return
            self.send_json(session.commit(body))
        else:
            self.send_error(404)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    print(f'Oyunu aç: http://127.0.0.1:{args.port}',flush=True)
    try:
        HTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
