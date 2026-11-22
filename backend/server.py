"""Local UI/API server, using only the Python standard library."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import RLock
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit, parse_qs
from uuid import uuid4

from match3 import Match3
from agents.match3.prior_v1.policy import recommend, create_policy
from agents.match3.registry import create_agent, agent_options, DEFAULT_AGENT
import reasons
import evaluation_results
import evaluation_replay
import human_review
from recording import compact_state, agent_config

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'episodes'
SESSIONS={}
STATE_LOCK=RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


class Session:
    """Game-independent snapshots and decision recording."""
    def __init__(self,environment,seed,agent=recommend):
        self.agent=create_policy() if agent is recommend else agent
        self.environment=environment
        self.seed=str(seed)
        self.index=0
        environment.reset(self.seed)
        initial=self.snapshot()
        self.episode={'schemaVersion':2,'episodeId':uuid4().hex,'startedAt':now(),
                      'environment':deepcopy(initial['environment']),'seed':self.seed,
                      'agentConfig':agent_config(initial['agent']), 'initialStateId':'s0',
                      'states':[compact_state(initial)],'decisions':[]}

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
            return {'ok':False,'message':'Invalid explanation data.'}
        rationale='\n'.join([o['text'].strip() for o in chosen]+([note.strip()] if note.strip() else []))
        if not rationale:
            return {'ok':False,'message':'Select at least one reason or write your own explanation.'}
        if type(body.get('expectedStep')) is not int or body['expectedStep']!=self.index:
            return {'ok':False,'message':'The game state has changed. Refresh the page and try again.'}
        annotations=body.get('rejectedAlternatives',[])
        if not isinstance(annotations,list) or len(annotations)>3:
            return {'ok':False,'message':'Invalid alternative annotations.'}
        before=self.snapshot()
        body=deepcopy(body)
        annotations=body.get('rejectedAlternatives',[])
        body['action']=self.environment.normalize_action(body.get('action'))
        for annotation in annotations:
            if isinstance(annotation,dict):annotation['action']=self.environment.normalize_action(annotation.get('action'))
        verified=[]
        for annotation in annotations:
            if not isinstance(annotation,dict):
                return {'ok':False,'message':'Invalid alternative annotation.'}
            match=next((item for item in (before.get('agent') or {}).get('ranking',[]) if item['action']==annotation.get('action')),None)
            labels=annotation.get('reasons',[])
            alternative_note=annotation.get('note','')
            if (match is None or match['action']==body.get('action') or not isinstance(labels,list) or
                    any(not isinstance(label,str) or label not in reasons.REJECTION_OPTIONS+[o['text'] for o in reasons.options()] for label in labels) or
                    not isinstance(alternative_note,str) or len(alternative_note)>10000):
                return {'ok':False,'message':'Invalid alternative annotation.'}
            if labels or alternative_note.strip():
                verified.append({'action':deepcopy(match['action']),'reasons':labels,'note':alternative_note.strip()})
        backup=deepcopy(self.environment)
        # Capture the explanation before advancing the game.
        decision={'beforeStateId':'s'+str(self.index),'afterStateId':'s'+str(self.index+1),'action':deepcopy(body.get('action')),
                  'rationale':rationale,'rationaleInput':{'selectedReasons':deepcopy(chosen),'freeText':note.strip(),
                    'mode':'mixed' if chosen and note.strip() else 'selection' if chosen else 'free-text'},'context':deepcopy(body.get('context',{})),
                  'rejectedAlternatives':verified,'selectedAt':body.get('selectedAt'),'confirmedAt':now()}
        result=self.environment.step(decision['action'])
        if not result['ok']:
            return result
        self.index+=1
        after=self.snapshot()
        self.episode['states'].append(compact_state(after))
        self.episode['decisions'].append(decision)
        try:
            DATA.mkdir(parents=True,exist_ok=True)
            path=DATA/(self.episode['episodeId']+'.json')
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(self.episode,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
            temp.replace(path)
        except OSError:
            self.environment=backup
            self.index-=1
            self.episode['decisions'].pop()
            self.episode['states'].pop()
            return {'ok':False,'message':'Could not save the file; the move was rolled back. Check disk permissions.'}
        saved_options=[]
        warning=None
        try:
            texts=[decision['rationaleInput']['freeText']]+[x['text'] for x in chosen]+[x['note'] for x in verified]
            for text in dict.fromkeys(texts):
                if text.strip():reasons.add(text)
            saved_options=reasons.options()
        except (OSError,ValueError):
            warning='Move saved, but could not save reusable explanations.'
        return dict(result,persisted=True,snapshot=after,reasonOptions=saved_options,reasonWarning=warning)


def episodes():
    if not DATA.exists():
        return []
    return [json.loads(p.read_text(encoding='utf8')) for p in sorted(DATA.glob('*.json'))]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,directory=str(ROOT/'match3'),**kwargs)

    def end_headers(self):
        # Prevent old HTML/JS from surviving across development restarts.
        self.send_header('Cache-Control','no-store')
        super().end_headers()

    def send_json(self,value,status=200):
        data=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/api/evaluations':
            try:
                run_id=parse_qs(urlsplit(self.path).query).get('run',[None])[0]
                self.send_json(evaluation_results.read_run(run_id) if run_id else {'runs':evaluation_results.runs()})
            except (OSError,ValueError) as exc:
                self.send_json({'ok':False,'message':'Cannot read evaluation results.'},404)
        elif path=='/api/reasons':
            try:
                self.send_json({'options':reasons.options(),'rejectionOptions':[o['text'] for o in reasons.options()]})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'Could not read reason options.'},500)
        elif path=='/api/human-episodes':
            self.send_json({'episodes':human_review.episodes()})
        elif path=='/api/export':
            try:
                self.send_json({'schemaVersion':2,'exportedAt':now(),'episodes':episodes()})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'Could not read record files.'},500)
        elif path=='/api/summary':
            try:
                data=episodes()
                self.send_json({'episodes':len(data),'decisions':sum(len(e['decisions']) for e in data)})
            except (OSError,ValueError,KeyError):
                self.send_json({'ok':False,'message':'Could not read record files.'},500)
        elif path=='/' or path=='/index.html' or path in ('/app.js','/theme.css','/results.html','/results.js','/results.css','/replay.js') or (path.startswith('/assets/') and path.endswith('.svg') and '..' not in path):
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        # Serialize mutations while allowing browsers to keep idle connections open.
        with STATE_LOCK:
            self.handle_post()

    def handle_post(self):
        # Same-origin JSON only; the service binds to loopback.
        if self.headers.get('Origin') and self.headers['Origin']!='http://'+self.headers.get('Host',''):
            self.send_json({'ok':False,'message':'Invalid origin.'},403)
            return
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>100000 or self.headers.get_content_type()!='application/json':
                raise ValueError()
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict):
                raise ValueError()
        except (ValueError,TypeError):
            self.send_json({'ok':False,'message':'Invalid JSON request.'},400)
            return
        path=urlsplit(self.path).path
        if path=='/api/replay':
            try:
                self.send_json(human_review.inspect(body) if 'humanEpisode' in body else evaluation_replay.inspect(body))
            except (OSError,ValueError,KeyError,TypeError,IndexError) as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
        elif path=='/api/export':
            try:
                payload={'schemaVersion':2,'exportedAt':now(),'episodes':episodes()}
                directory=ROOT/'output'/'exports'
                directory.mkdir(parents=True,exist_ok=True)
                filename='records-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'-'+uuid4().hex[:8]+'.json'
                target=directory/filename
                with target.open('x',encoding='utf8') as stream:
                    json.dump(payload,stream,ensure_ascii=False,separators=(',',':'))
                self.send_json({'ok':True,'path':str(target),'episodes':len(payload['episodes']),
                                'decisions':sum(len(e['decisions']) for e in payload['episodes'])})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'Could not save export to output/exports.'},500)
        elif path=='/api/reasons':
            try:
                item=reasons.add(body.get('text'))
                self.send_json({'ok':True,'option':item})
            except ValueError as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
            except OSError:
                self.send_json({'ok':False,'message':'Could not save the reason option to disk.'},500)
        elif path=='/api/start':
            seed=body.get('seed','pilot-001')
            if not isinstance(seed,str) or len(seed)>200:
                self.send_json({'ok':False,'message':'Invalid seed.'},400)
                return
            try:
                session=Session(Match3(body.get('levelId','candy-46-royal')),seed,
                                agent=create_agent(body.get('agentId',DEFAULT_AGENT)))
            except (OSError,ValueError) as exc:
                self.send_json({'ok':False,'message':'Invalid agent configuration: '+str(exc)},400)
                return
            sid=session.episode['episodeId']
            SESSIONS[sid]=session
            self.send_json({'ok':True,'sessionId':sid,'snapshot':session.snapshot(),'agents':agent_options()})
        elif path=='/api/step':
            sid=body.get('sessionId')
            session=SESSIONS.get(sid) if isinstance(sid,str) else None
            if session is None:
                self.send_json({'ok':False,'message':'Session not found. Restart the level.'},404)
                return
            self.send_json(session.commit(body))
        else:
            self.send_error(404)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8000)
    args=parser.parse_args()
    print(f'Open the game: http://127.0.0.1:{args.port}',flush=True)
    try:
        ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
