"""Local UI/API server, using only the Python standard library."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from threading import RLock
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit, parse_qs
from uuid import uuid4

from match3 import Match3
from agents.match3.prior_v1.policy import recommend, create_policy
from agents.match3.registry import create_agent, agent_options, DEFAULT_AGENT, recommend_agent
from agents.match3.config import validate_parameters, with_weights
from agents.match3.llm_v1 import policy as llm_policy
from agents.match3.llm_v2 import policy as llm_v2_policy
from agents.match3.llm_common.model import ClaudeModel, CodexModel, ModelError, DEFAULT_MODEL as DEFAULT_CLAUDE_MODEL, DEFAULT_CODEX_MODEL as DEFAULT_MODEL
from agents.match3.explanations import annotate
from episode_state import restore
import reasons
import evaluation_results
import evaluation_replay
import llm_game_replay
import tuning_review
import game_preview
import human_review
import learning_history
import human_data
from recording import compact_state, agent_config

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'/'episodes'
SESSIONS={}
STATE_LOCK=RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


class Session:
    """Game-independent snapshots and decision recording."""
    deciding=False  # a model call for this game is in flight; its board is a copy

    def __init__(self,environment,seed,agent=recommend):
        self.agent=create_policy() if agent is recommend else agent
        self.environment=environment
        self.seed=str(seed)
        self.index=0
        self.history_base=0
        environment.reset(self.seed)
        initial=self.snapshot()
        self.episode={'schemaVersion':2,'episodeId':uuid4().hex,'startedAt':now(),
                      'environment':deepcopy(initial['environment']),'seed':self.seed,
                      'agentConfig':agent_config(initial['agent']), 'initialStateId':'s0',
                      'states':[compact_state(initial)],'decisions':[]}

    @classmethod
    def resume(cls,identity, *, undo=False, agent_id=None):
        def load(identity):
            if not isinstance(identity,str) or len(identity)!=32 or any(c not in '0123456789abcdef' for c in identity):raise ValueError('Invalid episode ID.')
            path=DATA/(identity+'.json')
            if path.is_symlink():raise ValueError('Invalid saved episode path.')
            saved=json.loads(path.read_text())
            if saved.get('episodeId')!=identity:raise ValueError('Episode identity mismatch.')
            return saved
        saved=load(identity)
        def history_length(episode):
            count=len(episode['decisions']);seen=set()
            while episode.get('continuation'):
                if episode['episodeId'] in seen or len(seen)>=32:raise ValueError('Invalid continuation chain.')
                seen.add(episode['episodeId']);link=episode['continuation']
                count+=link['sourceStep'];episode=load(link['sourceEpisode'])
            return count
        total=history_length(saved);target=saved;target_step=len(saved['decisions'])
        if undo:
            if total==0:raise ValueError('No saved move to undo.')
            seen=set()
            while target_step==0:
                if target['episodeId'] in seen:raise ValueError('Invalid continuation chain.')
                seen.add(target['episodeId']);link=target['continuation']
                target=load(link['sourceEpisode']);target_step=link['sourceStep']
            target_step-=1
        env=restore(target,target_step,load)
        current=Match3(env.level_id);current.reset(env.seed)
        history_base=total-(1 if undo else 0)
        budget_delta=max(0,current.moves-(env.moves+history_base))
        if budget_delta:
            env.moves+=budget_delta
            if env.status=='lost':env.status='playing'
        if env.status!='playing':raise ValueError('This saved level has already ended.')
        session=object.__new__(cls)
        session.environment=env;session.seed=env.seed
        session.history_base=total-(1 if undo else 0)
        cfg=saved.get('agentConfig') or {};saved_agent=cfg.get('selectionId',DEFAULT_AGENT)
        parameters=validate_parameters(cfg['parameters']) if cfg.get('parameters') else None
        if agent_id is not None:session.agent=create_agent(agent_id)
        elif parameters is None:session.agent=create_agent(saved_agent)
        else:
            def agent(environment):
                result=recommend_agent(saved_agent,environment,parameters);result['selectionId']=saved_agent
                return result
            session.agent=agent
        active_config=agent_config(session.agent(env))
        agent_changed=any(active_config.get(key)!=cfg.get(key) for key in ('id','parameterHash','selectionId'))
        session.agent_changed=agent_changed
        migrated=(env.metadata['version']!=current.metadata['version'] or env.special_swap_matches!=current.special_swap_matches)
        if migrated or undo or agent_changed or budget_delta:
            # Preserve the exact saved board and RNG. Corrected gravity begins
            # with the next confirmed move, not while merely reopening a record.
            env.metadata=deepcopy(current.metadata)
            env.directional_swaps=current.directional_swaps;env.stationary_lanterns=current.stationary_lanterns
            env.special_swap_matches=current.special_swap_matches
            env.rules_version=current.rules_version;env.cabinet_hits=current.cabinet_hits  # e.g. 0.15.0 -> 0.16.0 cabinets
            session.index=0;initial=session.snapshot()
            session.episode={'schemaVersion':2,'episodeId':uuid4().hex,'startedAt':now(),
                'environment':deepcopy(env.metadata),'seed':session.seed,'agentConfig':agent_config(initial['agent']),
                'initialStateId':'s0','states':[compact_state(initial)],'decisions':[],
                'continuation':{'sourceEpisode':target['episodeId'],'sourceStep':target_step,
                                'sourceEnvironmentVersion':target['environment']['version'],
                                'mode':'undo-last-move' if undo else 'current-rules-from-saved-board' if migrated else 'move-budget-change' if budget_delta else 'agent-change'}}
            if budget_delta:session.episode['continuation']['moveBudgetDelta']=budget_delta
            if undo:
                session.episode['undo']={'abandonedEpisode':identity,'decisionEpisode':target['episodeId'],
                    'decisionIndex':target_step,'action':deepcopy(target['decisions'][target_step]['action']),'undoneAt':now()}
            DATA.mkdir(parents=True,exist_ok=True)
            path=DATA/(session.episode['episodeId']+'.json')
            with path.open('x',encoding='utf8') as stream:json.dump(session.episode,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
        else:
            session.index=len(saved['decisions']);session.episode=deepcopy(saved)
            session.history_base=total-session.index
        return session,migrated

    def snapshot(self):
        return deepcopy({'environment':self.environment.metadata,'seed':self.seed,
                         'step':self.index,'canUndo':self.index+self.history_base>0,
                         'recordedMoves':self.index+self.history_base,'observation':self.environment.observe(),
                         'legalActions':self.environment.legal_actions(),
                         'outcome':self.environment.outcome(),
                         'agent':self.agent(self.environment) if self.agent else None})

    def commit(self,body,*,actor='human',recommendation=None):
        note=body.get('rationale','')
        chosen=body.get('selectedReasons',[])
        if (not isinstance(note,str) or len(note)>10000 or not isinstance(chosen,list)
                or len(chosen)>50 or any(not isinstance(o,dict) or
                    not all(isinstance(o.get(k),str) for k in ('id','text','source')) or
                    not o['text'].strip() or len(o['text'])>1000 or o['source'] not in ('preset','custom') for o in chosen)):
            return {'ok':False,'message':'Invalid explanation data.'}
        rationale='\n'.join([o['text'].strip() for o in chosen]+([note.strip()] if note.strip() else []))
        if not rationale and actor=='human':
            return {'ok':False,'message':'Select at least one reason or write your own explanation.'}
        if type(body.get('expectedStep')) is not int or body['expectedStep']!=self.index:
            return {'ok':False,'message':'The game state has changed. Refresh the page and try again.'}
        annotations=body.get('rejectedAlternatives',[])
        if not isinstance(annotations,list) or len(annotations)>3:
            return {'ok':False,'message':'Invalid alternative annotations.'}
        before=self.snapshot()
        if recommendation is not None:before['agent']=deepcopy(recommendation)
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
                  'actor':actor,'rationale':rationale,'rationaleInput':{'selectedReasons':deepcopy(chosen),'freeText':note.strip(),
                    'mode':'none' if actor=='agent' else 'mixed' if chosen and note.strip() else 'selection' if chosen else 'free-text'},'context':deepcopy(body.get('context',{})),
                  'rejectedAlternatives':verified,'selectedAt':body.get('selectedAt'),'confirmedAt':now()}
        if actor in ('agent','human-quick'):
            for key in ('rationale','rationaleInput','rejectedAlternatives','selectedAt'):
                decision.pop(key,None)
        if recommendation is not None:decision['agentConfig']=agent_config(recommendation)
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
            with temp.open('w',encoding='utf8') as stream:
                json.dump(self.episode,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            temp.replace(path)
        except OSError:
            self.environment=backup
            self.index-=1
            self.episode['decisions'].pop()
            self.episode['states'].pop()
            return {'ok':False,'message':'Could not save the file; the move was rolled back. Check disk permissions.'}
        if actor in ('agent','human-quick'):
            return dict(result,persisted=True,snapshot=after)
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


def commit_llm_v2_decision(session,decision,expected_step):
    """Commit an explicit v2 model decision as an agent move.

    The saved recommendation is bound to THIS decision (its own model config), so
    the episode's agent provenance describes the move actually played; the
    decision context keeps the model rationale/expectation for later review of
    this recorded self-play step. ``expected_step`` guards against a board that
    changed during the model call.
    """
    recommendation=annotate(llm_v2_policy.recommendation_for_decision(
        session.environment,decision,llm_v2_policy.load_parameters()),'llm-v2')
    recommendation['selectionId']='llm-v2'
    context={'initiatedBy':'llm-v2-decide','decisionSource':'llm','policyId':decision['policyId'],
             'strategies':decision['strategies'],'strategyVersions':decision['strategyVersions'],
             'rationale':decision['rationale'],'expectation':decision['expectation'],
             'explanationSource':decision['explanationSource'],'discardedExplanation':decision['discardedExplanation'],
             'model':decision['model'],'modelConfig':decision['modelConfig'],
             'caseRefsFetched':decision['caseRefsFetched'],'actionDetailsFetched':decision['actionDetailsFetched'],
             'boardFingerprint':decision['boardFingerprint'],'timing':decision['timing']}
    return session.commit(dict(expectedStep=expected_step,action=decision['action'],context=context),
                          actor='agent',recommendation=recommendation)


def _llm_decision(body,default_model,decide,summary_keys,commit):
    """One explicit, user-triggered model decision as ``(response, HTTP status)``.

    The model call can take minutes, so it runs on a copy of the board without
    ``STATE_LOCK``: other games and requests keep working. The answer is used
    only if the same session is still on the same step afterwards.
    """
    sid=body.get('sessionId')
    with STATE_LOCK:
        session=SESSIONS.get(sid) if isinstance(sid,str) else None
        if session is None:return {'ok':False,'message':'Session not found.'},404
        expected=body.get('expectedStep')
        if type(expected) is not int or expected!=session.index:
            return {'ok':False,'message':'The board changed. Try again.'},409
        model_name=body.get('model',default_model);timeout=body.get('timeout',60)
        if not isinstance(model_name,str) or not isinstance(timeout,int) or not 1<=timeout<=120:
            return {'ok':False,'message':'Invalid model or timeout.'},400
        if session.deciding:
            return {'ok':False,'message':'A model decision is already running for this game.'},409
        environment=deepcopy(session.environment)
        session.deciding=True
    try:
        try:
            decision=decide(environment,model_name,timeout)
        except ModelError as exc:
            return {'ok':False,'recoverable':True,'message':'Model error: '+str(exc)},502
        except (ValueError,KeyError) as exc:
            return {'ok':False,'message':'Invalid model decision: '+str(exc)},400
        summary={key:decision[key] for key in summary_keys}
        with STATE_LOCK:
            if SESSIONS.get(sid) is not session or session.index!=expected:
                return {'ok':False,'message':'The board changed. Try again.'},409
            if body.get('commit') is True:
                result=commit(session,decision,expected)
                return (dict(result,decision=summary) if result.get('ok') else result),200
            return {'ok':True,'decision':summary,'step':session.index},200
    finally:
        session.deciding=False


def commit_llm_v1_decision(session,decision,expected_step):
    recommendation=recommend_agent('llm-v1',session.environment,llm_policy.load_parameters())
    recommendation['selectionId']='llm-v1'
    return session.commit(dict(expectedStep=expected_step,action=decision['action'],
        context={'initiatedBy':'llm-decide','strategy':decision['strategy'],
                 'model':decision['model']}),actor='agent',recommendation=recommendation)


def llm_v1_decision(body):
    """The ONLY server path that invokes the Codex CLI; snapshots never do."""
    return _llm_decision(body,DEFAULT_MODEL,
        lambda environment,model,timeout:llm_policy.decide(environment,model=CodexModel(model=model,timeout=timeout)),
        ('action','decisionSource','strategy','proposedStrategy','rationale','model','durationMs','costUsd',
         'candidateCount','stateFingerprint'),commit_llm_v1_decision)


def llm_v2_decision(body):
    """The ONLY server path that invokes the Claude CLI; snapshots never do."""
    return _llm_decision(body,DEFAULT_CLAUDE_MODEL,
        lambda environment,model,timeout:llm_v2_policy.decide(environment,model=ClaudeModel(model=model,timeout=timeout)),
        ('action','decisionSource','strategies','proposedStrategies','rationale','expectation','explanationSource',
         'discardedExplanation','goalClaims','claimVerification','goalSummary','strategyVerification',
         'missingMeasurement','tag','model','durationMs','modelCalls','costUsd','candidateCount',
         'reachableActionCount','caseRefsFetched','actionDetailsFetched','stateFingerprint','timing'),
        commit_llm_v2_decision)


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
        elif path=='/api/tuning-episodes':
            try:
                self.send_json({'episodes':tuning_review.episodes()})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'No readable tuning episodes yet.'},404)
        elif path=='/api/human-episodes':
            self.send_json({'episodes':human_review.episodes()})
        elif path=='/api/llm-v2-learning':
            try:
                run_id=parse_qs(urlsplit(self.path).query).get('run',[None])[0]
                self.send_json(learning_history.read_run(run_id) if run_id else {'runs':learning_history.runs()})
            except (OSError,ValueError):
                self.send_json({'ok':False,'message':'Cannot read that learning run.'},404)
        elif path=='/api/llm-game-replay':
            try:
                identity=parse_qs(urlsplit(self.path).query).get('pair',[None])[0]
                self.send_json(llm_game_replay.detail(identity) if identity else llm_game_replay.listing())
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
        elif path=='/api/human-data':
            # Read-only: saved human decisions, strategic observations and saved round answers; never a model call.
            query=parse_qs(urlsplit(self.path).query)
            identity=query.get('id',[None])[0]
            try:
                if identity is None:
                    self.send_json(human_data.listing())
                else:
                    raw=query.get('round',[None])[0]
                    value=human_data.detail(identity,int(raw) if raw and raw.isdigit() and len(raw)<=2 else None)
                    self.send_json(value if value is not None else {'ok':False,'message':'Unknown human record.'},
                                   200 if value is not None else 404)
            except (OSError,ValueError,KeyError,TypeError):
                self.send_json({'ok':False,'message':'Cannot read human data.'},500)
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
        elif path=='/' or path=='/index.html' or path in ('/app.js','/theme.css','/results.html','/results.js','/results.css','/replay.js','/tuning.html','/tuning-status.json','/learning.html','/learning.js','/human-data.html','/human-data.js','/human-data.css','/game-replay.html','/game-replay.js','/game-replay.css') or (path.startswith('/assets/') and path.endswith('.svg') and '..' not in path):
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        body=self.read_body()
        if body is None:return
        path=urlsplit(self.path).path
        if path=='/api/llm-decide':
            self.send_json(*llm_v1_decision(body))
        elif path=='/api/llm-v2-decide':
            self.send_json(*llm_v2_decision(body))
        else:
            # Serialize mutations while allowing browsers to keep idle connections open.
            with STATE_LOCK:
                self.handle_post(path,body)

    def read_body(self):
        """The JSON object of a same-origin request, or None after an error response."""
        # Same-origin JSON only; the service binds to loopback.
        if self.headers.get('Origin') and self.headers['Origin']!='http://'+self.headers.get('Host',''):
            self.send_json({'ok':False,'message':'Invalid origin.'},403)
            return None
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length<=0 or length>100000 or self.headers.get_content_type()!='application/json':
                raise ValueError()
            body=json.loads(self.rfile.read(length))
            if not isinstance(body,dict):
                raise ValueError()
            return body
        except (ValueError,TypeError):
            self.send_json({'ok':False,'message':'Invalid JSON request.'},400)
            return None

    def handle_post(self,path,body):
        """Every POST without a model call; the caller holds ``STATE_LOCK``."""
        if path=='/api/agent-forward':
            session=SESSIONS.get(body.get('sessionId')) if isinstance(body.get('sessionId'),str) else None
            if session is None:
                self.send_json({'ok':False,'message':'Session not found.'},404)
                return
            try:
                if type(body.get('expectedStep')) is not int or body['expectedStep']!=session.index:
                    raise ValueError('The board changed. Try again.')
                original=session.agent(session.environment)
                parameters=with_weights(original['parameters'],body.get('weights',{}))
                agent=recommend_agent(original['selectionId'],session.environment,parameters)
                agent['selectionId']=original['selectionId']
                if agent['preferredAction'] is None:raise ValueError('No agent move is available.')
                self.send_json(session.commit(dict(expectedStep=session.index,action=agent['preferredAction'],
                    context={'initiatedBy':'agent-forward'}),actor='agent',recommendation=agent))
            except (ValueError,KeyError) as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
        elif path=='/api/game-preview':
            session=SESSIONS.get(body.get('sessionId')) if isinstance(body.get('sessionId'),str) else None
            if session is None:
                self.send_json({'ok':False,'message':'Session not found.'},404)
                return
            try:
                self.send_json(game_preview.inspect(session,body))
            except (ValueError,KeyError,TypeError) as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
        elif path=='/api/preview-weights':
            sid=body.get('sessionId')
            session=SESSIONS.get(sid) if isinstance(sid,str) else None
            if session is None:
                self.send_json({'ok':False,'message':'Session not found.'},404)
                return
            if body.get('step')!=session.index:
                self.send_json({'ok':False,'message':'The board changed. Try again.'},409)
                return
            try:
                preview_env=deepcopy(session.environment)
                for action in body.get('branch',[]):
                    if not preview_env.step(action)['ok']:raise ValueError('Invalid preview move.')
                original=session.agent(preview_env)
                parameters=with_weights(original['parameters'],body.get('weights',{}))
                agent=recommend_agent(original['selectionId'],preview_env,parameters)
                agent['selectionId']=original['selectionId']
                self.send_json({'ok':True,'agent':agent,'step':session.index})
            except (ValueError,KeyError) as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
        elif path=='/api/tuning-replay':
            try:
                self.send_json(tuning_review.inspect(body))
            except (OSError,ValueError,KeyError) as exc:
                self.send_json({'ok':False,'message':str(exc)},400)
        elif path=='/api/replay':
            try:
                self.send_json(human_review.inspect(body,agent_id=body.get("agent",DEFAULT_AGENT)) if 'humanEpisode' in body else evaluation_replay.inspect(body))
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
        elif path=='/api/undo':
            sid=body.get('sessionId');session=SESSIONS.get(sid) if isinstance(sid,str) else None
            if session is None:
                self.send_json({'ok':False,'message':'Resume the saved game before undoing.'},404)
                return
            if type(body.get('expectedStep')) is not int or body['expectedStep']!=session.index:
                self.send_json({'ok':False,'message':'The game state has changed. Refresh before undoing.'},409)
                return
            try:
                restored,_=Session.resume(sid,undo=True)
                new_id=restored.episode['episodeId'];SESSIONS[new_id]=restored;SESSIONS.pop(sid,None)
                self.send_json({'ok':True,'sessionId':new_id,'snapshot':restored.snapshot(),'agents':agent_options()})
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.send_json({'ok':False,'message':'Could not undo move: '+str(exc)},400)
        elif path=='/api/resume':
            try:
                identity=body.get('episodeId')
                if identity=='latest':
                    candidates=[x for x in episodes() if x.get('schemaVersion')==2
                        and x['environment'].get('levelId')==body.get('levelId')
                        and x.get('states') and x['states'][-1].get('status')=='playing'
                        and (x.get('decisions') or x.get('continuation'))]
                    if not candidates:raise ValueError('No unfinished saved game for this level.')
                    identity=max(candidates,key=lambda x:(DATA/(x['episodeId']+'.json')).stat().st_mtime)['episodeId']
                session,migrated=Session.resume(identity,agent_id=body.get('agentId','latest'))
                sid=session.episode['episodeId'];SESSIONS[sid]=session
                self.send_json({'ok':True,'sessionId':sid,'snapshot':session.snapshot(),'agents':agent_options(),
                                'resumed':True,'migrated':migrated,'agentChanged':session.agent_changed,'sourceEpisode':identity})
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.send_json({'ok':False,'message':'Could not resume saved game: '+str(exc)},400)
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
            self.send_json(session.commit(body,actor='human-quick' if body.get('quickPlay') is True else 'human'))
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
