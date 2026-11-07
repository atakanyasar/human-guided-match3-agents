#!/usr/bin/env python3
"""Decode the verified classic Level 46 tile subset; no game code is executed.

Usage: python3 scripts/inspect_candy_level.py CONFIG.json --level 46 --output DIR
The input is the archived game-configurations JSON array, not a running API.
Unknown tile components fail explicitly instead of guessing their meaning.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

ARCHIVE_COMMIT='3519c279c64aac7dca5e80b7ad280263e2456058'
EDITOR_COMMIT='3cf26cb8bab9e43270c0d9194987f9277735d476'
TOKENS={'000':'absent','002':'randomCandy','004':'doubleJelly','005':'candyCannon',
        '006':'blockerMarker','007':'regularFrosting','008':'liquoriceLock'}


def decode(configurations,level_number=46):
    matches=[entry for entry in configurations if entry.get('totalLevel')==level_number]
    if len(matches)!=1:raise ValueError('Expected exactly one matching level.')
    entry=matches[0]
    game=entry['gameData']
    game=json.loads(game) if isinstance(game,str) else game
    raw=game['tileMap']
    if not raw or not raw[0] or any(len(row)!=len(raw[0]) for row in raw):
        raise ValueError('Expected a nonempty rectangular tileMap.')
    cells=[]
    counts=Counter()
    for r,row in enumerate(raw):
        for c,encoded in enumerate(row):
            if not isinstance(encoded,str) or len(encoded)%3:
                raise ValueError('Tile codes must consist of 3-digit components.')
            codes=[encoded[i:i+3] for i in range(0,len(encoded),3)]
            unknown=set(codes)-TOKENS.keys()
            if unknown:raise ValueError('Unverified tile codes: '+str(sorted(unknown)))
            elements=[TOKENS[code] for code in codes]
            counts.update(elements)
            cells.append({'position':[r,c],'raw':encoded,'elements':elements})
    return {'schemaVersion':1,'id':f'candy-classic-{level_number}-reference',
            'playable':False,'status':'Decoded reference; not connected to the runtime engine.',
            'width':len(raw[0]),'height':len(raw),'moves':game['moveLimit'],
            'colorCount':game['numberOfColours'],'mode':game['gameModeName'],
            'scoreTargets':game['scoreTargets'],'cells':cells,'elementCounts':dict(counts),
            'provenance':{'repository':'MysticCCS/CandyCrushSaga','commit':ARCHIVE_COMMIT,
                          'path':'resources/game-configurations1.json','totalLevel':level_number,
                          'episode':entry['episode'],'localLevel':entry['level'],
                          'decoderRepository':'metrokitten/CandyCrushLevelEditor','decoderCommit':EDITOR_COMMIT,
                          'decoderPath':'script.js'},
            'limitations':['Historical Flash version, not the current wiki version.',
                           'Geometry and element meanings verified; runtime behavior is not reproduced.',
                           'Ordinary candy colors are randomized; this is not a fixed initial candy arrangement.']}


def diagram(reference):
    size=42;left=28;top=80
    width=max(450,left*2+reference['width']*size)
    height=top+reference['height']*size+110
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<rect width="{width}" height="{height}" rx="16" fill="#11243c"/>',
           '<text x="28" y="32" font-family="sans-serif" font-size="21" font-weight="bold" fill="#fff">Candy Crush · Classic Level 46</text>',
           '<text x="28" y="56" font-family="sans-serif" font-size="13" fill="#bdcce0">9×9 · 15 moves · 5 colors · decoded reference</text>']
    for cell in reference['cells']:
        r,c=cell['position'];x=left+c*size;y=top+r*size;e=cell['elements']
        if 'absent' in e:continue
        fill='#f3eee2' if 'regularFrosting' in e else '#7a58b4' if 'doubleJelly' in e else '#253e5b'
        parts.append(f'<rect x="{x+2}" y="{y+2}" width="38" height="38" rx="5" fill="{fill}"/>')
        if 'regularFrosting' in e:
            parts.append(f'<path d="M{x+8} {y+28}q5-14 12-8 9-12 13 8Z" fill="#c9bfa9"/>')
        elif 'randomCandy' in e:
            parts.append(f'<circle cx="{x+21}" cy="{y+23}" r="7" fill="#aec5dc"/>')
        if 'doubleJelly' in e:
            parts.append(f'<rect x="{x+6}" y="{y+6}" width="30" height="30" rx="3" fill="none" stroke="#dbbaff"/>')
        if 'liquoriceLock' in e:
            parts.append(f'<path d="m{x+9} {y+9} 24 24m0-24-24 24" stroke="#1b1527" stroke-width="5"/>')
        if 'candyCannon' in e:
            parts.append(f'<path d="M{x+15} {y+5}h12l-6 7Z" fill="#f7ce68"/>')
    y=top+reference['height']*size
    parts.extend([f'<text x="28" y="{y+30}" font-family="sans-serif" font-size="13" fill="#fff">White: 16 frosting · Purple + X: 9 locked double jellies</text>',
                  f'<text x="28" y="{y+53}" font-family="sans-serif" font-size="13" fill="#bdcce0">Gold arrow: candy cannon · Dot: randomized candy</text>',
                  f'<text x="28" y="{y+82}" font-family="sans-serif" font-size="12" fill="#bdcce0">Reference layout only — not a playable engine import.</text>','</svg>'])
    return '\n'.join(parts)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--level',type=int,default=46)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    reference=decode(json.loads(args.input.read_text(encoding='utf8')),args.level)
    args.output.mkdir(parents=True,exist_ok=True)
    stem=f'candy-classic-{args.level}'
    (args.output/(stem+'.json')).write_text(json.dumps(reference,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (args.output/(stem+'.svg')).write_text(diagram(reference),encoding='utf8')
    print(json.dumps(reference['elementCounts'],sort_keys=True))


if __name__=='__main__':main()
