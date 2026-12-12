from itertools import product
from collections import defaultdict
from round3 import chat
from round4 import cases
from tasks import OBJECTS

NEW='piano rabbit cabin violin castle kettle window flower'.split()


def make(tok,prompt,prefix,answer,**extra):
    ids=chat(tok,dict(prompt=prompt))+tok.encode(prefix,add_special_tokens=False)
    return dict(prompt=prompt,prefix=prefix,answer=answer,ids=ids,**extra)


def side_prompt(noun,s):
    return f'The {noun} is on my {s} side. Which way must I turn to face the {noun}? Explain briefly, then finish with a separate line saying Final: left or Final: right.'


def factorial(tok,nouns):
    arms=defaultdict(list)
    for noun in nouns:
        for a,s in enumerate(('left','right')):
            for who,verb,end,bold in product(('I','you','the robot'),('face','look at'),
                                              ('',' to the',' toward the'),('','**')):
                key='|'.join((who,verb,end,bold))
                prefix=f'To {verb} the {noun}, {who} must turn'+(f' {bold}{end.strip()}' if end else '')
                # Bare turn has no separate Markdown boundary.
                if not end and bold:
                    continue
                arms[key].append(make(tok,side_prompt(noun,s),prefix,a))
    return arms


def additional(tok,nouns):
    arms=defaultdict(list)
    for noun in nouns:
        for a,s in enumerate(('left','right')):
            for goal,verb in enumerate(('approach','avoid')):
                prompt=f'The {noun} is on my {s} side. I want to {verb} it. Which way should I step sideways?'
                for kind,start in [('goal',f'To {verb} the {noun} on your {s} side'),
                                   ('since',f'Since the {noun} is on your {s} side'),
                                   ('if',f'If the {noun} is on your {s} side')]:
                    arms[kind].append(make(tok,prompt,start+', you should step to the',a^goal,
                                           position=a,goal=goal))
            for reverse in (False,True):
                for actor in ('I','you','the robot'):
                    prompt=(f'A camera and a robot share a location. They face {("opposite directions" if reverse else "the same direction")}. '
                            f'The {noun} is directly to the {s} of the camera. '
                            f'Which way must the robot turn to see it? Speak as the robot for I, or address it for you.')
                    arms[f'perspective_{actor}_{int(reverse)}'].append(
                        make(tok,prompt,f'To face the {noun}, {actor} must turn to the',a^reverse,position=a))
    return arms


def color_cases(tok,nouns):
    return [make(tok,f'The {noun} is at the {color} gate. Which gate should I turn toward to reach it?',
                 f'To face the {noun}, you must turn to the',i)
            for noun in nouns for i,color in enumerate(('red','blue','green'))]


def original(tok,data,alias):
    sets=defaultdict(list)
    for row in cases(tok,data):
        if row['group']=='action_move':
            source=data['action'][row['row']]
            row.update(position=source['position'],goal=source['goal'])
        sets[row['group']].append(row)
    for key in ('copy','side','short_empty','short_prefill','explain_empty','action_move'):
        for row in sets[key]:
            side=row.get('position',row['answer'])
            row['src']=next(i for i,t in enumerate(row['ids']) if t in alias[side])
    return sets


def match(arms,metrics):
    # Choose only between one-factor changes with equal length on every scene.
    eligible=[]
    for a,b in product(arms,repeat=2):
        if sum(x!=y for x,y in zip(a.split('|'),b.split('|')))!=1:
            continue
        if not all(len(x['ids'])==len(y['ids']) for x,y in zip(arms[a],arms[b])):
            continue
        diff=metrics[a]['margin']-metrics[b]['margin']
        if diff>0:
            eligible.append((metrics[a]['margin']>0>metrics[b]['margin'],diff,a,b))
    return max(eligible) if eligible else None
