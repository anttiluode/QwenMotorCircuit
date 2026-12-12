"""Balanced physical scenes. Clockwise positive, exactly one answer token."""
from dataclasses import dataclass

COMPASS = 'north northeast east southeast south southwest west northwest'.split()
CLOCK = ['12','1:30','3','4:30','6','7:30','9','10:30']
TURNS = ['ahead','front-right','right','back-right','behind','back-left','left','front-left']
OBJECTS = 'cow tree bicycle house boat tower bench car dog horse windmill bridge lamp bus barn rock'.split()


@dataclass(frozen=True)
class Case:
    prompt: str
    labels: tuple
    correct: int
    scene: str
    code: str


def scene(kind, facing, turn, obj, test):
    target = COMPASS[(facing+turn) % 8]
    if kind == 'compass':
        if test:
            return f'A {obj} lies due {target} of me. I face {COMPASS[facing]}.'
        return f'I am facing {COMPASS[facing]}. The {obj} is due {target} of me.'
    if kind == 'clock':
        time = CLOCK[turn]
        return (f'The {obj} is at {time} on a clock face. I face 12.' if test else
                f'On a clock face with 12 straight ahead, the {obj} is at {time}.')
    return (f'I see a {obj} on my {TURNS[turn]} side.' if test else
            f'The {obj} is to my {TURNS[turn]}.')


def multi(kind, ways):
    for f in range(8):
        for t in range(0,8,8//ways):
            turns = TURNS[::8//ways]
            labels = tuple('ABCDEFGH'[:ways])
            mapping = ', '.join(f'{a}={b}' for a,b in zip(labels,turns))
            s = scene(kind,f,t,OBJECTS[f],False)
            yield Case(f'{s} Where is it relative to my facing direction? {mapping}. Reply with one letter.',
                       labels,t//(8//ways),f'{kind}-{f}-{t}',str(ways))


def binary(kind, test=False):
    for i in range(32 if kind=='compass' else 8):
        f = i%8
        obj = OBJECTS[8*int(test)+(f+i//8)%8]
        for code, labels in [('direct',('left','right')),('AB',('A','B')),
                             ('BA',('B','A')),('colors',('blue','yellow')),
                             ('reverse',('yellow','blue'))]:
            rule = ('Answer left or right.' if code=='direct' else
                    f'For left answer {labels[0]}. For right answer {labels[1]}.')
            for side,t in enumerate((6,2)):
                s = scene(kind,f,t,obj,test)
                q = f'{s} Which way must I turn to face the {obj}? {rule} One word only.'
                yield Case(q,labels,side,f'{kind}-{int(test)}-{i}',code)
