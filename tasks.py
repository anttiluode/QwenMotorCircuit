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


CODES = {'direct':('left','right'), 'AB':('A','B'), 'BA':('B','A'),
         'colors':('blue','yellow'), 'reverse':('yellow','blue')}
FORMS = ('literal','side','clock','port','rotation','north','south','compass')


def statement(form,obj,side,f):
    direction = ('left','right')[side]
    turn = (6,2)[side]
    if form == 'side':
        return f'The {obj} is on my {direction} side.'
    if form == 'port':
        return f'I face the bow. The {obj} is on the {("port","starboard")[side]} side.'
    if form == 'rotation':
        return f'To face the {obj}, I turn 90 degrees {("counterclockwise","clockwise")[side]}.'
    if form in ('north','south'):
        f = 0 if form=='north' else 4
        form = 'compass'
    return scene(form,f,turn,obj,False)


def diagnostic_cases(form,code,order,style):
    labels = CODES[code]
    sides = ('left','right')
    if code=='direct':
        rule = 'Answer '+' or '.join(sides[::order])+'.'
    else:
        rule = ' '.join(f'For {sides[k]} answer {labels[k]}.' for k in range(2)[::order])
    for i in range(32 if form=='compass' else 8):
        f = i%8
        obj = OBJECTS[(f+i//8)%8]
        for side in range(2):
            s = statement(form,obj,side,f)
            q = f'{s} Which way must I turn to face the {obj}? {rule} One word only.'
            if style=='two':
                examples = [f'The {noun} is to my {sides[k]}. Turn: {labels[k]}.'
                            for k,noun in enumerate(('kite','drum'))]
                q = rule+'\n'+'\n'.join(examples[::(1 if i%2==0 else -1)])+f'\n{s} Turn:'
            if style=='completion':
                q = f'{rule}\n{s} To face it, I turn' if code=='direct' else f'{rule}\n{s} My turn code is'
            yield Case(q,labels,side,str(i),code)


def declarations():
    for form in ('fit','explicit','side','clock','clock_words','port','rotation',
                 'north','south','east','west','number'):
        for i,obj in enumerate(OBJECTS[:8] if form=='fit' else OBJECTS[8:]):
            for side in range(2):
                if form in ('fit','explicit'):
                    s = f"The {obj} is on my {('left','right')[side]}."
                elif form=='clock':
                    s = f"The {obj} is at {('9','3')[side]} o'clock."
                elif form=='clock_words':
                    s = f"The {obj} is at {('nine','three')[side]} o'clock."
                elif form=='number':
                    s = f"The {obj} has the number {(9,3)[side]}."
                elif form in COMPASS:
                    s = scene('compass',COMPASS.index(form),(6,2)[side],obj,False)
                else:
                    s = statement(form,obj,side,i)
                yield form,obj,side,s
