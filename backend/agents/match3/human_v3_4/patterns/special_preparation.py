"""Color/position-independent preparation families, no engine access."""


def find(context,types):
    if not context['supported']:return []
    def key(item):return (repr(item['followupAction']),item['type'],tuple(item['position']))
    existing={key(x) for x in context['beforeOpportunities']}
    return [dict(item,certainty='conditional-known-tiles') for item in context['opportunities']
            if item['type'] in types and key(item) not in existing]


def rockets(context):return find(context,('rocket-h','rocket-v'))
def bombs(context):return find(context,('bomb',))
def propellers(context):return find(context,('propeller',))
def color_balls(context):return find(context,('color',))
