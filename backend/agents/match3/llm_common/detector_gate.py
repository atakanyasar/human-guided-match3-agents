"""Version-neutral static lint gate and source fingerprint for detector plugins.

``ast_gate(source)`` is a STATIC lint that rejects imports, external access and
dangerous constructs so a detector stays a pure, local function of its
``context`` argument. It is **not** a security sandbox and makes no such claim;
it is a reviewability aid run before promotion and again before load so an
approved surface cannot silently drift into I/O or imports.

``authored_gate(source)`` adds an allowlist for source a model wrote (llm_v2 Tool Author).

``source_fingerprint(source)`` pins the exact approved text. Each agent version
owns its own manifest/approved directory wiring and reuses these two helpers.
"""
import ast
import builtins
import hashlib

# Builtins a pure, local detector has no business calling. The gate is a lint,
# not a sandbox: it narrows what a reviewer must scrutinise, nothing more.
FORBIDDEN_CALLS = frozenset({
    'open', 'exec', 'eval', 'compile', '__import__', 'globals', 'locals', 'vars',
    'getattr', 'setattr', 'delattr', 'input', 'breakpoint', 'help', 'memoryview',
})


def ast_gate(source):
    """Return a sorted list of reasons the source is not an acceptable detector.

    An empty list means it parses and contains no imports, dunder access or
    forbidden calls. This is a static reviewability gate, NOT a security sandbox.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f'source does not parse: {exc}']
    reasons = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            reasons.append('imports are not allowed')
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith('__') and node.attr.endswith('__'):
                reasons.append(f'dunder attribute access is not allowed: {node.attr}')
        elif isinstance(node, ast.Name):
            if node.id.startswith('__') and node.id.endswith('__'):
                reasons.append(f'dunder name access is not allowed: {node.id}')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                reasons.append(f'call to {node.func.id}() is not allowed')
    return sorted(set(reasons))


# --- allowlist for model-authored source (llm_v2) ---------------------------------------

MAX_AUTHORED_CHARS = 12000
SAFE_BUILTINS = frozenset(
    'abs all any bool dict divmod enumerate filter float frozenset int isinstance iter len list map max min next '
    'range reversed round set sorted str sum tuple zip Exception IndexError KeyError TypeError ValueError '
    'ZeroDivisionError'.split())
SAFE_METHODS = frozenset(
    'add append clear copy count difference discard endswith extend get index insert intersection isdisjoint issubset '
    'issuperset items join keys lower pop remove replace reverse setdefault sort split startswith strip union update '
    'upper values'.split())
_AUTHORED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.AnnAssign,
    ast.For, ast.While, ast.If, ast.Expr, ast.Pass, ast.Break, ast.Continue, ast.Try, ast.ExceptHandler,
    ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Lambda, ast.IfExp, ast.Dict, ast.Set, ast.List, ast.Tuple, ast.ListComp,
    ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.Compare, ast.Call, ast.keyword,
    ast.JoinedStr, ast.FormattedValue, ast.Constant, ast.Attribute, ast.Subscript, ast.Starred, ast.Name, ast.Slice,
    ast.expr_context, ast.boolop, ast.operator, ast.unaryop, ast.cmpop)


def _literal(node):
    """An immutable literal: a shared list or dict would be state that survives between calls."""
    try:
        hash(ast.literal_eval(node))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _module_reasons(tree):
    """Importing the file may only define functions and literal constants: nothing runs at import."""
    reasons = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            defaults = node.args.defaults + [d for d in node.args.kw_defaults if d is not None]
            if not all(_literal(d) for d in defaults):
                reasons.append(f'defaults of {node.name}() must be immutable literals')
        elif isinstance(node, ast.Assign):
            if not (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and _literal(node.value)):
                reasons.append('a top-level assignment must give one name an immutable literal value')
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            reasons.append(f'top-level {type(node).__name__} is not allowed')
    detects = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'detect']
    if len(detects) != 1 or len(detects[0].args.args) != 1:
        reasons.append('exactly one detect(context) is required')
    return reasons


def authored_gate(source):
    """``ast_gate`` plus an ALLOWLIST of syntax, builtins and methods, for code a model wrote.

    Anything not listed is refused, so reaching the interpreter through frames, exceptions,
    classes, decorators, ``str.format`` or an aliased builtin is refused too. Helper functions
    are welcome: they follow the same rules. Runtime cost is NOT bounded (a loop can still
    be endless), and a human review stays required before promotion.
    """
    if not isinstance(source, str) or len(source) > MAX_AUTHORED_CHARS:
        return [f'source must be text of at most {MAX_AUTHORED_CHARS} characters']
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        return [f'source does not parse: {exc}']
    reasons = ast_gate(source) + _module_reasons(tree)
    unsafe = set(dir(builtins)) - SAFE_BUILTINS - {'_'}
    for node in ast.walk(tree):
        if not isinstance(node, _AUTHORED_NODES):
            reasons.append(f'{type(node).__name__} is not allowed')
        if isinstance(node, ast.Attribute):
            if node.attr not in SAFE_METHODS or not isinstance(node.ctx, ast.Load):
                reasons.append(f'attribute .{node.attr} is not allowed')
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            reasons.append('decorators are not allowed')
        annotation = node.returns if isinstance(node, ast.FunctionDef) else getattr(node, 'annotation', None)
        if annotation is not None and not (isinstance(annotation, ast.Name) and annotation.id in SAFE_BUILTINS):
            reasons.append('an annotation may only name a plain builtin type')
        name = {ast.Name: 'id', ast.arg: 'arg', ast.FunctionDef: 'name', ast.ExceptHandler: 'name'}.get(type(node))
        if name and getattr(node, name) in unsafe:
            reasons.append(f'name {getattr(node, name)} is not allowed')
    return sorted(set(reasons))


def source_fingerprint(source):
    """Stable fingerprint of exact approved source text (newline-normalised)."""
    body = source.replace('\r\n', '\n').strip() + '\n'
    return 'sha256:' + hashlib.sha256(body.encode('utf8')).hexdigest()[:32]
