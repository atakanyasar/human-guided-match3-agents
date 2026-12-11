"""Version-neutral static lint gate and source fingerprint for detector plugins.

``ast_gate(source)`` is a STATIC lint that rejects imports, external access and
dangerous constructs so a detector stays a pure, local function of its
``context`` argument. It is **not** a security sandbox and makes no such claim;
it is a reviewability aid run before promotion and again before load so an
approved surface cannot silently drift into I/O or imports.

``source_fingerprint(source)`` pins the exact approved text. Each agent version
owns its own manifest/approved directory wiring and reuses these two helpers.
"""
import ast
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


def source_fingerprint(source):
    """Stable fingerprint of exact approved source text (newline-normalised)."""
    body = source.replace('\r\n', '\n').strip() + '\n'
    return 'sha256:' + hashlib.sha256(body.encode('utf8')).hexdigest()[:32]
