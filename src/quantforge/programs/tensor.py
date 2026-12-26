"""Interpreter for the editable tensor-Python subset.

No execution of Python bytecode, attribute access, imports, filesystem APIs or
ambient process capabilities. Only named, pure tensor primitives are exposed.
Run in a resource-limited worker as even pure tensor expressions can exhaust memory.
"""

import ast
import operator
from pathlib import Path

from ..protocol import ContractError, require

SIGNATURES = {
    "transform": ["x", "w"],
    "reconstruct": ["x", "w"],
    "statistics": ["x", "w", "q"],
    "activate": ["x", "state"],
    "calibrate": ["y", "target"],
    "recover": ["y", "state"],
}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.MatMult: operator.matmul,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.LtE: operator.le,
}
FUNCTIONS = [
    "abs",
    "sqrt",
    "log",
    "exp",
    "log2",
    "exp2",
    "sign",
    "mean",
    "sum",
    "diag",
    "eye",
    "zeros",
    "ones",
    "clamp",
    "where",
    "transpose",
    "solve",
    "inverse_factor",
    "cholesky",
    "inv",
    "eigh",
    "normalize",
    "reshape",
    "flatten",
    "gram",
    "nearest",
    "encode",
    "propagate",
    "codes",
    "decode",
    "exponents",
    "block_gram",
    "block_apply",
    "indices",
    "argsort",
    "permute",
    "gather",
    "argmax",
    "unsqueeze",
    "squeeze",
    "diagonal_matrix",
    "floor",
    "ceil",
    "round",
    "maximum",
    "minimum",
    "max",
    "min",
    "rms",
    "argmin",
    "stack",
    "cat",
    "softmax",
]


def baseline(name):
    require(name in ("gptq", "rtn"), "Unknown seed program")
    return Path(__file__).with_name(name + ".py").read_text()


def parse(source):
    require(isinstance(source, str) and 0 < len(source) <= 24000, "Invalid program size")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise ContractError(str(exc)) from exc
    require(len(list(ast.walk(tree))) <= 2500, "Too many instructions")
    funcs = {}
    for f in tree.body:
        require(
            type(f) == ast.FunctionDef and f.name in SIGNATURES and f.name not in funcs,
            "Only the declared functions are editable",
        )
        require(
            not (
                f.decorator_list
                or f.args.defaults
                or f.args.vararg
                or f.args.kwarg
                or f.args.posonlyargs
                or f.args.kwonlyargs
                or f.returns
                or any(a.annotation for a in f.args.args)
            ),
            "No decorators, annotations or defaults",
        )
        require(
            [a.arg for a in f.args.args] == SIGNATURES[f.name], "Incorrect signature for " + f.name
        )
        names = set(SIGNATURES[f.name])
        for i, stmt in enumerate(f.body):
            last = i == len(f.body) - 1
            require(
                type(stmt) == (ast.Return if last else ast.Assign) and stmt.value is not None,
                "Use assignments then one return",
            )
            for node in ast.walk(stmt.value):
                require(
                    type(node)
                    in (
                        ast.Name,
                        ast.Tuple,
                        ast.Load,
                        ast.Call,
                        ast.Subscript,
                        ast.Compare,
                        ast.BinOp,
                        ast.UnaryOp,
                        ast.Constant,
                        *OPS,
                    ),
                    "Unsupported syntax: " + type(node).__name__,
                )
                if isinstance(node, ast.Name):
                    require(node.id in names or node.id in FUNCTIONS, "Unknown name: " + node.id)
                if isinstance(node, ast.Call):
                    require(
                        isinstance(node.func, ast.Name)
                        and node.func.id in FUNCTIONS
                        and not node.keywords,
                        "Expected named primitive and positional arguments",
                    )
                if isinstance(node, ast.Constant):
                    require(
                        type(node.value) in (float, int) and abs(node.value) <= 1e8,
                        "Invalid constant",
                    )
                if isinstance(node, ast.Compare):
                    require(len(node.ops) == 1, "Use simple comparisons")
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                    require(
                        isinstance(node.right, ast.Constant) and 0 <= node.right.value <= 4,
                        "Use a literal power 0 to 4",
                    )
            if not last:
                require(
                    len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                    and stmt.targets[0].id not in FUNCTIONS,
                    "Assign a local name",
                )
                names.add(stmt.targets[0].id)
        # A nominal change in a dead assignment cannot satisfy an execution probe.
        live = {n.id for n in ast.walk(f.body[-1].value) if isinstance(n, ast.Name)}
        for assignment in reversed(f.body[:-1]):
            symbol = assignment.targets[0].id
            require(symbol in live, "Dead assignment: " + symbol)
            live.remove(symbol)
            live.update(n.id for n in ast.walk(assignment.value) if isinstance(n, ast.Name))
        funcs[f.name] = f
    require(funcs.keys() == SIGNATURES.keys(), "Return all declared functions")
    return funcs


def signature(source):
    """Ignore comments, whitespace and the order of independent function definitions."""
    return {name: ast.dump(node) for name, node in parse(source).items()}


def changed(before, after):
    a, b = signature(before), signature(after)
    return {k for k in a if a[k] != b[k]}


def primitives():
    import torch

    from hires import mx
    from hires.feedback import gram

    def inverse_factor(h):
        u = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
        return u / u.diagonal()[:, None]

    def block_gram(a, b):
        a = a.float().reshape(-1, a.shape[-1] // 32, 32).transpose(0, 1)
        b = b.float().reshape(-1, b.shape[-1] // 32, 32).transpose(0, 1)
        return a.mT @ b

    def block_apply(x, t):
        return torch.einsum(
            "...bi,bji->...bj", x.reshape(*x.shape[:-1], -1, 32).float(), t.float()
        ).reshape_as(x)

    def propagate(w, u):
        require(
            w.ndim == 2 and w.shape[1] % 32 == 0 and u.shape == (w.shape[1], w.shape[1]),
            "Invalid causal factor shape",
        )
        require(
            w.dtype == u.dtype == torch.float32 and u.device == w.device,
            "Expected FP32 weight and factor on same device",
        )
        return mx.propagate(w, u.contiguous())

    def decode(c, e):
        require(c.dtype == torch.uint8 and e.dtype == torch.int16, "Invalid MX operand types")
        return mx.decode_codes(c, e)

    return {
        "abs": torch.abs,
        "sqrt": torch.sqrt,
        "log": torch.log,
        "exp": torch.exp,
        "log2": torch.log2,
        "exp2": torch.exp2,
        "sign": torch.sign,
        "mean": torch.mean,
        "sum": torch.sum,
        "diag": torch.diagonal,
        "eye": lambda h: torch.eye(h.size(-1), device=h.device, dtype=h.dtype),
        "zeros": torch.zeros_like,
        "ones": torch.ones_like,
        "clamp": torch.clamp,
        "where": torch.where,
        "transpose": lambda a: a.mT,
        "solve": torch.linalg.solve,
        "inverse_factor": inverse_factor,
        "cholesky": torch.linalg.cholesky,
        "inv": torch.linalg.inv,
        "eigh": torch.linalg.eigh,
        "normalize": lambda x: torch.nn.functional.normalize(x, dim=-1),
        "reshape": torch.reshape,
        "flatten": torch.flatten,
        "gram": gram,
        "nearest": mx.strict,
        "encode": mx.encode,
        "propagate": propagate,
        "codes": mx.nearest_codes,
        "decode": decode,
        "exponents": mx.strict_exponents,
        "block_gram": block_gram,
        "block_apply": block_apply,
        "indices": lambda x: torch.arange(x.shape[-1], device=x.device),
        "argsort": lambda x: torch.argsort(x, stable=True),
        "permute": torch.permute,
        "gather": torch.gather,
        "argmax": torch.argmax,
        "unsqueeze": torch.unsqueeze,
        "squeeze": torch.squeeze,
        "diagonal_matrix": torch.diag_embed,
        "ceil": torch.ceil,
        "floor": torch.floor,
        "round": torch.round,
        "maximum": torch.maximum,
        "minimum": torch.minimum,
        "max": torch.amax,
        "min": torch.amin,
        "rms": lambda x: x.square().mean(-1, keepdim=True).sqrt(),
        "argmin": torch.argmin,
        "stack": torch.stack,
        "cat": torch.cat,
        "softmax": torch.softmax,
    }


class Program:
    def __init__(self, source):
        self.funcs = parse(source)
        self.ops = primitives()
        self.calls = {k: 0 for k in SIGNATURES}

    def __call__(self, name, *inputs):
        self.calls[name] += 1
        values = dict(zip(SIGNATURES[name], inputs, strict=True))

        def expr(v):
            if isinstance(v, ast.Name):
                return values[v.id]
            if isinstance(v, ast.Constant):
                return v.value
            if isinstance(v, ast.Tuple):
                return tuple(map(expr, v.elts))
            if isinstance(v, ast.Subscript):
                return expr(v.value)[expr(v.slice)]
            if isinstance(v, ast.UnaryOp):
                return OPS[type(v.op)](expr(v.operand))
            if isinstance(v, ast.BinOp):
                a, b = expr(v.left), expr(v.right)
                require(
                    not isinstance(a, (tuple, list)) and not isinstance(b, (tuple, list)),
                    "Tensor arithmetic only",
                )
                result = OPS[type(v.op)](a, b)
                if type(result) is int:
                    require(result.bit_length() < 128, "Integer overflow")
                return result
            if isinstance(v, ast.Compare):
                return OPS[type(v.ops[0])](expr(v.left), expr(v.comparators[0]))
            if isinstance(v, ast.Call):
                return self.ops[v.func.id](*map(expr, v.args))
            raise ContractError("Invalid expression")

        for stmt in self.funcs[name].body:
            result = expr(stmt.value)
            if isinstance(stmt, ast.Return):
                return result
            values[stmt.targets[0].id] = result
