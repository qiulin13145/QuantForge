"""Interpreter for the editable tensor-Python subset.

No execution of Python bytecode, attribute access, imports, filesystem APIs or
ambient process capabilities. Only named, pure tensor primitives are exposed.
Run in a resource-limited worker as even pure tensor expressions can exhaust memory.
"""

import ast
import copy
import operator
from pathlib import Path

from ..protocol import ContractError, require

# Only the two operand functions are present in either seed. All extension
# points are optional. No optimizer, loss, ordering or hidden state is preselected.
REQUIRED = {"reconstruct": ["x", "w"], "activate": ["x", "state"]}
LAYER = {
    "collect": ["x", "y", "target", "i", "n"],
    "layer": ["x", "y", "memory", "state", "i", "n"],
    "slots": [],
    "events": [],
    "sample": ["x", "y", "target", "i", "j"],
    "pool": ["values", "i"],
    "read": ["logits", "target", "derivatives", "j"],
    "stride": [],
    "output": ["x", "memory", "state"],
}
SIGNATURES = {
    **REQUIRED,
    **LAYER,
    "transform": ["x", "w"],
    "statistics": ["x", "w", "q"],
    "schedule": [],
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
    "fp32",
    "bf16",
    "fp64",
    "total",
    "dot_last",
    "top_indices",
    "size",
    "arange",
    "index_select",
    "scatter",
    "take_columns",
    "expand",
    "narrow",
    "as_long",
    "as_byte",
    "as_short",
    "svd",
    "det",
    "qr",
    "sort",
    "remainder",
    "floor_divide",
    "sin",
    "cos",
    "cumsum",
    "equal",
]


def baseline(name):
    require(name in ("gptq", "rtn"), "Unknown seed program")
    return Path(__file__).with_name(name + ".py").read_text()


class Substitute(ast.NodeTransformer):
    def __init__(self, name, index):
        self.name, self.index = name, index

    def visit_Name(self, node):
        if node.id == self.name:
            require(isinstance(node.ctx, ast.Load), "Loop index is immutable")
            return ast.Constant(self.index)
        return node


def expand(body):
    """Bound and unroll literal loops, keeping the original AST for source checks."""
    out = []
    for stmt in body:
        if not isinstance(stmt, ast.For):
            out.append(stmt)
            continue
        call = stmt.iter
        require(
            isinstance(stmt.target, ast.Name)
            and not stmt.orelse
            and isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "range"
            and not call.keywords
            and len(call.args) == 1
            and isinstance(call.args[0], ast.Constant)
            and type(call.args[0].value) is int
            and 1 <= call.args[0].value <= 64
            and all(type(a) == ast.Assign for a in stmt.body),
            "Use a flat assignment loop over range(1..64)",
        )
        index = stmt.target.id
        require(
            index not in FUNCTIONS
            and all(
                not isinstance(x, ast.Name) or x.id != index
                for other in body
                if other is not stmt and not isinstance(other, ast.For)
                for x in ast.walk(other)
            ),
            "Use a fresh loop variable",
        )
        for i in range(call.args[0].value):
            out.extend(Substitute(index, i).visit(copy.deepcopy(x)) for x in stmt.body)
    require(sum(1 for a in out for _ in ast.walk(a)) <= 20000, "Unrolled program too large")
    return out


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
        body = expand(f.body)
        require(
            not any(isinstance(t, ast.For) and t.target.id in names for t in f.body),
            "Loop variable shadows input",
        )
        for i, stmt in enumerate(body):
            last = i == len(body) - 1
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
        live = {n.id for n in ast.walk(body[-1].value) if isinstance(n, ast.Name)}
        for assignment in reversed(body[:-1]):
            symbol = assignment.targets[0].id
            require(symbol in live, "Dead assignment: " + symbol)
            live.remove(symbol)
            live.update(n.id for n in ast.walk(assignment.value) if isinstance(n, ast.Name))
        funcs[f.name] = f
    require(set(REQUIRED) <= funcs.keys(), "Missing operand function")
    require(
        not set(funcs).intersection(LAYER) or "layer" in funcs, "Layer state requires a consumer"
    )
    require(
        ("read" in funcs) == ("output" in funcs) and ("stride" not in funcs or "read" in funcs),
        "Pair read and output",
    )
    require(
        ("pool" in funcs) == bool({"sample", "read"} & funcs.keys()),
        "Supply pool for sample or read",
    )
    require("sample" not in funcs or "events" in funcs, "Submodule sampling requires events")
    return funcs


def signature(source):
    """Ignore comments, whitespace and the order of independent function definitions."""
    return {name: ast.dump(node) for name, node in parse(source).items()}


def changed(before, after):
    a, b = signature(before), signature(after)
    return {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}


def primitives(width=2048):
    import torch

    from _mxcore import mx

    def gram(x):
        h = torch.zeros((x.size(1), x.size(1)), device=x.device, dtype=torch.float32)
        for chunk in x.split(8192):
            y = chunk.float()
            h.addmm_(y.T, y)
        return h / len(x)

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

    def arange(x, n):
        require(type(n) is int and 0 < n <= 65536, "Invalid range")
        return torch.arange(n, device=x.device)

    return {
        "fp32": lambda x: x.float(),
        "bf16": lambda x: x.bfloat16(),
        "fp64": lambda x: x.double(),
        "total": lambda x: x.sum(dtype=torch.float64),
        "dot_last": lambda x, y: (x * y).sum(-1, keepdim=True),
        "top_indices": lambda x, k: x.topk(k, dim=-1).indices,
        "size": lambda x, d: x.size(d),
        "arange": arange,
        "index_select": torch.index_select,
        "scatter": torch.scatter,
        "take_columns": lambda x, idx: x.index_select(-1, idx),
        "expand": lambda x, shape: x.expand(shape),
        "narrow": torch.narrow,
        "as_long": lambda x: x.long(),
        "as_byte": lambda x: x.byte(),
        "as_short": lambda x: x.short(),
        "svd": lambda x: torch.linalg.svd(x, full_matrices=False),
        "det": torch.linalg.det,
        "qr": torch.linalg.qr,
        "sort": torch.sort,
        "remainder": torch.remainder,
        "floor_divide": torch.floor_divide,
        "sin": torch.sin,
        "cos": torch.cos,
        "cumsum": torch.cumsum,
        "equal": torch.eq,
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
    def __init__(self, source, width=2048):
        self.funcs = parse(source)
        self.bodies = {k: expand(f.body) for k, f in self.funcs.items()}
        self.ops = primitives(width)
        self.width = width
        self.calls = {k: 0 for k in self.funcs}
        self.trace = {}

    def online(self, name, inputs, *params):
        # Each interpreted invocation receives one token. No candidate-owned
        # operation can reduce over the hidden time or batch axes.
        import torch

        def row(*rows):
            result = self(name, *(v[None] for v in rows), *params)
            require(
                torch.is_tensor(result) and result.shape == (1, rows[0].shape[-1]),
                "Per-token output shape",
            )
            return result[0]

        shape = inputs[0].shape
        flat = [v.reshape(-1, shape[-1]) for v in inputs]
        out = torch.vmap(row, randomness="error", chunk_size=128)(*flat)
        return out.reshape(shape)

    def __call__(self, name, *inputs):
        self.calls[name] += 1
        values = dict(zip(SIGNATURES[name], inputs, strict=True))

        factors = {}
        observed = {}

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
                args = tuple(map(expr, v.args))
                out = self.ops[v.func.id](*args)
                if name == "reconstruct":
                    if v.func.id == "inverse_factor":
                        h = self.ops["gram"](inputs[0])
                        ratio = (
                            args[0].diagonal() - h.diagonal()
                        ).mean() / h.diagonal().mean().clamp_min(1e-20)
                        factors[id(out)] = (out, float(ratio))
                    elif v.func.id == "propagate" and id(args[1]) in factors:
                        observed[id(out)] = (out, factors[id(args[1])][1])
                return out
            raise ContractError("Invalid expression")

        for stmt in self.bodies[name]:
            result = expr(stmt.value)
            if isinstance(stmt, ast.Return):
                if name == "reconstruct":
                    self.trace.pop("ridge", None)
                    if id(result) in observed:
                        self.trace["ridge"] = observed[id(result)][1]
                return result
            values[stmt.targets[0].id] = result
