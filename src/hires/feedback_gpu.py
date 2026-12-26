import triton
import triton.language as tl


@triton.jit
def _block(X, U, S, C, E, N, CS, ES, R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    j = tl.arange(0, 32)
    ok = r < N
    x = tl.load(X + r[:, None] * 32 + j[None, :], mask=ok[:, None], other=0.0)
    scale = tl.load(S + r, mask=ok, other=1.0)
    for k in range(32):
        v = tl.sum(tl.where(j[None, :] == k, x, 0.0), axis=1)
        a = tl.abs(v / scale)
        i = tl.where(
            a >= 5.0,
            7,
            tl.where(
                a >= 3.5,
                6,
                tl.where(
                    a >= 2.5,
                    5,
                    tl.where(
                        a >= 1.75,
                        4,
                        tl.where(a >= 1.25, 3, tl.where(a >= 0.75, 2, tl.where(a >= 0.25, 1, 0))),
                    ),
                ),
            ),
        )
        m = tl.where(i <= 4, i * 0.5, tl.where(i == 5, 3.0, tl.where(i == 6, 4.0, 6.0)))
        err = v - tl.where(v < 0, -m, m) * scale
        tl.store(C + r * CS + k, i + tl.where(v < 0, 8, 0), mask=ok)
        tl.store(E + r * ES + k, err, mask=ok)
        u = tl.load(U + k * 32 + j)
        x = x - err[:, None] * u[None, :]


def block(x, u, s, c, e):
    assert x.is_contiguous() and u.is_contiguous() and s.is_contiguous()
    _block[(triton.cdiv(len(x), 8),)](
        x, u, s, c, e, len(x), c.stride(0), e.stride(0), 8, num_warps=2, enable_fp_fusion=False
    )
