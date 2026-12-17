"""第 15、19 节的纯 Python 梯度自检。运行 python verify_gradients.py。"""
from math import isclose


def check(name, loss, params, grads):
    eps = 1e-6
    errors = []
    if len(params) != len(grads):
        raise ValueError("梯度维度不一致")
    for i, grad in enumerate(grads):
        a, b = params.copy(), params.copy()
        a[i] += eps
        b[i] -= eps
        num = (loss(a) - loss(b)) / (2 * eps)
        errors.append(abs(num - grad))
        print(f"{name}[{i:2}]  analytic={grad: .8f}  numerical={num: .8f}")
        if not isclose(num, grad, abs_tol=1e-8, rel_tol=1e-7):
            raise ArithmeticError(f"{name}[{i}] 梯度不一致")
    print(f"{name} max absolute error = {max(errors):.3g}")


x = [-0.2, 0.6, -0.3]
# 参数依次为 W1 按行展开的 6 个值、b1 的两个值、W2 的两个值和 b2。
params = [-1, 2, -1, 1, 1, 1, -0.1, -0.2, 0.5, -0.3, 0.1]


def forward(p):
    z = [sum(p[3*i+j] * x[j] for j in range(3)) + p[6+i] for i in range(2)]
    h = [max(0, v) for v in z]
    y = p[8]*h[0] + p[9]*h[1] + p[10]
    return z, h, y


def loss(p):
    return (forward(p)[2] - 1.0)**2


def backprop(p):
    z, h, y = forward(p)
    d2 = 2 * (y - 1)
    d1 = [p[8+i] * d2 * (z[i] > 0) for i in range(2)]
    return [d*v for d in d1 for v in x] + d1 + [d2*v for v in h] + [d2]


def physical_loss(p):
    return (p[0]-1)**2 + (0.2*p[0]+0.5*p[1]-0.5)**2


if __name__ == "__main__":
    g = backprop(params)
    check("network", loss, params, g)
    single = params.copy()
    single[8] -= 0.1*g[8]
    updated = [w-0.1*dw for w, dw in zip(params, g)]
    for label, p, expected in [
        ("initial", params, 0.9),
        ("one weight", single, 0.9512),
        ("all weights and biases", updated, 0.9791268),
    ]:
        y = forward(p)[2]
        print(f"{label}: prediction={y:.8f}  loss={loss(p):.12g}")
        if not isclose(y, expected, abs_tol=1e-12):
            raise ArithmeticError(label)
    check("physical layer", physical_loss, [1., 0.8], [0.04, 0.10])
