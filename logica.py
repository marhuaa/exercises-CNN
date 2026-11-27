import numpy as np


def calc_capas(dim_ini, capas):
    h, w, c = dim_ini
    res = []
    for capa in capas:
        tipo = capa["tipo"]
        k = capa["k"]
        s = capa["s"]
        p = capa.get("p", 0)
        h_sal = (h - k + 2 * p) // s + 1
        w_sal = (w - k + 2 * p) // s + 1
        if tipo == "conv":
            f = capa["f"]
            par = (k * k * c + 1) * f
            mac = h_sal * w_sal * (k * k) * c * f
            c_sal = f
        else:
            par = 0
            mac = 0
            c_sal = c
        res.append({
            "nom": capa["nom"],
            "ent": f"{h}×{w}×{c}",
            "sal": f"{h_sal}×{w_sal}×{c_sal}",
            "par": par,
            "mac": mac
        })
        h, w, c = h_sal, w_sal, c_sal
    return res


def conv2d_np(ent, ker, s=1, p=0):
    if p > 0:
        ent_p = np.pad(ent, ((p, p), (p, p)), mode="constant")
    else:
        ent_p = ent
    h, w = ent_p.shape
    kh, kw = ker.shape
    h_sal = (h - kh) // s + 1
    w_sal = (w - kw) // s + 1
    sal = np.zeros((h_sal, w_sal), dtype=float)
    for i in range(h_sal):
        for j in range(w_sal):
            reg = ent_p[i * s:i * s + kh, j * s:j * s + kw]
            sal[i, j] = np.sum(reg * ker)
    return sal


def conv2d_paso(ent, ker, paso):
    h, w = ent.shape
    kh, kw = ker.shape
    w_sal = w - kw + 1
    i = paso // w_sal
    j = paso % w_sal
    reg = ent[i:i + kh, j:j + kw]
    prod = reg * ker
    val = float(np.sum(prod))
    return i, j, reg, prod, val


def im2col_demo(ent, k=3, s=1):
    h, w = ent.shape
    h_sal = (h - k) // s + 1
    w_sal = (w - k) // s + 1
    cols = []
    for i in range(h_sal):
        for j in range(w_sal):
            reg = ent[i * s:i * s + k, j * s:j * s + k]
            cols.append(reg.flatten())
    return np.array(cols).T


def relu(mat):
    return np.maximum(0, mat)


def maxpool2d(mat, k=2, s=1):
    h, w = mat.shape
    h_sal = (h - k) // s + 1
    w_sal = (w - k) // s + 1
    sal = np.zeros((h_sal, w_sal), dtype=float)
    for i in range(h_sal):
        for j in range(w_sal):
            reg = mat[i * s:i * s + k, j * s:j * s + k]
            sal[i, j] = np.max(reg)
    return sal


def ej2_datos():
    ent = np.array([
        [1, 2, 0, 1, 3],
        [0, 1, 3, 1, 0],
        [2, 1, 0, 2, 1],
        [1, 0, 1, 3, 2],
        [0, 2, 1, 0, 1]
    ], dtype=float)
    ker = np.array([
        [1, 0, -1],
        [1, 0, -1],
        [1, 0, -1]
    ], dtype=float)
    return ent, ker


def ej3_comp(h=224, w=224, c=3, n=64, k=3):
    densa = (h * w * c) * n + n
    conv = (k * k * c + 1) * n
    razon = densa / conv
    return densa, conv, razon


def ej4_campo(num=3, k=3, s=1):
    tam = 1
    salto = 1
    hist = []
    for i in range(1, num + 1):
        tam = tam + (k - 1) * salto
        salto = salto * s
        hist.append((i, tam))
    canales = np.arange(16, 257, 16)
    vgg = 18 * (canales ** 2)
    conv5 = 25 * (canales ** 2)
    return hist, canales, vgg, conv5


def sim_fgsm(eps=0.15):
    np.random.seed(42)
    x = np.zeros((28, 28))
    x[6:22, 11:17] = 0.85
    x[11:17, 6:22] = 0.85
    grad = np.random.randn(28, 28)
    ruido = np.sign(grad)
    x_adv = np.clip(x + eps * ruido, 0, 1)
    return x, ruido, x_adv


def bin_a_img(tam=32, semilla=7):
    np.random.seed(semilla)
    datos = np.random.randint(0, 256, size=(tam * tam,), dtype=np.uint8)
    return datos.reshape((tam, tam))


def validar_torch(tam=8, k=3, s=2, p=1):
    np.random.seed(10)
    ent = np.random.randn(tam, tam).astype(np.float32)
    ker = np.random.randn(k, k).astype(np.float32)
    res_np = conv2d_np(ent, ker, s=s, p=p)
    try:
        import torch
        import torch.nn.functional as F
        t_ent = torch.tensor(ent).unsqueeze(0).unsqueeze(0)
        t_ker = torch.tensor(ker).unsqueeze(0).unsqueeze(0)
        res_pt = F.conv2d(t_ent, t_ker, stride=s, padding=p).squeeze().numpy()
        err = float(np.max(np.abs(res_np - res_pt)))
        return True, res_np, res_pt, err
    except ImportError:
        return False, res_np, None, None