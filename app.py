import streamlit as st
import numpy as np
import logica as lg
import graficos as gf


st.set_page_config(
    page_title="Laboratorio Didáctico CNN",
    page_icon="",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1120 0%, #0f172a 60%, #1e1b4b 100%);
    color: #e2e8f0;
}
.titulo {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(90deg, #38bdf8, #818cf8, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.subtitulo {
    color: #94a3b8;
    font-size: 1rem;
    margin-bottom: 1.5rem;
}
.tarjeta {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 14px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1rem;
}
[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 12px;
    padding: 0.8rem 1rem;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="titulo">Laboratorio Didáctico de Redes Convolucionales (CNN)</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitulo">Simulador interactivo de arquitectura, convolución 2D, eficiencia y ciberseguridad</div>', unsafe_allow_html=True)

modulo = st.sidebar.radio(
    "Módulos del Laboratorio",
    [
        "1. Dimensiones, Parámetros y MACs",
        "2. Convolución Paso a Paso",
        "3. Densa vs. Convolucional",
        "4. Campo Receptivo y VGG",
        "5. Ciberseguridad (FGSM y Malware)",
        "6. Práctica: NumPy vs. PyTorch"
    ]
)

if modulo == "1. Dimensiones, Parámetros y MACs":
    st.subheader("Ejercicio 1: Dimensiones, Parámetros y Operaciones MAC")
    st.latex(r"O = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1 \qquad \text{MACs} = H_{out} \cdot W_{out} \cdot K^2 \cdot C_{in} \cdot C_{out}")

    c1, c2, c3 = st.columns(3)
    w_ini = c1.number_input("Ancho/Alto inicial", 8, 256, 32, step=8)
    c_ini = c2.number_input("Canales iniciales", 1, 16, 3)
    f1 = c3.number_input("Filtros Conv1 (5×5, S=1, P=2)", 4, 128, 16, step=4)

    capas = [
        {"nom": "Conv1 (5×5)", "tipo": "conv", "f": int(f1), "k": 5, "s": 1, "p": 2},
        {"nom": "MaxPool (2×2)", "tipo": "pool", "k": 2, "s": 2, "p": 0},
        {"nom": "Conv2 (3×3)", "tipo": "conv", "f": 32, "k": 3, "s": 2, "p": 1}
    ]
    res = lg.calc_capas((int(w_ini), int(w_ini), int(c_ini)), capas)

    m1, m2, m3 = st.columns(3)
    m1.metric("Salida Final", res[-1]["sal"])
    m2.metric("Parámetros Totales", f"{sum(r['par'] for r in res):,}")
    m3.metric("MACs en Conv1", f"{res[0]['mac']:,}")

    st.table(res)
    st.plotly_chart(gf.graf_ej1(res), use_container_width=True)

    st.markdown("""
    <div class="tarjeta">
    <b>Variante Arquitectura / GPU (im2col + GEMM):</b><br>
    <code>im2col</code> extrae cada ventana local de la imagen y la aplana como una columna de una matriz grande.
    Así, la convolución deja de ser un bucle anidado y se convierte en una única multiplicación de matrices (<b>GEMM</b>),
    operación altamente paralelizable en los núcleos tensoriales y memoria compartida de una GPU.
    </div>
    """, unsafe_allow_html=True)

elif modulo == "2. Convolución Paso a Paso":
    st.subheader("Ejercicio 2: Convolución 2D, ReLU y MaxPool")
    ent, ker = lg.ej2_datos()
    mapa = lg.conv2d_np(ent, ker, s=1, p=0)
    act = lg.relu(mapa)
    pool = lg.maxpool2d(act, k=2, s=1)

    paso = st.slider("Desplazar ventana del kernel sobre la entrada (paso 0 a 8)", 0, 8, 0)
    i, j, reg, prod, val = lg.conv2d_paso(ent, ker, paso)

    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(gf.graf_matriz(ent, "Entrada 5×5 (ventana activa)", rect=(i, j, 3, 3)), use_container_width=True)
    c2.plotly_chart(gf.graf_matriz(ker, "Kernel 3×3 (bordes verticales)", escala="RdBu"), use_container_width=True)
    c3.plotly_chart(gf.graf_matriz(prod, f"Producto elemento a elemento -> Suma = {int(val)}", escala="Plasma"), use_container_width=True)

    st.markdown("---")
    r1, r2, r3 = st.columns(3)
    r1.plotly_chart(gf.graf_matriz(mapa, "(a) Mapa de características 3×3"), use_container_width=True)
    r2.plotly_chart(gf.graf_matriz(act, "(b) Después de ReLU 3×3", escala="Teal"), use_container_width=True)
    r3.plotly_chart(gf.graf_matriz(pool, "(c) MaxPool 2×2 (S=1)", escala="Greens"), use_container_width=True)   
    with st.expander("Ver transformación im2col aplicada a esta entrada 5×5"):
        col_mat = lg.im2col_demo(ent, k=3, s=1)
        st.write(f"Matriz im2col generada: {col_mat.shape[0]} filas (kernel 3×3 aplanado) × {col_mat.shape[1]} columnas (9 posiciones).")
        st.dataframe(col_mat.astype(int), use_container_width=True)

elif modulo == "3. Densa vs. Convolucional":
    st.subheader("Ejercicio 3: ¿Por qué Convolución y no Capa Densa?")
    c1, c2, c3 = st.columns(3)
    lado = c1.slider("Tamaño de imagen (H = W)", 32, 512, 224, step=32)
    filtros = c2.slider("Neuronas / Filtros", 16, 256, 64, step=16)
    k = c3.selectbox("Tamaño del kernel", [3, 5, 7], index=0)

    densa, conv, razon = lg.ej3_comp(lado, lado, 3, filtros, k)

    m1, m2, m3 = st.columns(3)
    m1.metric("Capa Densa", f"{densa:,}")
    m2.metric("Capa Convolucional", f"{conv:,}")
    m3.metric("Factor de Reducción", f"{razon:,.1f}× menos")

    st.plotly_chart(gf.graf_ej3(densa, conv), use_container_width=True)
    st.markdown("""
    <div class="tarjeta">
    <b>Fundamento conceptual:</b><br>
    1. <b>Conectividad local:</b> cada neurona convolucional solo observa una vecindad pequeña (ej. 3×3), no toda la imagen.<br>
    2. <b>Compartición de pesos:</b> el mismo filtro recorre toda la imagen, evitando multiplicar los parámetros por el número total de píxeles.
    </div>
    """, unsafe_allow_html=True)

elif modulo == "4. Campo Receptivo y VGG":
    st.subheader("Ejercicio 4: Campo Receptivo y Eficiencia VGG")
    num_capas = st.slider("Número de capas Conv 3×3 apiladas (S=1)", 1, 6, 3)
    hist, canales, vgg, conv5 = lg.ej4_campo(num=num_capas, k=3, s=1)

    m1, m2, m3 = st.columns(3)
    m1.metric("Campo Receptivo Actual", f"{hist[-1][1]}×{hist[-1][1]}")
    m2.metric("Ahorro VGG (2× 3×3 vs 1× 5×5)", "28% menos parámetros")
    m3.metric("No-linealidades extra", "+1 capa ReLU")

    st.plotly_chart(gf.graf_ej4(hist, canales, vgg, conv5), use_container_width=True)

elif modulo == "5. Ciberseguridad (FGSM y Malware)":
    st.subheader("Variante Ciberseguridad: Ataque FGSM y Detección de Malware")
    st.latex(r"x' = x + \epsilon \cdot \text{sign}(\nabla_x J(\theta, x, y))")

    eps = st.slider("Intensidad de perturbación adversarial (ε)", 0.0, 0.5, 0.15, step=0.05)
    x, ruido, x_adv = lg.sim_fgsm(eps=eps)
    st.plotly_chart(gf.graf_ciber(x, ruido, x_adv, eps), use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns([1, 2])
    with c1:
        tam = st.selectbox("Resolución de imagen del binario", [16, 32, 64], index=1)
        sem = st.number_input("Muestra de binario (semilla)", 1, 99, 7)
        st.markdown("""
        <div class="tarjeta">
        <b>Malware a Escala de Grises:</b><br>
        Cada byte del archivo ejecutable (0–255) se mapea a un píxel. Las familias de malware conservan texturas
        visuales similares en sus secciones (.text, .data), permitiendo clasificarlas con una CNN sin ejecutarlas.
        </div>
        """, unsafe_allow_html=True)
    with c2:
        img_mal = lg.bin_a_img(tam=tam, semilla=int(sem))
        st.plotly_chart(gf.graf_malware(img_mal), use_container_width=True)

elif modulo == "6. Práctica: NumPy vs. PyTorch":
    st.subheader("Opción Práctica: Validación Conv2D NumPy vs. PyTorch")
    c1, c2, c3 = st.columns(3)
    tam = c1.slider("Tamaño de entrada aleatoria", 5, 16, 8)
    s = c2.selectbox("Stride (S)", [1, 2], index=1)
    p = c3.selectbox("Padding (P)", [0, 1, 2], index=1)

    ok, res_np, res_pt, err = lg.validar_torch(tam=tam, k=3, s=s, p=p)

    if ok:
        st.success(f"Validación exitosa frente a torch.nn.functional.conv2d — Error máximo absoluto: {err:.2e}")
        g1, g2 = st.columns(2)
        g1.plotly_chart(gf.graf_matriz(res_np, "Salida NumPy (desde cero)"), use_container_width=True)
        g2.plotly_chart(gf.graf_matriz(res_pt, "Salida PyTorch (conv2d)"), use_container_width=True)
    else:
        st.warning("PyTorch no está instalado. Instala con `pip install torch` para comparar el error numérico.")
        st.plotly_chart(gf.graf_matriz(res_np, "Salida NumPy (desde cero)"), use_container_width=True)