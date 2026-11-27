import plotly.graph_objects as go
from plotly.subplots import make_subplots


def estilo_base(fig, tit="", alto=380):
    fig.update_layout(
        title=dict(text=tit, font=dict(size=16, color="#f8fafc")),
        height=alto,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.65)",
        font=dict(color="#cbd5e1"),
        margin=dict(l=30, r=30, t=50, b=30)
    )
    return fig


def graf_ej1(res):
    noms = [r["nom"] for r in res]
    pars = [r["par"] for r in res]
    macs = [r["mac"] for r in res]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Parámetros entrenables", "Operaciones MAC")
    )
    fig.add_trace(
        go.Bar(
            x=noms,
            y=pars,
            text=[f"{v:,}" for v in pars],
            textposition="outside",
            marker_color=["#38bdf8", "#64748b", "#34d399"]
        ),
        row=1,
        col=1
    )
    fig.add_trace(
        go.Bar(
            x=noms,
            y=macs,
            text=[f"{v:,}" for v in macs],
            textposition="outside",
            marker_color=["#f59e0b", "#64748b", "#a78bfa"]
        ),
        row=1,
        col=2
    )
    fig.update_layout(showlegend=False)
    return estilo_base(fig, "Complejidad por Capa", alto=400)


def graf_matriz(mat, tit, escala="Viridis", texto=True, alto=290, rect=None):
    txt = [[f"{int(v)}" if float(v).is_integer() else f"{v:.2f}" for v in fila] for fila in mat]
    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            text=txt if texto else None,
            texttemplate="%{text}" if texto else None,
            textfont=dict(size=14, color="#ffffff"),
            colorscale=escala,
            showscale=False
        )
    )
    fig.update_yaxes(autorange="reversed", showticklabels=False)
    fig.update_xaxes(showticklabels=False)
    if rect is not None:
        i, j, kh, kw = rect
        fig.add_shape(
            type="rect",
            x0=j - 0.5,
            y0=i - 0.5,
            x1=j + kw - 0.5,
            y1=i + kh - 0.5,
            line=dict(color="#facc15", width=4)
        )
    return estilo_base(fig, tit, alto=alto)


def graf_ej3(densa, conv):
    vals = [densa, conv]
    etiq = ["Capa Densa", "Capa Convolucional"]
    fig = go.Figure(
        data=go.Bar(
            x=etiq,
            y=vals,
            text=[f"{v:,}" for v in vals],
            textposition="outside",
            marker_color=["#f43f5e", "#10b981"]
        )
    )
    fig.update_yaxes(type="log", title="Parámetros (escala logarítmica)")
    return estilo_base(fig, "Comparación de Parámetros", alto=400)


def graf_ej4(hist, canales, vgg, conv5):
    capas = [h[0] for h in hist]
    tams = [h[1] for h in hist]
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Crecimiento del Campo Receptivo", "Parámetros: VGG (18C²) vs 5×5 (25C²)")
    )
    fig.add_trace(
        go.Scatter(
            x=capas,
            y=tams,
            mode="lines+markers+text",
            text=[f"{t}×{t}" for t in tams],
            textposition="top center",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=10)
        ),
        row=1,
        col=1
    )
    fig.add_trace(
        go.Scatter(
            x=canales,
            y=conv5,
            name="Una Conv 5×5 (25C²)",
            line=dict(color="#f43f5e", width=3)
        ),
        row=1,
        col=2
    )
    fig.add_trace(
        go.Scatter(
            x=canales,
            y=vgg,
            name="Dos Conv 3×3 - VGG (18C²)",
            line=dict(color="#10b981", width=3)
        ),
        row=1,
        col=2
    )
    fig.update_xaxes(title_text="Capas apiladas", row=1, col=1)
    fig.update_yaxes(title_text="Tamaño (N×N)", row=1, col=1)
    fig.update_xaxes(title_text="Canales (C)", row=1, col=2)
    fig.update_yaxes(title_text="Parámetros", row=1, col=2)
    return estilo_base(fig, "Análisis de Campo Receptivo y Eficiencia VGG", alto=420)


def graf_ciber(x, ruido, x_adv, eps):
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Original (x)", "Perturbación sign(∇J)", f"Adversarial (ε={eps})")
    )
    fig.add_trace(go.Heatmap(z=x, colorscale="Gray", showscale=False), row=1, col=1)
    fig.add_trace(go.Heatmap(z=ruido, colorscale="RdBu", showscale=False), row=1, col=2)
    fig.add_trace(go.Heatmap(z=x_adv, colorscale="Gray", showscale=False), row=1, col=3)
    for col in [1, 2, 3]:
        fig.update_yaxes(autorange="reversed", showticklabels=False, row=1, col=col)
        fig.update_xaxes(showticklabels=False, row=1, col=col)
    return estilo_base(fig, "Simulación de Ataque Adversarial FGSM", alto=360)


def graf_malware(img):
    fig = go.Figure(data=go.Heatmap(z=img, colorscale="Gray", showscale=False))
    fig.update_yaxes(autorange="reversed", showticklabels=False)
    fig.update_xaxes(showticklabels=False)
    return estilo_base(fig, "Representación de Binario en Escala de Grises", alto=360)