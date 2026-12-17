"""Demonstração: desvio de prazo de atividades de obra (modelo T2: árvore com atributos + texto).

Entrada: só informação disponível ANTES da execução. Saída: razão estimada entre duração real e estimada,
com faixa de 80% calculada a partir dos erros do modelo na validação.
"""
import os
import joblib
import numpy as np
import gradio as gr
from fastembed import TextEmbedding

B = joblib.load("modelo_t2.joblib")
ENC = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")
Q = B["quantiles"]
BANDA = float(np.log(1.1))  # faixa de ±10% que define "no prazo" (escolha do projeto)

ROTULO_CTYPE = {"NA": "Sem informação"}
CTYPE = [(ROTULO_CTYPE.get(v, v), v) for v in B["cat_vals"]["ctype"]]
PTYPE = B["cat_vals"]["ptype"]
REGION = B["cat_vals"]["region"]


def montar_x(ode, n_pred, ano, conc, region, ptype, ctype, desc):
    nums = {"lode": np.log(max(float(ode), 1.0)), "lnp": np.log1p(max(float(n_pred), 0.0)),
            "ano_planejado": float(ano), "conc_plan": float(conc)}
    xn = [(nums[c] - B["mu"][c]) / B["sd"][c] for c in B["num"]]
    xo = np.zeros(len(B["oh_cols"]), dtype="float32")
    for col, val in (("region", region), ("ptype", ptype), ("ctype", ctype)):
        nome = f"{col}_{val}"
        if nome in B["oh_cols"]:
            xo[B["oh_cols"].index(nome)] = 1.0
    z = np.array(list(ENC.embed([desc or ""])))
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    p = B["pca"].transform(B["scaler"].transform(z))[0]
    return np.hstack([xn, xo, p]).astype("float32")[None, :]


def prever(ode, n_pred, ano, conc, region, ptype, ctype, desc):
    if ode is None or ode < 1:
        return "Informe uma duração estimada de pelo menos 1 dia."
    y = float(B["model"].predict(montar_x(ode, n_pred, ano, conc, region, ptype, ctype, desc))[0])
    razao = float(np.exp(y))
    lo, hi = float(np.exp(y + Q["0.1"])), float(np.exp(y + Q["0.9"]))
    if y > BANDA:
        faixa = "**tende a atrasar**"
    elif y < -BANDA:
        faixa = "**tende a terminar adiantada**"
    else:
        faixa = "**tende a terminar no prazo** (dentro de ±10%)"
    return (
        f"### Estimativa: {faixa}\n\n"
        f"- Duração estimada no plano: **{ode:g} dias**\n"
        f"- Duração real esperada: **{ode * razao:.1f} dias** ({(razao - 1) * 100:+.0f}% sobre o plano)\n"
        f"- Faixa típica de erro: **{ode * lo:.1f} a {ode * hi:.1f} dias**\n\n"
        "**Como ler:** a faixa foi calculada para cobrir 80% dos casos na validação, mas nos dados de teste "
        "cobriu só 68% das atividades (84% em média por projeto): é otimista. "
        "A faixa é larga porque o modelo erra bastante. Nos dados de teste, o erro médio dele "
        "(0,652 na escala logarítmica) é praticamente igual ao da regra \"vai terminar no prazo\" (0,655). "
        "Use como apoio para revisar o cronograma, nunca como previsão firme e nunca para avaliar equipes."
    )


with gr.Blocks(title="Desvio de prazo em obras") as demo:
    gr.Markdown(
        "# Desvio de prazo de atividades de obra\n"
        "Preencha o que se sabe **antes** da execução. O modelo foi treinado com 299 projetos de obras "
        "no Reino Unido (descrições em inglês). Projeto acadêmico de deep learning."
    )
    with gr.Row():
        with gr.Column():
            ptype = gr.Dropdown(PTYPE, value="Rail" if "Rail" in PTYPE else PTYPE[0], label="Tipo de obra")
            region = gr.Dropdown(REGION, value=REGION[0], label="Região")
            ctype = gr.Dropdown(CTYPE, value="NA", label="Tipo de contrato")
            desc = gr.Textbox(label="Descrição da atividade (em inglês)", value="install drainage pipework", lines=2)
        with gr.Column():
            ode = gr.Number(value=20, minimum=1, precision=0, label="Duração estimada (dias)")
            n_pred = gr.Number(value=1, minimum=0, precision=0, label="Número de atividades predecessoras")
            ano = gr.Number(value=int(B["med"]["ano_planejado"]), precision=0, label="Ano planejado")
            conc = gr.Slider(0, 1, value=round(B["med"]["conc_plan"], 3), step=0.005,
                             label="Concorrência planejada (0 a 1)",
                             info="Na dúvida, deixe o valor padrão (mediana dos dados).")
    botao = gr.Button("Estimar", variant="primary")
    saida = gr.Markdown()
    botao.click(prever, [ode, n_pred, ano, conc, region, ptype, ctype, desc], saida)
    gr.Markdown(
        "**Limites:** dados de duas empresas britânicas; datas reais imperfeitas; o texto em português "
        "não funciona bem (o modelo de texto é em inglês); o tipo de obra pesa mais que a descrição."
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
