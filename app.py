import streamlit as st
from transformers import pipeline


# -------------------------------------------------------------------
# O QUE É UM TRANSFORMER? (Notas para apresentação ao professor)
# -------------------------------------------------------------------
# A arquitetura Transformer, introduzida pelo Google no artigo
# "Attention Is All You Need" (2017), revolucionou o Processamento
# de Linguagem Natural (NLP). 
#
# Principais características:
# 1. Processamento Paralelo: Ao contrário das redes sequenciais 
#    antigas (como RNNs e LSTMs), os Transformers processam todas 
#    as palavras da sequência de texto de forma simultânea.
# 2. Mecanismo de Auto-Atenção (Self-Attention): Permite à rede 
#    avaliar o peso ou a importância de cada palavra em relação às 
#    outras na mesma frase, capturando de forma profunda o 
#    contexto global de um texto.
#
# O Modelo Utilizado:
# Usamos o 'nlptown/bert-base-multilingual-uncased-sentiment', 
# baseado na arquitetura BERT (um Transformer clássico). Esse 
# modelo foi ajustado (fine-tuned) especificamente com milhares 
# de avaliações em diversos idiomas para prever o sentimento de 
# um texto em uma escala de 1 a 5 estrelas.
# -------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Carrega o modelo Transformer do Hugging Face.
    O decorador @st.cache_resource garante que o modelo só seja
    baixado e carregado na memória na primeira vez que a aplicação
    rodar ou quando houver uma reinicialização do servidor. Isso
    otimiza muito a performance e o uso de memória no Streamlit.
    """
    model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
    # Inicializa o pipeline de análise de sentimentos com o modelo pre-treinado
    return pipeline("sentiment-analysis", model=model_name)


def main():
    st.set_page_config(
        page_title="Análise de Sentimento com Transformer",
        page_icon="🤖"
    )
    
    st.title("Análise de Sentimento multilingue")
    st.write(
        "Insira um texto (em Português, Inglês, Espanhol, etc.) para que "
        "a Inteligência Artificial identifique qual o sentimento predominante."
    )

    # Carregamento do modelo com feedback na interface
    try:
        with st.spinner("Carregando modelo Transformer (pode demorar na primeira execução)..."):
            analyzer = load_model()
    except Exception as e:
        st.error(f"Erro ao inicializar o modelo: {e}")
        return

    # Campo de entrada de texto
    user_text = st.text_area(
        "Digite seu texto abaixo:",
        placeholder="Ex: O serviço de atendimento ao cliente foi excelente e muito rápido!",
        height=150
    )

    # Botão para processamento
    if st.button("Analisar Sentimento"):
        if not user_text.strip():
            st.warning("Por favor, digite um texto para realizar a análise.")
        else:
            # Feedback visual durante a análise
            with st.spinner("Analisando o contexto com o mecanismo de Attention..."):
                # O pipeline de classificação retorna uma lista de resultados.
                # Como passamos apenas um texto, pegamos o índice [0].
                result = analyzer(user_text)[0]
                
            label = result['label']  # Ex: '5 stars'
            score = result['score']  # Ex: 0.854

            # O label do modelo vem no formato "X stars", onde X é de 1 a 5.
            # Convertendo a primeira letra/número para inteiro para avaliar a polaridade.
            stars = int(label.split()[0])
            
            st.markdown("---")
            st.subheader("Resultados da Avaliação")
            
            # Exibição dos dados usando colunas
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(label="Classificação do Modelo", value=label)
            
            with col2:
                st.metric(label="Confiança (Score)", value=f"{score * 100:.2f}%")
            
            # Feedback visual colorido indicando o sentimento geral
            if stars >= 4:
                st.success("Sentimento Positivo detectado! 🌟")
            elif stars == 3:
                st.info("Sentimento Neutro detectado. ⚖️")
            else:
                st.error("Sentimento Negativo detectado. ⚠️")


if __name__ == "__main__":
    main()
