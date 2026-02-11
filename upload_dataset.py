import os
import polars as pl
from datasets import Dataset

for rawline in open(".env", "r"):
    line = rawline.strip()
    if line.startswith("#") or line == "":
        continue
    parts = line.split("=", 1)
    if len(parts) == 2:
        os.environ[parts[0]] = parts[1]

def upload_to_huggingface(hf_dataset):
    print("Iniciando upload para o Hugging Face Hub...")

    # CONFIGURAÇÕES DO UPLOAD
    HF_TOKEN = os.getenv("HF_TOKEN")
    REPO_ID = "pitagoras-alves/fake-emergencies-br"  # <--- NOME DO SEU DATASET NO HUB
    IS_PRIVATE = False

    # 3. Fazendo o Upload dos Dados (Parquet)
    # O método push_to_hub do dataset cuida de criar o repo se não existir
    hf_dataset.push_to_hub(
        REPO_ID,
        token=HF_TOKEN,
        private=IS_PRIVATE,
        embed_external_files=False,  # Como já embutimos os bytes no map, é False
    )

    print(
        f"Upload concluído com sucesso! Veja em: https://huggingface.co/datasets/{REPO_ID}"
    )


def push_metadata():
    from datasets import DatasetCard
    # CONFIGURAÇÕES DO UPLOAD
    HF_TOKEN = os.getenv(
        "HF_TOKEN"
    )  # Defina sua variável de ambiente HF_TOKEN com seu token do Hugging Face
    REPO_ID = "pitagoras-alves/fake-emergencies-br"  # <--- NOME DO SEU DATASET NO HUB

    # 1. Definindo os Metadados (YAML do README.md)
    card_data = CardData(
        language="pt",
        license="mit",
        task_categories=[
            "automatic-speech-recognition",
            "text-classification",
            "audio-classification",
        ],
        tags=["audio", "synthetic", "emergency-calls", "portuguese", "fake-data"],
        size_categories=["1K<n<10K"],  # Ajuste conforme o tamanho (n<1K, 1K<n<10K, etc)
        dataset_info={
            "features": [
                # --- Identificadores e Modelos ---
                {"name": "ID", "dtype": "string"},
                {"name": "modelo_texto", "dtype": "string"},
                {"name": "modelo_audio", "dtype": "string"},
                # --- O Áudio Principal ---
                {"name": "audio", "dtype": "audio"},
                # --- Conteúdo Textual ---
                {"name": "roteiro", "dtype": "string"},
                # Roteiro segmentado é uma lista de listas (lista de [personagem, fala])
                {"name": "roteiro_segmentado", "sequence": {"sequence": "string"}},
                # --- Classificação da Emergência ---
                {
                    "name": "natureza_inicial",
                    "dtype": "string",
                },  # Poderia ser class_label se fossem fixas
                {"name": "natureza_descricao", "dtype": "string"},
                # --- Participantes (Lista de Dicionários) ---
                # Mapeamos a estrutura interna do dicionário (pessoa, envolvimento)
                {
                    "name": "participacoes",
                    "sequence": [
                        {"name": "pessoa", "dtype": "string"},
                        {"name": "envolvimento", "dtype": "string"},
                    ],
                },
                # --- Perfil do Solicitante ---
                {"name": "nome_solicitante", "dtype": "string"},
                {"name": "idade_solicitante", "dtype": "int32"},
                {"name": "genero_solicitante", "dtype": "string"},
                {"name": "desespero_solicitante", "dtype": "int32"},  # Escala 0-10
                # --- Dados Geográficos (Endereço Principal) ---
                {"name": "endereco_completo", "dtype": "string"},
                {"name": "endereco_tipo", "dtype": "string"},
                {"name": "rua", "dtype": "string"},
                {
                    "name": "numero",
                    "dtype": "string",
                },  # String pois pode ter "S/N" ou "40B"
                {"name": "complemento", "dtype": "string"},
                {"name": "bairro", "dtype": "string"},
                {"name": "cidade", "dtype": "string"},
                {"name": "estado", "dtype": "string"},
                {"name": "CEP", "dtype": "string"},
                # Coordenadas é uma lista de floats [lat, lon]
                {"name": "coords", "sequence": "float32"},
                # --- Ponto de Referência ---
                {"name": "ponto_de_referencia", "dtype": "string"},
                {"name": "ponto_de_referencia_endereco_completo", "dtype": "string"},
                # Lista de tipos (tags) do local
                {"name": "ponto_de_referencia_tipos", "sequence": "string"},
                {"name": "ponto_de_referencia_distancia", "dtype": "float32"},
            ]
        },
    )

    # 2. Criando o conteúdo do Texto do Card
    description = """
    # Dataset de Chamadas de Emergência Sintéticas (PT-BR)

    Este dataset contém chamadas de emergência falsas geradas por IA, combinando geração de roteiros (Text Generation LLMs) e síntese de voz (TTS).
    
    ## Detalhes
    - **Audio:** 16kHz WAV
    - **Idioma:** Português (Brasil)
    - **Conteúdo:** Simulação de chamadas para bombeiros/polícia.
    - **Origem:** Dados 100% sintéticos gerados para fins de pesquisa em IA.

    ## Estrutura
    O dataset inclui (dentre outros) o áudio, a transcrição (roteiro), dados do solicitante simulado e localização geoespacial aproximada.
    """
    # 4. Fazendo o Upload do Card (README.md)
    # Criamos o objeto Card e fazemos o push separadamente para garantir a formatação
    card = DatasetCard.from_template(
        card_data, template_path=None, content=description  # Usa o padrão
    )

    card.push_to_hub(REPO_ID, token=HF_TOKEN)


if __name__ == "__main__":
    hf_dataset_path = "generated/fake_emergencies_classified.parquet"
    hf_dataset = Dataset.from_polars(pl.read_parquet(hf_dataset_path))
    upload_to_huggingface(hf_dataset)
    # push_metadata() #<- avoiding to push metadata for now
