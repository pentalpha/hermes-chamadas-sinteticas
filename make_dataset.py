from glob import glob
import json
import os
import datasets as dts
import pandas as pd
from datasets import Dataset, Audio
from tqdm import tqdm
from huggingface_hub import HfApi, CardData, DatasetCard

for rawline in open('.env', 'r'):
    line = rawline.strip()
    if line.startswith('#') or line == '':
        continue
    parts = line.split('=', 1)
    if len(parts) == 2:
        os.environ[parts[0]] = parts[1] 

"""
Exemplo de entrada no dataset json:
{
        "Emergencia": {
            "Endereco": {
                "descricao": "Avenida Arthur Bernardes, Número 490, Porteirinha",
                "desc_tipo": "rua_numero_cidade",
                "rua": "Avenida Arthur Bernardes",
                "numero": "490",
                "bairro": "",
                "cidade": "Porteirinha",
                "estado": "Minas Gerais",
                "CEP": "39520-000",
                "coords": [
                    -15.7396419,
                    -43.0241233
                ],
                "ref_name": "Rei das Tintas Porteirinha",
                "ref_endereco_completo": "Avenida Arthur Bernardes, 480, Porteirinha",
                "ref_tipos": [
                    "home_goods_store",
                    "general_contractor",
                    "store",
                    "point_of_interest",
                    "establishment"
                ],
                "ref_distancia": 12.332517594751963,
                "complemento": ""
            },
            "Natureza": {
                "Prioridade": "Média",
                "Natureza": "Captura/resgate de Animal",
                "TiposAgencia": "GM;CdBM;PM",
                "Descrição": "Resgate de animal em perigo"
            },
            "Duração da Ligacao (Minutos)": 2.9,
            "Hora": "6h44min"
        },
        "Perfil do Solicitante": {
            "Nome Solicitante": "Sr. João Vitor Leão",
            "Idade": 21,
            "Genero": "H",
            "Numero": "9 9698-6391",
            "Instrucao": "Ensino Fundamental",
            "Nível de Desespero/Estresse/Medo (0 a 10)": 1
        },
        "roteiro": "Operador: Corpo de Bombeiros, qual a sua emergência?\nSolicitante: Oi, bom dia. Meu nome é João Vitor, tô ligando porque tem um animal preso aqui na Avenida Arthur Bernardes, número 490, em Porteirinha.\nOperador: Que tipo de animal está preso, senhor?\nSolicitante: Parece ser um gato de rua. Ele tava se escondendo num buraco perto da loja Rei das Tintas e ficou preso, não tá conseguindo sair.\nOperador: Entendi. Ele está ferido ou apenas preso?\nSolicitante: Eu não tenho certeza, mas ele tá miando muito. Dá pra ver que tá assustado.\nOperador: O senhor consegue se aproximar com segurança?\nSolicitante: Sim, já tentei me aproximar, mas ele se encolheu. Tô com medo de machucá-lo.\nOperador: Compreendo. Vamos enviar uma equipe pra avaliar e resgatar o gato. Por favor, permaneça no local ou deixe algum responsável por perto.\nSolicitante: Combinado. Eu vou ficar aqui esperando.\nOperador: Obrigado pela sua ligação. Vamos enviar nossos profissionais o mais rápido possível.\nSolicitante: Obrigado. Vou aguardar.",
        "participacoes": [
            {
                "pessoa": "Sr. João Vitor Leão",
                "envolvimento": "Comunicante"
            }
        ],
        "index": 1,
        "VozAzureSolicitante": "pt-BR-HumbertoNeural",
        "VozGeminiSolicitante": "Fenrir",
        "VozAzureOperador": "pt-BR-BrendaNeural",
        "VozGeminiOperador": "Sadaltager",
        "AudioAzure": "generated/o1/azure_speech/1.wav",
        "AudioGemini": "generated/o1/gemini_speech/1.wav",
        "Roteiro Segmentado": [
            [
                "Operador",
                "Corpo de Bombeiros, qual a sua emergência?"
            ],
            [
                "Solicitante",
                "Oi, bom dia. Meu nome é João Vitor, tô ligando porque tem um animal preso aqui na Avenida Arthur Bernardes, número 490, em Porteirinha."
            ]
"""

def create_parquet():
    generated_dir = 'generated'
    files = glob(generated_dir+'/*/chamadas_roteirizadas_com_voz.json')
    dataset_dirs = [os.path.dirname(f) for f in files]

    colunas_para_criar = ['ID', 'modelo_texto', 'modelo_audio',
        'audio', 'roteiro_segmentado',
        'natureza_inicial', 'natureza_descricao',
        'participacoes',
        'nome_solicitante', 'idade_solicitante', 'genero_solicitante', 
        'endereco_completo', 'endereco_tipo',
        'desespero_solicitante', 'roteiro',
        'rua', 'numero', 'complemento', 'bairro', 'cidade',
        'estado', 'CEP', 'coords', 
        'ponto_de_referencia', 'ponto_de_referencia_endereco_completo',
        'ponto_de_referencia_tipos', 'ponto_de_referencia_distancia',
    ]

    valores_colunas = {col: [] for col in colunas_para_criar}

    for dataset_dir, dataset_file in zip(dataset_dirs, files):
        json_dict = json.load(open(dataset_file, 'r', encoding='utf-8'))
        print(dataset_file)
        text_model = dataset_dir.split('/')[-1]
        for emergencia in json_dict:
            audio_cols = ['AudioGemini', 'AudioAzure', 'Audio']
            for ac in audio_cols:
                if not ac in emergencia:
                    continue
                audio_path = emergencia[ac]
                if not os.path.exists(audio_path):
                    continue
                audio_model = audio_path.split('/')[-2]
                if audio_model == 'gemini_speech':
                    audio_model = 'gemini-2.5-pro-tts'
                elif audio_model == 'azure_speech':
                    audio_model = 'azure-speech-2025'
                emergencia_data = emergencia['Emergencia']
                perfil_solicitante = emergencia['Perfil do Solicitante']
                endereco = emergencia_data['Endereco']
                natureza = emergencia_data['Natureza']

                index_full = text_model + '_' + str(emergencia['index'])

                valores_colunas['ID'].append(index_full)
                valores_colunas['modelo_texto'].append(text_model)
                valores_colunas['modelo_audio'].append(audio_model)
                valores_colunas['endereco_completo'].append(endereco['descricao'])
                valores_colunas['endereco_tipo'].append(endereco['desc_tipo'])
                valores_colunas['rua'].append(endereco['rua'])
                valores_colunas['numero'].append(endereco['numero'])
                if 'complemento' not in endereco:
                    endereco['complemento'] = ''
                valores_colunas['complemento'].append(endereco['complemento'])
                valores_colunas['bairro'].append(endereco['bairro'])
                valores_colunas['cidade'].append(endereco['cidade'])
                valores_colunas['estado'].append(endereco['estado'])
                valores_colunas['CEP'].append(endereco['CEP'])
                valores_colunas['coords'].append(endereco['coords'])
                valores_colunas['ponto_de_referencia'].append(endereco['ref_name'])
                valores_colunas['ponto_de_referencia_endereco_completo'].append(endereco['ref_endereco_completo'])
                valores_colunas['ponto_de_referencia_tipos'].append(endereco['ref_tipos'])
                valores_colunas['ponto_de_referencia_distancia'].append(endereco['ref_distancia'])
                valores_colunas['natureza_inicial'].append(natureza['Natureza'])
                valores_colunas['natureza_descricao'].append(natureza['Descrição'])
                valores_colunas['nome_solicitante'].append(perfil_solicitante['Nome Solicitante'])
                valores_colunas['idade_solicitante'].append(perfil_solicitante['Idade'])
                valores_colunas['genero_solicitante'].append(perfil_solicitante['Genero'])
                valores_colunas['desespero_solicitante'].append(perfil_solicitante['Nível de Desespero/Estresse/Medo (0 a 10)'])
                valores_colunas['roteiro'].append(emergencia['roteiro'])
                if 'participacoes' not in emergencia:
                    emergencia['participacoes'] = [{'pessoa': perfil_solicitante['Nome Solicitante'], 
                                                'envolvimento': 'Comunicante'}]
                valores_colunas['participacoes'].append(emergencia['participacoes'])
                valores_colunas['roteiro_segmentado'].append(emergencia['Roteiro Segmentado'])
                valores_colunas['audio'].append(audio_path)
    
    #encontrar colunas que se encaixam no erro: pyarrow.lib.ArrowInvalid: ('cannot mix list and non-list, non-null values', 'Conversion failed for column participacoes with type object'
    for col in colunas_para_criar:
        tipos = set()
        for val in valores_colunas[col]:
            tipos.add(type(val))
        if len(tipos) > 1:
            print(f'Coluna {col} tem tipos misturados: {tipos}')

    df = pd.DataFrame(valores_colunas)
    df.to_parquet('generated/fake_emergencies_raw.parquet', index=False)
    hf_dataset = Dataset.from_pandas(df)

    def carregar_audio(batch):
        audios = []
        for path in tqdm(batch['audio']):
            with open(path, 'rb') as f:
                # A estrutura mágica é um dict com 'path' e 'bytes'
                audios.append({"path": path, "bytes": f.read()})
        return {"audio": audios}
    
    print('Convertendo para WAV com 16kHz...')
    hf_dataset = hf_dataset.map(carregar_audio, batched=True, 
        batch_size=350,        # Processa 50 áudios por vez na função
        writer_batch_size=350  # Escreve no disco a cada 50 áudios (evita o pico de 2GB)
    )
    hf_dataset = hf_dataset.cast_column("audio", Audio(sampling_rate=16000))
    hf_dataset.to_parquet('generated/fake_emergencies.parquet')
    return hf_dataset

def upload_to_huggingface(hf_dataset):
    print('Iniciando upload para o Hugging Face Hub...')
    
    # CONFIGURAÇÕES DO UPLOAD
    HF_TOKEN = os.getenv('HF_TOKEN') # Defina sua variável de ambiente HF_TOKEN com seu token do Hugging Face
    REPO_ID = "pitagoras-alves/fake-emergencies-br" # <--- NOME DO SEU DATASET NO HUB
    IS_PRIVATE = False # Começar privado é uma boa prática para validar antes de liberar

    # 3. Fazendo o Upload dos Dados (Parquet)
    # O método push_to_hub do dataset cuida de criar o repo se não existir
    hf_dataset.push_to_hub(
        REPO_ID, 
        token=HF_TOKEN, 
        private=IS_PRIVATE,
        embed_external_files=False # Como já embutimos os bytes no map, é False
    )

    print(f"Upload concluído com sucesso! Veja em: https://huggingface.co/datasets/{REPO_ID}")

def push_metadata():
    # CONFIGURAÇÕES DO UPLOAD
    HF_TOKEN = os.getenv('HF_TOKEN') # Defina sua variável de ambiente HF_TOKEN com seu token do Hugging Face
    REPO_ID = "pitagoras-alves/fake-emergencies-br" # <--- NOME DO SEU DATASET NO HUB
    
    # 1. Definindo os Metadados (YAML do README.md)
    card_data = CardData(
        language='pt',
        license='mit',
        task_categories=['automatic-speech-recognition', 'text-classification', 'audio-classification'],
        tags=['audio', 'synthetic', 'emergency-calls', 'portuguese', 'fake-data'],
        size_categories=['1K<n<10K'], # Ajuste conforme o tamanho (n<1K, 1K<n<10K, etc)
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
                {"name": "natureza_inicial", "dtype": "string"},   # Poderia ser class_label se fossem fixas
                {"name": "natureza_descricao", "dtype": "string"},

                # --- Participantes (Lista de Dicionários) ---
                # Mapeamos a estrutura interna do dicionário (pessoa, envolvimento)
                {"name": "participacoes", "sequence": [
                    {"name": "pessoa", "dtype": "string"},
                    {"name": "envolvimento", "dtype": "string"}
                ]},

                # --- Perfil do Solicitante ---
                {"name": "nome_solicitante", "dtype": "string"},
                {"name": "idade_solicitante", "dtype": "int32"},
                {"name": "genero_solicitante", "dtype": "string"},
                {"name": "desespero_solicitante", "dtype": "int32"}, # Escala 0-10

                # --- Dados Geográficos (Endereço Principal) ---
                {"name": "endereco_completo", "dtype": "string"},
                {"name": "endereco_tipo", "dtype": "string"},
                {"name": "rua", "dtype": "string"},
                {"name": "numero", "dtype": "string"}, # String pois pode ter "S/N" ou "40B"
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
                {"name": "ponto_de_referencia_distancia", "dtype": "float32"}
            ]
        }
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
        card_data, 
        template_path=None, # Usa o padrão
        content=description
    )
    
    card.push_to_hub(REPO_ID, token=HF_TOKEN)

if __name__ == '__main__':
    hf_dataset = create_parquet()
    upload_to_huggingface(hf_dataset)
    #push_metadata()

