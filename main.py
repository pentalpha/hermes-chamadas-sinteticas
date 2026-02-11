from enum import Enum
import json
import sys
import random
from os import mkdir
import os

from pydantic import BaseModel, Field
from tqdm import tqdm
import pandas as pd
from faker import Faker

from apis.gcp_runner import GCPTextAPIRunner

for rawline in open(".env", "r"):
    line = rawline.strip()
    if line.startswith("#") or line == "":
        continue
    parts = line.split("=", 1)
    if len(parts) == 2:
        os.environ[parts[0]] = parts[1]

"""Prioridade,Natureza,TiposAgencia,Obs
Alerta Vermelho,Incêndio Em Edificação,GM;CdBM;PM
Alta,Incêndio Em Lixo,GM;CdBM
Alta,Subsidências e Colapsos,CdBM;DC
Alta,Incêndio Florestal,CdBM;DC
Média,Captura/resgate de Animal,GM;CdBM;PM
Média,Atendimento Ao Banhista,CdBM
Média,Perícia de Incêndio,CdBM
Média,Desinteligencia,GM;PM,Desinteligencia é
Baixa,Corte de Árvore,CdBM
Baixa,Risco de Desabamento,CdBM"""

agencias = {
    "Guarda Municipal": "GM",
    "Polícia Militar": "PM",
    "Corpo de Bombeiros Militar": "CdBM",
    "Agência Estadual de Trânsito": "AEdT",
    "Agência Municipal de Trânsito": "AMdT",
    "Polícia Rodoviária Federal": "PRF",
    "Polícia Civil": "PC",
    "Defesa Civil": "DC",
    "Perícia": "P",
    "Agência de Assistência Social e Cidadania": "AdASeC",
    "Força Nacional de Segurança Pública": "FNdSP",
    "Polícia Científica Federal": "PCF",
    "Polícia Federal": "PF",
    "Polícia Penal": "PP",
    "SAMU": "SAMU",
    "Outros": "Outros",
}

niveis_instrucao = {
    "Crianca": ["Analfabetismo Completo", "Analfabestismo Funcional"],
    "Adolescente": [
        "Analfabetismo Completo",
        "Analfabestismo Funcional",
        "Ensino Fundamental",
        "Ensino Médio",
    ],
    "Adulto": [
        "Analfabetismo Completo",
        "Analfabestismo Funcional",
        "Ensino Fundamental",
        "Ensino Médio",
        "Ensino Técnico",
        "Graduação",
        "Mestrado",
        "Doutorado",
    ],
}

envolvimentos = ["Vitima", "Vizinho", "Pedestre Avisando"]

agencias_inverso = {v: k for k, v in agencias.items()}

prompt1 = """Eu preciso testar um sistema de chamadas de emergencia. 
    Aqui estão as informações chaves sobre a emergência e o solicitante: {info_dict}
    Agora, preciso que você gere a transcrição da conversa entre o solicitante e o operador. 
    Não quero nenhum tipo de elemento no texto que não seja a transcrição. Não incluir notas ao final.
    Não descrever elementos não falados, como o tom de voz. Quero apenas as palavras que serão ditas.
    Por favor, tente simular uma situação real.
    Operador:
    O operador não tem interesse na idade, nivel de instrução, nivel de desespero, duração da ligação, 
    hora do incidente e genero do solicitante. Essas são apenas informações descritivas para que você 
    possa elaborar um roteiro mais realista. Nivel de instrução, duração da ligação e horarios não devem 
    ser mencionados na chamada. O que importa é a emergencia. O operador tem o papel de realizar um 
    atendimento humanizado e ajudar o solicitante a dar todos os detalhes necessários.
    Solicitante (cidadão):
    Obviamente, o solicitante não vai simplesmente listar os detalhes passados neste prompt como uma máquina. 
    Dependendo do nível de desespero/estresse/medo, informações podem faltar e ele pode ter muita dificuldade para explicar 
    o que é a emergência.
    Pessoas de maior idade ou menor nível de instrução poderão ter maior dificuldade para explicar detalhes. 
    Por outro lado, crianças podem ter dificuldades por não entender o que está acontecendo.
    O solicitante não saberá exatamente a natureza de ocorrencia, pois esse é um termo técnico, ele vai descrever de forma leiga.
    
    Além do roteiro, você também deve identificar as participações de cada um dos envolvidos na emergência, 
    restritamente de acordo com os tipos especificados no schema.
    
    """


class TipoDeParticipacao(str, Enum):
    VITIMA = "Vítima"
    VITIMA_FATAL = "Vítima Fatal"
    TESTEMUNHA = "Testemunha"
    COMUNICANTE = "Comunicante"
    OUTRO = "Outro"
    FORAGIDO = "Foragido"
    DESAPARECIDO = "Desaparecido"
    CONSELHEIRO_TUTELAR = "Conselheiro Tutelar"
    CONDUTOR_VEICULAR = "Condutor Veicular"
    AUTOR_VITIMA = "Autor/Vítima"
    AUTOR = "Autor"
    AVERIGUADO = "Averiguado"
    AUSENTE = "Ausente"
    ADVOGADO = "Advogado"
    INFRATOR = "Infrator"


class Participacao(BaseModel):
    pessoa: str
    envolvimento: TipoDeParticipacao


class RoteiroEmergencia(BaseModel):
    participacoes: list[Participacao]
    roteiro: str


class ClassificacoesDeOcorrencia(BaseModel):
    fatoOcorrendoNesteMomento: bool = Field(
        description="A ocorrencia está acontecendo neste momento?"
    )
    autorDoFatoNoLocal: bool = Field(
        description="O autor do fato (acusado/agressor/culpado) está no local?"
    )
    autorDoFatoArmado: bool = Field(description="O autor do fato está armado?")
    feridosComRiscoDeMorte: bool = Field(description="Há feridos com risco de morte?")
    riscoDeTumulto: bool = Field(description="Há risco de tumulto?")
    leiMariaPenha: bool = Field(description="A ocorrencia envolve Lei Maria da Penha?")


# openai_model = 'gpt-4.1'
# api_version = "2025-03-01-preview"
openai_model = "o1"
api_version = "2025-03-01-preview"


def get_azure_response(prompt, endpoint):
    from openai import AzureOpenAI

    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    client = AzureOpenAI(
        api_version=api_version,
        azure_endpoint=endpoint,
        api_key=api_key,
    )

    response = client.responses.parse(
        model=openai_model, input=prompt, text_format=RoteiroEmergencia
    )

    resp0 = response.output_parsed
    if resp0 is not None:
        response = {
            "roteiro": resp0.roteiro,
            "participacoes": [
                {
                    "pessoa": p.pessoa,
                    "envolvimento": str(p.envolvimento)
                    .replace("TipoDeParticipacao.", "")
                    .title(),
                }
                for p in resp0.participacoes
            ],
        }
    else:
        response = None

    return response


def get_gemini_response(prompt):
    client = GCPTextAPIRunner("gemini-3-pro-preview")
    struct_model = RoteiroEmergencia

    resp0 = client.extract_structured({"prompt": prompt, "format": struct_model})

    response = {
        "roteiro": resp0.roteiro,
        "participacoes": [
            {
                "pessoa": p.pessoa,
                "envolvimento": str(p.envolvimento)
                .replace("TipoDeParticipacao.", "")
                .title(),
            }
            for p in resp0.participacoes
        ],
    }

    return response


def get_response(prompt, llm_type, llm_name):
    if llm_type == "ollama":
        import ollama

        result = ollama.generate(model=llm_name, prompt=prompt)
        return result
    elif llm_type == "azure":
        endpoint = os.getenv("AzureOpenAIEndpoint")
        return get_azure_response(prompt, endpoint)
    elif llm_type == "gemini3":
        return get_gemini_response(prompt)
    else:
        raise ValueError("Unknown LLM type: " + llm_type)


def random_complemento(n, n_vazios):
    tipos = ["apto", "casa", "apartamento", "loja", "apartamento"]
    tipo_n = {
        "letra": ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"],
        "numero": list(range(1, 10)) + list(range(1, 100)) + list(range(1, 2000)),
    }
    tipos_vec = random.choices(tipos, k=n)
    letra_ou_numero = random.choices(["letra", "numero"], k=n)
    resultados = []
    sem_complemento = set(random.sample(range(n), n_vazios))

    for i in range(n):
        if i in sem_complemento:
            resultados.append("")
        elif letra_ou_numero[i] == "letra":
            resultados.append(tipos_vec[i] + " " + random.choice(tipo_n["letra"]))
        else:
            resultados.append(tipos_vec[i] + " " + str(random.choice(tipo_n["numero"])))
    return resultados


api_to_model = {
    "gemini3": "gemini-3",
    "azure": "o1",
    "ollama": "cnmoro/gemma3-gaia-ptbr-4b:q8_0",
}

if __name__ == "__main__":
    naturezas_df = pd.read_csv("data/naturezas_exemplo.csv")
    addrs_json = "generated/enderecos_brasil_final.json"
    # gemini3, azure ou ollama
    api_type = sys.argv[1] if len(sys.argv) > 1 else "gemini3"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10

    estado = sys.argv[3] if len(sys.argv) > 3 else None
    if estado == "all":
        estado = None
    exemplos_de_emergencia = sys.argv[4] if len(sys.argv) > 4 else None
    if exemplos_de_emergencia is not None:
        exemplos_de_emergencia = json.load(open(exemplos_de_emergencia, "r"))
    else:
        exemplos_de_emergencia = []

    llm_name = api_to_model[api_type]
    output_dir = "generated/" + llm_name.replace(":", "_").replace("/", "-") + "/"

    exemplos_para_prompt = []
    for e in exemplos_de_emergencia:
        if "participacoes" in e:
            exemplos_para_prompt.append(
                {
                    "roteiro": e["roteiro"],
                    "participações": e["participacoes"],
                    "natureza": e["Emergencia"]["Natureza"]["Natureza"],
                }
            )
        else:
            print(json.dumps(e, indent=2, ensure_ascii=False))
            quit(1)

    try:
        mkdir("generated")
    except Exception as err:
        pass
    try:
        mkdir(output_dir)
    except Exception as err:
        print(err)
    addrs_vec = json.load(open(addrs_json, "r"))
    if estado is not None:
        addrs_vec = [a for a in addrs_vec if a["estado"] == estado.replace("_", " ")]
    addrs = random.sample(addrs_vec, n)
    naturezas_vec = [
        {k: v for k, v in row.items()} for i, row in naturezas_df.iterrows()
    ]
    naturezas_vec = [n for n in naturezas_vec if "Pedido de" in n["Natureza"]]

    """naturezas_set = set([d['Natureza'] for d in naturezas_vec])
    for e in exemplos_para_prompt:
        if e['natureza'] not in naturezas_set:
            naturezas_vec.append({'Natureza': e['natureza'], 
                'Prioridade': 'Média', 'TiposAgencia': 'CdBM', 'Descrição': ''})
            naturezas_set.add(e['natureza'])"""
    print(f"Total naturezas: {len(naturezas_vec)}")

    n_naturezas = len(naturezas_vec)
    all_naturezas = [random.randint(0, n_naturezas - 1) for _ in range(n)]
    # print(all_naturezas)
    idades = [random.randint(5, 95) for _ in range(n)]
    duracao_ligacao = [round(random.uniform(0.4, 5), 2) for _ in range(n)]
    hora = [random.randint(0, 23) for _ in range(n)]
    minutos = [random.randint(0, 59) for _ in range(n)]
    genero = ["H" if random.random() < 0.5 else "M" for _ in range(n)]
    instrucao = []
    for i in range(len(idades)):
        if idades[i] <= 14:
            instrucao.append(random.choice(niveis_instrucao["Crianca"]))
        elif idades[i] <= 21:
            instrucao.append(random.choice(niveis_instrucao["Adolescente"]))
        else:
            instrucao.append(random.choice(niveis_instrucao["Adulto"]))
    # envolvimento = [random.choice(envolvimentos) for _ in range(n)]
    desespero = []
    for i in range(len(all_naturezas)):
        nat_dict = naturezas_vec[all_naturezas[i]]
        prioridade = nat_dict["Prioridade"]
        if prioridade == "Baixa":
            desespero.append(random.randint(0, 2))
        elif prioridade == "Média":
            desespero.append(random.randint(1, 3))
        else:
            desespero.append(random.randint(2, 10))

    chamadas = []

    fake = Faker("pt_BR")
    complementos = random_complemento(n, n_vazios=int(n * 0.6))
    for i in range(n):
        nome = fake.name_male() if genero[i] == "H" else fake.name_female()
        endereco = addrs[i]
        if "numero" in endereco["desc_tipo"]:
            endereco["complemento"] = complementos[i]
        else:
            endereco["complemento"] = ""

        if endereco["numero"].count("-") == 1:
            num_parts = endereco["numero"].split("-")
            if len(num_parts) == 2:
                print("Street number range detected:", endereco)
                old_n = endereco["numero"]
                endereco["numero"] = str(round(sum([int(x) for x in num_parts]) / 2))
                endereco["descricao"] = endereco["descricao"].replace(
                    old_n, endereco["numero"]
                )
                print("Updated", old_n, "to", endereco["numero"])

        numero = fake.cellphone_number()
        numero = numero.split(" ")[-2] + " " + numero.split(" ")[-1]
        nat_dict = naturezas_vec[all_naturezas[i]]
        emergencia = {
            "Endereco": endereco,
            "Natureza": nat_dict,
            "Duração da Ligacao (Minutos)": duracao_ligacao[i],
            "Hora": str(hora[i]) + "h" + str(minutos[i]) + "min",
        }
        solicitante = {
            "Nome Solicitante": nome,
            "Idade": idades[i],
            "Genero": genero[i],
            "Numero": numero,
            "Instrucao": instrucao[i],
            # "Envolvimento": envolvimento[i],
            "Nível de Desespero/Estresse/Medo (0 a 10)": desespero[i],
        }

        chamada_dict = {"Emergencia": emergencia, "Perfil do Solicitante": solicitante}

        # print(json.dumps(chamada_dict, indent=4, ensure_ascii=False))
        chamadas.append(chamada_dict)

    json.dump(
        chamadas, open(output_dir + "chamadas.json", "w"), indent=4, ensure_ascii=False
    )

    for chamada in tqdm(chamadas):
        emergencia_minimal = {
            "Natureza": chamada["Emergencia"]["Natureza"],
            "Endereco": chamada["Emergencia"]["Endereco"]["descricao"],
            "Complemento": chamada["Emergencia"]["Endereco"]["complemento"],
            "Ponto_Referencia": chamada["Emergencia"]["Endereco"]["ref_name"],
            "Hora": chamada["Emergencia"]["Hora"],
            "Duração da Ligacao (Minutos)": chamada["Emergencia"][
                "Duração da Ligacao (Minutos)"
            ],
        }

        chamaada_dict = {
            "Emergencia": emergencia_minimal,
            "Perfil do Solicitante": chamada["Perfil do Solicitante"],
        }
        chamada_str = json.dumps(chamaada_dict, indent=4, ensure_ascii=False)
        prompt = prompt1.replace("{info_dict}", chamada_str)

        com_exemplos = "Estes são exemplos de transcrições de chamadas de emergência reais no Brasil:\n"
        com_exemplos += json.dumps(exemplos_para_prompt, indent=4, ensure_ascii=False)
        prompt = com_exemplos + "\n\n" + prompt

        # print(prompt)
        result = get_response(prompt, api_type, llm_name)
        print(result)
        if result is not None:
            chamada["roteiro"] = result["roteiro"]
            chamada["participacoes"] = result["participacoes"]
        else:
            chamada["roteiro"] = None
            chamada["participacoes"] = None

        json.dump(
            chamadas,
            open(output_dir + "chamadas_roteirizadas.json", "w"),
            indent=4,
            ensure_ascii=False,
        )
