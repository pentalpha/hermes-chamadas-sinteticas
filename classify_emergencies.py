import os
import json
import polars as pl
from tqdm import tqdm
from apis.gcp_runner import GCPTextAPIRunner
from main import ClassificacoesDeOcorrencia


def get_gemini_response(transcricao):
    """Assinalar labels à transcrição de uma ocorrência"""
    client = GCPTextAPIRunner("gemini-3-pro-preview")
    struct_model = ClassificacoesDeOcorrencia

    prompt = f"""Classifique a ocorrência transcrita abaixo, assinalando os labels pertinentes.
    Esses labels descritos no esquema são técnicos, use seu conhecimento para assinalar os labels corretos.
    O objetivo deles é melhor alocar os recursos de emergência.\n
    
    Transcrição:
    {transcricao}
    """
    resp0 = None
    resp0 = client.extract_structured({"prompt": prompt, "format": struct_model})

    failed = False
    if resp0 is None:
        failed = True
    else:
        if resp0.fatoOcorrendoNesteMomento is None:
            failed = True

    if failed:
        resp0 = client.extract_structured({"prompt": prompt, "format": struct_model})
    try:
        response = {
            "fatoOcorrendoNesteMomento": resp0.fatoOcorrendoNesteMomento,
            "autorDoFatoNoLocal": resp0.autorDoFatoNoLocal,
            "autorDoFatoArmado": resp0.autorDoFatoArmado,
            "feridosComRiscoDeMorte": resp0.feridosComRiscoDeMorte,
            "riscoDeTumulto": resp0.riscoDeTumulto,
            "leiMariaPenha": resp0.leiMariaPenha,
        }
    except AttributeError as err:
        print(prompt)

        print(err)
        print(resp0)
        response = {
            "fatoOcorrendoNesteMomento": None,
            "autorDoFatoNoLocal": None,
            "autorDoFatoArmado": None,
            "feridosComRiscoDeMorte": None,
            "riscoDeTumulto": None,
            "leiMariaPenha": None,
        }
        #raise(err)

    return response


def roteiro_completo(segmentos):
    """Juntar segmentos de roteiro em um único roteiro"""
    return "\n".join([" - ".join(s) for s in segmentos])


if __name__ == "__main__":
    fake_emergencies_parquet = "generated/fake_emergencies.parquet"
    assert os.path.exists(fake_emergencies_parquet)
    df = pl.read_parquet(fake_emergencies_parquet)
    text2indexes = {}
    roteiros = df["roteiro_segmentado"].to_list()
    for n, s in enumerate(roteiros):
        completo = roteiro_completo(s)
        if completo not in text2indexes:
            text2indexes[completo] = []
        text2indexes[completo].append(n)

    clfs_cache = {}
    clf_cache_path = "generated/clfs_cache.json"
    if os.path.exists(clf_cache_path):
        with open(clf_cache_path, "r") as f:
            clfs_cache = json.load(f)
    else:
        with open(clf_cache_path, "w") as f:
            json.dump(clfs_cache, f)

    key_names = [
        "fatoOcorrendoNesteMomento",
        "autorDoFatoNoLocal",
        "autorDoFatoArmado",
        "feridosComRiscoDeMorte",
        "riscoDeTumulto",
        "leiMariaPenha",
    ]

    text2indexes = [(text, index_list) for text, index_list in text2indexes.items()]

    #text2indexes = list(reversed(text2indexes))

    clfs_list = [{k: None for k in key_names} for _ in range(len(text2indexes))]
    text_index = 0
    for text, index_list in tqdm(text2indexes):
        if len(text) > 300:
            text_start = text[:300] + "..."
            #print(text_start)
        #else:
        #    print(text)
        failed = False
        if text in clfs_cache:
            resp_dict = clfs_cache[text]
        else:
            resp_dict = get_gemini_response(text)
            clfs_cache[text] = resp_dict
            if resp_dict["fatoOcorrendoNesteMomento"] is None:
                failed = True
                print("Failed to get classification for text: ", text)
                print("Ending for now")
            else:
                with open(clf_cache_path, "w") as f:
                    json.dump(clfs_cache, f, indent=4, ensure_ascii=False)
        #print(resp_dict)
        #print("\n")
        if not failed:
            for key_name in key_names:
                clfs_list[text_index][key_name] = resp_dict[key_name]
        else:
            for key_name in key_names:
                clfs_list[text_index][key_name] = None
        text_index += 1

    max_examples = 5
    for idx in range(max_examples):
        print(f"Exemplo {idx}")
        print(f"Roteiro: {text2indexes[idx][0]}")
        print(f"Classificações: {clfs_list[idx]}")

    clfs_list_full = [{k: None for k in key_names} for _ in range(len(roteiros))]
    text_index = 0
    for text, index_list in tqdm(text2indexes):
        for key_name in key_names:
            for idx in index_list:
                clfs_list_full[idx][key_name] = clfs_list[text_index][key_name]
        text_index += 1

    fatoOcorrendoList = [c["fatoOcorrendoNesteMomento"] for c in clfs_list_full]
    autorDoFatoNoLocalList = [c["autorDoFatoNoLocal"] for c in clfs_list_full]
    autorDoFatoArmadoList = [c["autorDoFatoArmado"] for c in clfs_list_full]
    feridosComRiscoDeMorteList = [c["feridosComRiscoDeMorte"] for c in clfs_list_full]
    riscoDeTumultoList = [c["riscoDeTumulto"] for c in clfs_list_full]
    leiMariaPenhaList = [c["leiMariaPenha"] for c in clfs_list_full]

    df = df.with_columns(fatoOcorrendoNesteMomento=pl.Series(fatoOcorrendoList))
    df = df.with_columns(autorDoFatoNoLocal=pl.Series(autorDoFatoNoLocalList))
    df = df.with_columns(autorDoFatoArmado=pl.Series(autorDoFatoArmadoList))
    df = df.with_columns(feridosComRiscoDeMorte=pl.Series(feridosComRiscoDeMorteList))
    df = df.with_columns(riscoDeTumulto=pl.Series(riscoDeTumultoList))
    df = df.with_columns(leiMariaPenha=pl.Series(leiMariaPenhaList))
    from datasets import Dataset

    hf_dataset = Dataset.from_polars(df)
    hf_dataset.to_parquet("generated/fake_emergencies_classified.parquet")
