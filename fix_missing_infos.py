import os
from unidecode import unidecode
from tqdm import tqdm
import sys
from typing import List

import pandas as pd
import rapidfuzz

similarities_calculated = []
BASE_MIN_SCORE = 80
SHORT_MIN_SCORE = 87.5
VERY_SHORT_MIN_SCORE = 92.5
fuzzy_round_factor = 2.5

def passes_score(text: str, aln_score: float):
    txt_len = len(text)
    if txt_len <= 4:
        threshold_efetivo = VERY_SHORT_MIN_SCORE # Quase exato para siglas e palavras curtas
    elif txt_len <= 8:
        threshold_efetivo = SHORT_MIN_SCORE # Meio termo
    else:
        threshold_efetivo = BASE_MIN_SCORE
    score_diff = aln_score - threshold_efetivo

    return score_diff >= 0, score_diff

def is_word_boundary(text, index):
    """Verifica se o caractere em 'index' é um separador de palavra ou fim de string."""
    if index < 0 or index >= len(text):
        return True # Início ou fim absoluto da string conta como fronteira
    char = text[index]
    return not char.isalnum() # Retorna True se for espaço, pontuação, etc.

def get_str_kmers(text: str, nmer: int):
    return set([text[i:i+nmer] for i in range(len(text)-nmer+1)])

def hard_norm_text_pt(text):
    text2 = unidecode(text.lower())
    for pont in ',.;:-?\t':
        text2 = text2.replace(pont, ' ')
    text2 = text2.replace('  ', ' ')
    text2 = text2.replace('  ', ' ')
    return text2

def get_word_subsequences(words: List[str], n_words: int):
    subseqs = []
    for starting_index in range(len(words) - (n_words-1)):
        subseqs.append(' '.join(words[starting_index:starting_index+n_words]))
    return subseqs

def find_best_fuzzy_matching(script: str, field_type: str, field_value: str):
    value_norm = hard_norm_text_pt(field_value)
    words = value_norm.split()
    if len(words) > 1:
        combinations = set(get_word_subsequences(words, 2) + get_word_subsequences(words, 3))
        if field_type == 'nome_solicitante':
            if len(words[0]) >= 3:
                combinations.add(words[0])
            if len(words[0].strip('.')) <= 4 and len(words[1]) >= 3:
                combinations.add(words[1])
        if field_type == 'ref_name' and len(words[0]) >= 7:
            combinations.add(words[0])
    else:
        combinations = [value_norm]

    if len(combinations) == 0:
        print(field_type)
        print(field_value)
        raise Exception('Could not find combinations!')
    
    comb_scores = []
    for comb in combinations:
        best_aln = rapidfuzz.fuzz.partial_ratio_alignment(comb, script)
        score_fuzzy = best_aln.score
        aln_score = round((score_fuzzy)/fuzzy_round_factor)*fuzzy_round_factor
        start = best_aln.dest_start
        end = best_aln.dest_end
        aln_len = end-start
        in_script = script[start:end+1].strip()
        if field_value.isdigit():
            if score_fuzzy >= 95:
                comb_scores.append(
                    {'value': comb, 'delta': 20, 'passed': True,
                    'in_script': in_script}
                )
            else:
                comb_scores.append(
                    {'value': comb, 'delta': -120, 'passed': False,
                    'in_script': in_script}
                )
        else:
            passed, delta = passes_score(comb, aln_score)

            # Verifica caractere ANTES do match
            boundary_start = is_word_boundary(script, start - 1)
            # Verifica caractere DEPOIS do match
            boundary_end = is_word_boundary(script, end)

            if not (boundary_start and boundary_end):
                # Se não respeitou as fronteiras, penalizamos drasticamente o score
                # Ou simplesmente descartamos. Aqui vou reduzir o score pela metade.
                delta_corrected = delta - aln_score*0.3
                #print(f'Not boundary: {comb} -> {in_script}')
            elif not (boundary_start or boundary_end):
                delta_corrected = delta - aln_score*0.1
            else:
                #print(f'Is boundary: {comb} -> {in_script}')
                delta_corrected = delta

            comb_scores.append(
                {'value': comb, 'delta': delta_corrected, 'passed': passed,
                'in_script': in_script}
            )
        if score_fuzzy > 0:
            if not(type(in_script) == str) or in_script == '':
                print(best_aln)
                print(comb)
                print(aln_len)
                raise Exception('Error!')
            try:
                comb_scores[-1]['in_script_expanded'] = script[start-4:end+4].strip()
            except Exception as err1:
                try:
                    comb_scores[-1]['in_script_expanded'] = script[start-2:end+3].strip()
                except Exception as err2:
                    comb_scores[-1]['in_script_expanded'] = 'Error'
        else:
            comb_scores[-1]['in_script_expanded'] = None
            #print(score_fuzzy, '->', comb_scores[-1]['score'])
        
    comb_scores.sort(key = lambda d: (d['delta'], len(d['in_script'])), reverse=True)
    best_aln_final = comb_scores[0]
    #print(best_aln_final)
    return best_aln_final['value'], best_aln_final['delta'], best_aln_final['in_script'], best_aln_final['in_script_expanded']
    
def find_infos_using_kmers(script: str, fields_to_find: dict, th0 = 0.38, th1 = 0.45, th2 = 0.8):
    script_norm = hard_norm_text_pt(script)
    k_mer_len = 4
    kmer_lines = [get_str_kmers(script_line, k_mer_len)
        for script_line in script_norm.split('\n')
        if len(script_line) > 1]

    no_norm_kmer_lines = [get_str_kmers(script_line, k_mer_len)
        for script_line in script.split('\n')
        if len(script_line) > 1]
    
    not_found = set()
    deltas = {f: [0.0] for f in fields_to_find.keys()}
    for field_name, field_content in fields_to_find.items():
        is_small = len(field_content) <= 6
        th = th2 if is_small else th1
        if len(field_content) > 23:
            th = th0
        text_kmers = no_norm_kmer_lines if is_small else kmer_lines

        if field_content != "":
            if is_small:
                content_norm = field_content
            else:
                content_norm = ' ' + hard_norm_text_pt(field_content) + ' '
            found = False
            if len(content_norm) < k_mer_len:
                found = field_content in script
            else:
                content_kmers = get_str_kmers(content_norm, k_mer_len)
                for linemers in text_kmers:
                    n_found = len([mer for mer in content_kmers if mer in linemers])
                    try:
                        perc = n_found / len(content_kmers)
                        deltas[field_name].append( 0.5 + (perc - th))
                        if perc >= th:
                            found = True
                            break
                    except ZeroDivisionError:
                        print(field_content, content_norm, content_kmers)
                        print(linemers)
                        quit(1)
            if not found:
                not_found.add(field_name)
    for key in deltas.keys():
        deltas[key] = max(deltas[key])
    return deltas

infos_to_find_in_script = {
    'nome_solicitante': ['Perfil do Solicitante', 'Nome Solicitante'],
    'rua': ['Emergencia', 'Endereco', 'rua'],
    'numero': ['Emergencia', 'Endereco', 'numero'],
    'bairro': ['Emergencia', 'Endereco', 'bairro'],
    'cidade': ['Emergencia', 'Endereco', 'cidade'],
    'ref_name': ['Emergencia', 'Endereco', 'ref_name']
}

def fix_missing(roteirizado: dict):
    script = roteirizado['roteiro']

    infos_to_find = {}
    for info_name, keys_path in infos_to_find_in_script.items():
        if len(keys_path) == 2:
            infos_to_find[info_name] = roteirizado[keys_path[0]][keys_path[1]]
        elif len(keys_path) == 3:
            infos_to_find[info_name] = roteirizado[keys_path[0]][keys_path[1]][keys_path[2]]

    #kmer_scores = find_infos_using_kmers(script, infos_to_find)

    norm_script = hard_norm_text_pt(script)
    fuzzy_scores = {}
    for info_name, original_value in infos_to_find.items():
        src_str, delta_score, dest_str, dest_str_plus = find_best_fuzzy_matching(norm_script, 
            info_name, original_value)
        fuzzy_scores[info_name] = delta_score
        similarities_calculated.append({
            'campo': info_name, 
            'valor': original_value, 
            'valor_alinhado': src_str, 
            'valor_no_roteiro': dest_str,
            'valor_no_roteiro_expanded': dest_str_plus,
            'delta_score': delta_score
        })

    not_found = [k for k, v in fuzzy_scores.items() if v < 0]
    
    for not_f in not_found:
        keys_path = infos_to_find_in_script[not_f]
        if len(keys_path) == 2:
            roteirizado[keys_path[0]][keys_path[1]] = ""
        elif len(keys_path) == 3:
            roteirizado[keys_path[0]][keys_path[1]][keys_path[2]] = ""
    #if len(not_found) > 3:
    #    print(json.dumps(roteirizado, indent=2, ensure_ascii=False))
    return roteirizado

if __name__ == "__main__":
    '''
    a = "Operador: Bom diaááá, estou aqui para ajudar. O que está acontecendo?\n\nSolicitante: Aju"
    nmer = 3
    print(a)
    a_norm = hard_norm_text_pt(a)
    print(a_norm)
    kmers = get_str_kmers(a_norm, nmer)
    print(kmers)
    print([len(b) for b in kmers])'''

    import json
    from glob import glob
    inputs = glob('generated/*/chamadas_roteirizadas.json')
    for input_file in inputs:
        output_file = input_file.replace('.json', '_final.json')
        #if not os.path.exists(output_file):
        roteirizados = json.load(
            open(input_file, 'r'))
        roteirizados = [fix_missing(r) for r in tqdm(roteirizados)]
        for i, r in enumerate(roteirizados):
            r['index'] = i
        
        json.dump(roteirizados, open(output_file, 'w'), indent=4, ensure_ascii=False)

    '''passed_list = sorted([x for x in similarities_calculated if x['score'] >= MIN_SCORE], 
                         key=lambda x: x['score'], reverse=False)
    failed_list = sorted([x for x in similarities_calculated if x['score'] < MIN_SCORE], 
                         key=lambda x: x['score'], reverse=True)
    #get 20 closest over threshold and 20 closest under threshold
    sample_list = list(reversed(passed_list[:60])) + failed_list[:60]'''
    global closest_df
    #closest_df = pd.DataFrame(sample_list)
    similarities_calculated.sort(key = lambda d: d['delta_score'])
    closest_df = pd.DataFrame(similarities_calculated)
    print(closest_df)
    #create xlsx folder
    with pd.ExcelWriter('similarities_fuzzy_partial_ratio_aln.xlsx') as writer:
        closest_df.to_excel(writer, sheet_name='Sheet_name_1')