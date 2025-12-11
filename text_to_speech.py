import json
import os
import random
import sys
from glob import glob
from multiprocessing.pool import ThreadPool as Pool

import azure.cognitiveservices.speech as speechsdk
from google.cloud import texttospeech
from google.api_core import exceptions
for rawline in open('.env', 'r'):
    line = rawline.strip()
    if line.startswith('#') or line == '':
        continue
    parts = line.split('=', 1)
    if len(parts) == 2:
        os.environ[parts[0]] = parts[1] 

PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")

azure_voices = {
    'H': [
        'pt-BR-AntonioNeural',
        'pt-BR-DonatoNeural',
        'pt-BR-FabioNeural',
        'pt-BR-HumbertoNeural',
        'pt-BR-JulioNeural',
        'pt-BR-NicolauNeural',
        'pt-BR-ValerioNeural',
    ],
    'M': [
        'pt-BR-FranciscaNeural',
        'pt-BR-BrendaNeural',
        'pt-BR-ElzaNeural',
        'pt-BR-GiovannaNeural',
        'pt-BR-LeilaNeural',
        'pt-BR-ManuelaNeural',
        'pt-BR-ThalitaNeural',
        'pt-BR-YaraNeural',
    ],
    'C': [
        'pt-BR-LeticiaNeural',
    ]
}

gemini_voices = {
  "M": [
    "Achernar",
    "Aoede",
    "Autonoe",
    "Callirrhoe",
    "Despina",
    "Erinome",
    "Gacrux",
    "Kore",
    "Laomedeia",
    "Leda",
    "Pulcherrima",
    "Sulafat",
    "Vindemiatrix",
    "Zephyr"
  ],
  "H": [
    "Achird",
    "Algenib",
    "Algieba",
    "Alnilam",
    "Charon",
    "Enceladus",
    "Fenrir",
    "Iapetus",
    "Orus",
    "Puck",
    "Rasalgethi",
    "Sadachbia",
    "Sadaltager",
    "Schedar",
    "Umbriel",
    "Zubenelgenubi"
  ],
  "C": []
}
'''
Exemplo:
"Operador: Corpo de Bombeiros, em que posso ajudar?\n
Carolina: Oi, bom dia. Eu preciso de ajuda para resgatar um animal que está preso aqui perto de casa.\n
Operador: Certo. Qual o tipo de animal e o que está acontecendo?\n
Carolina: É um gato que subiu em uma árvore e parece que está machucado. Ele não consegue descer e está miando muito.\n
Operador: Entendi. A senhora sabe informar o endereço?\n
Carolina: Sim, é na Rua Maximiano Brandao, quadra 174, bairro São Sebastião, em Codó, perto do ateliê 
    da Fotografia Cláudia Canuto.\n
Operador: Perfeito. Tem algum ponto de referência específico?\n
Carolina: Fica quase em frente ao ateliê, bem fácil de ver a árvore alta.\n
Operador: Certo. A senhora percebeu se há algum risco imediato, como fios elétricos próximos?\n
Carolina: Não, não tem fio de energia encostando no galho. 
    Só que o gato está bem assustado, e tenho receio de ele cair.\n
Operador: Compreendo. Vamos enviar uma equipe para verificar e efetuar o resgate. 
Por favor, fique atenta ao local e não tente subir na árvore, tá bom?\n
Carolina: Tudo bem, eu vou aguardar. Obrigada.\n
Operador: Nós que agradecemos a sua ligação. Qualquer mudança, entre em contato novamente."
'''
def segmentar_roteiro(roteiro: str):
    #Segmentar roteiro em listas do tipo [('Operador', 'texto'), ('Solicitante', 'texto')]
    segmentos = []
    roteiro = roteiro.replace('\r', '\n').replace('\n\n', '\n')
    linhas = roteiro.split('\n')
    for linha in linhas:
        linha = linha.strip()
        if linha == '':
            continue
        if ':' in linha:
            partes = linha.split(':', 1)
            quem = partes[0].strip().title()
            texto = partes[1].strip()
            if quem != 'Operador':
                quem = 'Solicitante'
            segmentos.append((quem, texto))
        else:
            if len(segmentos) > 0:
                segmentos[-1] = (segmentos[-1][0], segmentos[-1][1] + '\n' + linha)
            else:
                segmentos.append(('Operador', linha))
    return segmentos


def join_audios_with_silence(audio_paths, min_silence_milisec=50, max_silence_milisec=600):
    from pydub import AudioSegment
    from pydub.silence import split_on_silence

    output_wav = os.path.dirname(audio_paths[0]) + '/final.wav'

    sounds = [AudioSegment.from_wav(p).set_frame_rate(16000) for p in audio_paths]
    full_sound = None
    for s in sounds:
        if full_sound is None:
            full_sound = s
        else:
            silence_len = random.uniform(min_silence_milisec, max_silence_milisec)
            silence_part = AudioSegment.silent(silence_len, frame_rate=s.frame_rate)
            full_sound = full_sound + silence_part + s
    
    full_sound.export(output_wav, format="wav")
    return output_wav



def generate_speech_azure(args: dict):
    emergencia = args['emergencia']
    temp_audios_dir = args['temp_audios_dir']
    index = args['index']

    voice = emergencia['VozAzureSolicitante']
    operator_voice = emergencia['VozAzureOperador']
    audio_path = emergencia['AudioAzure']
    n = 0
    temp_audio_paths = []
    for quem, fala in emergencia['Roteiro Segmentado']:
        temp_path = f"{temp_audios_dir}/{index}_{n}.wav"
        if not os.path.exists(temp_path):
            # This example requires environment variables named "SPEECH_KEY" and "ENDPOINT"
            # Replace with your own subscription key and endpoint, 
            # the endpoint is like : "https://YourServiceRegion.api.cognitive.microsoft.com"
            speech_config = speechsdk.SpeechConfig(subscription=os.environ.get('SPEECH_KEY'), 
                endpoint=os.environ.get('AZURE_AISPEECH_ENDPOINT'))
            audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=False, filename=temp_path)
            if quem == 'Operador':
                speech_config.speech_synthesis_voice_name = operator_voice
            else:
                speech_config.speech_synthesis_voice_name = voice
            speech_synthesizer = speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=audio_config)

            speech_synthesis_result = speech_synthesizer.speak_text_async(fala).get()

            if speech_synthesis_result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
                print("Speech synthesized for text [{}]".format(fala))
                
            elif speech_synthesis_result.reason == speechsdk.ResultReason.Canceled:
                cancellation_details = speech_synthesis_result.cancellation_details
                print("Speech synthesis canceled: {}".format(cancellation_details.reason))
                if cancellation_details.reason == speechsdk.CancellationReason.Error:
                    if cancellation_details.error_details:
                        print("Error details: {}".format(cancellation_details.error_details))
                        print("Did you set the speech resource key and endpoint values?")
                quit(1)
        n += 1
        temp_audio_paths.append(temp_path)

    #Join wav files:
    temp_wav = join_audios_with_silence(temp_audio_paths)
    os.rename(temp_wav, audio_path)

def generate_speech_gemini(emergencia: dict):
    audio_path = emergencia['AudioGemini']
    voice = emergencia['VozGeminiSolicitante']
    operator_voice = emergencia['VozGeminiOperador']
    full_text = ''
    for quem, fala in emergencia['Roteiro Segmentado']:
        full_text += f'{quem}: {fala}\n'
    client = texttospeech.TextToSpeechClient()
    perfil_solicitante = emergencia["Perfil do Solicitante"]
    prompt_text = f"""
    Este é o roteiro de uma chamada de emergência. O solicitante está falando com o operador.
    A entonação das falas deve ser de forma a simular uma ligação de emergencia real, 
    com o nível de estresse e desespero do solicitante retratado no perfil.
    Perfil do solicitante: {json.dumps(perfil_solicitante)};
    """
    multi_speaker_voice_config = texttospeech.MultiSpeakerVoiceConfig(
        speaker_voice_configs=[
            texttospeech.MultispeakerPrebuiltVoice(
                speaker_alias="Operador",
                speaker_id=operator_voice,
            ),
            texttospeech.MultispeakerPrebuiltVoice(
                speaker_alias="Solicitante",
                speaker_id=voice,
            ),
        ]
    )
    synthesis_input = texttospeech.SynthesisInput(prompt=prompt_text, text=full_text)
    voice = texttospeech.VoiceSelectionParams(
        language_code="pt-BR",
        model_name="gemini-2.5-pro-tts",
        multi_speaker_voice_config=multi_speaker_voice_config,
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=12000,
    )
    try:
        print('Starting to generate', audio_path)
        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )
        with open(audio_path, "wb") as out:
            #save audio to wav file
            out.write(response.audio_content)
            print(f"Audio content written to file: {audio_path}")
    except exceptions.PermissionDenied as err:
        print(f"No permission to use TTS in the current project: {PROJECT_ID}")
        print(err)
        print(err.message)
    except exceptions.InvalidArgument as err:
        print(err)
        print('Original prompt:')
        print(full_text)

def gerar_para_dataset(dataset_dir):
    dataset_json = f'{dataset_dir}/chamadas_roteirizadas_final.json'
    dataset = json.load(open(dataset_json, 'r'))
    speech_dir = f'{dataset_dir}/speech'
    os.makedirs(speech_dir, exist_ok=True)
    azure_speech_dir = f'{dataset_dir}/azure_speech'
    gemini_speech_dir = f'{dataset_dir}/gemini_speech'
    os.makedirs(azure_speech_dir, exist_ok=True)
    os.makedirs(gemini_speech_dir, exist_ok=True)

    com_voz_path = dataset_json.replace('_final.', '_com_voz.')

    if not os.path.exists(com_voz_path):
        for emergencia in dataset:
            index = emergencia['index']
            #nome_solicitante = emergencia['Perfil do Solicitante']['Nome Solicitante']
            voice_type = emergencia['Perfil do Solicitante']['Genero']
            if emergencia['Perfil do Solicitante']['Idade'] <= 14:
                emergencia['VozAzureSolicitante'] = random.choice(azure_voices['C'])
            else:
                emergencia['VozAzureSolicitante'] = random.choice(azure_voices[voice_type])
            emergencia['VozGeminiSolicitante'] = random.choice(gemini_voices[voice_type])
            emergencia['VozAzureOperador'] = random.choice(azure_voices['H'] + azure_voices['M'])
            emergencia['VozGeminiOperador'] = random.choice(gemini_voices['H'] + gemini_voices['M'])

            emergencia['AudioAzure'] = f'{azure_speech_dir}/{index}.wav'
            emergencia['AudioGemini'] = f'{gemini_speech_dir}/{index}.wav'
            emergencia['Roteiro Segmentado'] = segmentar_roteiro(emergencia['roteiro'])
        json.dump(dataset, open(com_voz_path, 'w'), indent=4, ensure_ascii=False)
    else:
        #Sincronizar, caso o original tenha informações filtradas que ainda ñ chegaram no 'com_voz'
        dataset_com_voz = json.load(open(com_voz_path, 'r'))
        print(dataset_dir)
        for e1, e2 in zip(dataset, dataset_com_voz):
            assert e1['index'] == e2['index']
            for key in ['participacoes', 'Perfil do Solicitante', 'Emergencia']:
                if key in e1:
                    e2[key] = e1[key]
        json.dump(dataset_com_voz, open(com_voz_path, 'w'), indent=4, ensure_ascii=False)

    dataset = json.load(open(com_voz_path, 'r'))

    max_audios = 550
    audios_made = 0
    gemini_args = []
    print(com_voz_path, 'tem', len(dataset), 'amostras')
    for emergencia in dataset:
        index = emergencia['index']
        audio_gemini_path = emergencia['AudioGemini']
        if not os.path.exists(audio_gemini_path):
            gemini_args.append(emergencia)
            #print(audio_gemini_path, 'não existe')
        else:
            print(audio_gemini_path, 'existe')
        audios_made += 1
        if audios_made == max_audios:
            break
    print(com_voz_path, 'terá', len(gemini_args), 'audios novos gerados')
    
    with Pool(12) as pool:
        results = pool.map(generate_speech_gemini, gemini_args)

    '''audios_made = 0
    azure_args = []
    for emergencia in dataset:
        index = emergencia['index']
        audio_azure_path = emergencia['AudioAzure']
        if not os.path.exists(audio_azure_path):
            print(f'Generating speech for {index} into {audio_azure_path}')
            temp_audios_dir = azure_speech_dir + '/tmp'
            os.makedirs(temp_audios_dir, exist_ok=True)
            args = {
                'emergencia': emergencia,
                'temp_audios_dir': temp_audios_dir,
                'index': index,
            }
            azure_args.append(args)
        else:
            print(audio_azure_path, 'existe')
        audios_made += 1
        if audios_made == max_audios:
            break
    
    print(com_voz_path, 'terá', len(azure_args), 'audios novos gerados')
    with Pool(12) as pool:
        results = pool.map(generate_speech_azure, azure_args)'''

if __name__ == '__main__':
    generated_dir = 'generated'
    files = glob(generated_dir+'/*/chamadas_roteirizadas_final.json')
    files2 = [f for f in files if not 'equipe_hermes' in f]
    dataset_dirs = [os.path.dirname(f) for f in files2]

    for d in dataset_dirs:
        print(d)
        gerar_para_dataset(d)
    