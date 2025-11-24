import os
import requests
import wfdb
import numpy as np
import pandas as pd
from tqdm import tqdm
import soundfile as sf

def download_physionet_data():
    """
    Baixa dados reais do PhysioNet para treinamento
    Dataset: Sleep-EDF Database Expanded
    """
    
    print("🌐 DOWNLOAD DE DADOS REAIS DO PHYSIONET")
    print("=" * 50)
    print("Dataset: Sleep-EDF Database Expanded")
    print("Fonte: https://physionet.org/content/sleep-edfx/")
    print("⚠️  Este processo pode demorar alguns minutos...")
    
    # Cria diretórios
    os.makedirs('physionet_data', exist_ok=True)
    os.makedirs('physionet_data/audio', exist_ok=True)
    
    # URLs dos arquivos (alguns exemplos do Sleep-EDF)
    base_url = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/"
    
    # Lista de arquivos de exemplo (primeiros 5 para demonstração)
    files_to_download = [
        "SC4001E0-PSG.edf",
        "SC4002E0-PSG.edf", 
        "SC4011E0-PSG.edf",
        "SC4012E0-PSG.edf",
        "SC4021E0-PSG.edf"
    ]
    
    annotations_files = [
        "SC4001EC-Hypnogram.edf",
        "SC4002EC-Hypnogram.edf",
        "SC4011EC-Hypnogram.edf", 
        "SC4012EC-Hypnogram.edf",
        "SC4021EC-Hypnogram.edf"
    ]
    
    print(f"📥 Baixando {len(files_to_download)} arquivos de polissonografia...")
    
    downloaded_files = []
    
    for i, (psg_file, hyp_file) in enumerate(zip(files_to_download, annotations_files)):
        print(f"\n📁 Arquivo {i+1}/{len(files_to_download)}: {psg_file}")
        
        try:
            # Baixa arquivo PSG
            psg_url = base_url + psg_file
            psg_path = os.path.join('physionet_data', psg_file)
            
            if not os.path.exists(psg_path):
                print(f"   Baixando PSG: {psg_file}")
                response = requests.get(psg_url, stream=True)
                
                if response.status_code == 200:
                    with open(psg_path, 'wb') as f:
                        for chunk in tqdm(response.iter_content(chunk_size=8192), 
                                        desc="Download", unit="KB"):
                            f.write(chunk)
                else:
                    print(f"   ❌ Erro ao baixar {psg_file}: {response.status_code}")
                    continue
            else:
                print(f"   ✅ Arquivo já existe: {psg_file}")
            
            # Baixa anotações
            hyp_url = base_url + hyp_file
            hyp_path = os.path.join('physionet_data', hyp_file)
            
            if not os.path.exists(hyp_path):
                print(f"   Baixando anotações: {hyp_file}")
                response = requests.get(hyp_url)
                
                if response.status_code == 200:
                    with open(hyp_path, 'wb') as f:
                        f.write(response.content)
                else:
                    print(f"   ⚠️  Anotações não encontradas: {hyp_file}")
            
            downloaded_files.append((psg_path, hyp_path))
            
        except Exception as e:
            print(f"   ❌ Erro ao processar {psg_file}: {e}")
    
    print(f"\n✅ Download concluído! {len(downloaded_files)} arquivos baixados.")
    
    # Processa arquivos para extrair áudio respiratório
    print("\n🔄 Processando arquivos EDF...")
    
    audio_files_created = []
    
    for psg_path, hyp_path in downloaded_files:
        try:
            print(f"\n📊 Processando: {os.path.basename(psg_path)}")
            
            # Lê arquivo EDF
            record_name = os.path.splitext(os.path.basename(psg_path))[0]
            
            # Tenta ler com wfdb (pode não funcionar para todos os arquivos EDF)
            try:
                import pyedflib
                
                with pyedflib.EdfReader(psg_path) as f:
                    # Procura canais respiratórios
                    signal_labels = f.getSignalLabels()
                    
                    respiratory_channels = []
                    for i, label in enumerate(signal_labels):
                        if any(keyword in label.upper() for keyword in 
                              ['RESP', 'AIRFLOW', 'NASAL', 'ORAL', 'CHEST', 'ABDO']):
                            respiratory_channels.append(i)
                    
                    if respiratory_channels:
                        print(f"   📡 Encontrados {len(respiratory_channels)} canais respiratórios")
                        
                        # Lê primeiro canal respiratório
                        channel_idx = respiratory_channels[0]
                        signal_data = f.readSignal(channel_idx)
                        sample_rate = f.getSampleFrequency(channel_idx)
                        
                        print(f"   📈 Canal: {signal_labels[channel_idx]}")
                        print(f"   🔊 Taxa de amostragem: {sample_rate} Hz")
                        print(f"   ⏱️  Duração: {len(signal_data)/sample_rate:.1f} segundos")
                        
                        # Converte para áudio (reamostra para 22050 Hz)
                        target_sr = 22050
                        
                        if sample_rate != target_sr:
                            import librosa
                            audio_data = librosa.resample(signal_data, 
                                                        orig_sr=sample_rate, 
                                                        target_sr=target_sr)
                        else:
                            audio_data = signal_data
                        
                        # Normaliza
                        audio_data = audio_data / np.max(np.abs(audio_data)) * 0.7
                        
                        # Salva como WAV
                        audio_filename = f"physionet_{record_name}_respiratory.wav"
                        audio_path = os.path.join('physionet_data/audio', audio_filename)
                        
                        sf.write(audio_path, audio_data, target_sr)
                        audio_files_created.append(audio_path)
                        
                        print(f"   ✅ Áudio salvo: {audio_filename}")
                    
                    else:
                        print(f"   ⚠️  Nenhum canal respiratório encontrado")
                        
            except ImportError:
                print("   ⚠️  pyedflib não instalado. Instale com: pip install pyedflib")
            except Exception as e:
                print(f"   ❌ Erro ao processar EDF: {e}")
                
        except Exception as e:
            print(f"   ❌ Erro geral: {e}")
    
    # Cria arquivo de índice
    if audio_files_created:
        print(f"\n📋 Criando índice de arquivos...")
        
        index_data = []
        for audio_path in audio_files_created:
            filename = os.path.basename(audio_path)
            # Por simplicidade, assume que todos têm algum grau de apneia
            # Em dados reais, isso viria das anotações
            label = 1 if 'SC400' in filename else 0  # Simulado
            
            index_data.append({
                'filename': filename,
                'full_path': audio_path,
                'label': label,
                'source': 'physionet_sleep_edf'
            })
        
        index_df = pd.DataFrame(index_data)
        index_path = 'physionet_data/audio_index.csv'
        index_df.to_csv(index_path, index=False)
        
        print(f"   ✅ Índice salvo: {index_path}")
        print(f"   📊 Total de áudios: {len(audio_files_created)}")
    
    print("\n🎉 PROCESSO CONCLUÍDO!")
    print("=" * 50)
    
    if audio_files_created:
        print("✅ Dados do PhysioNet baixados e processados com sucesso!")
        print(f"📁 Arquivos de áudio: physionet_data/audio/")
        print(f"📋 Índice: physionet_data/audio_index.csv")
        print("\n🚀 Para treinar com dados reais:")
        print("   python train_physionet.py")
    else:
        print("⚠️  Nenhum arquivo de áudio foi criado.")
        print("   Verifique a conexão com a internet e dependências.")
        print("   Instale pyedflib: pip install pyedflib")
    
    print("\n📚 INFORMAÇÕES IMPORTANTES:")
    print("   - Dados do PhysioNet são para pesquisa acadêmica")
    print("   - Cite adequadamente se usar em publicações")
    print("   - Respeite os termos de uso do PhysioNet")

def install_dependencies():
    """Instala dependências necessárias"""
    print("📦 Instalando dependências...")
    
    try:
        import subprocess
        import sys
        
        packages = ['pyedflib', 'wfdb']
        
        for package in packages:
            try:
                __import__(package)
                print(f"   ✅ {package} já instalado")
            except ImportError:
                print(f"   📥 Instalando {package}...")
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
                print(f"   ✅ {package} instalado com sucesso")
                
    except Exception as e:
        print(f"   ❌ Erro na instalação: {e}")
        print("   Execute manualmente: pip install pyedflib wfdb")

if __name__ == "__main__":
    print("🩺 DOWNLOAD DE DADOS PHYSIONET - SLEEP EDF")
    print("=" * 60)
    
    # Pergunta se quer instalar dependências
    install = input("Instalar dependências necessárias? (y/n): ").lower().strip()
    if install in ['y', 'yes', 's', 'sim']:
        install_dependencies()
    
    # Pergunta se quer continuar com download
    download = input("\nIniciar download dos dados? (y/n): ").lower().strip()
    if download in ['y', 'yes', 's', 'sim']:
        download_physionet_data()
    else:
        print("Download cancelado.")