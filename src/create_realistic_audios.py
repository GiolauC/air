#!/usr/bin/env python3
"""
Cria áudios mais realistas para teste
"""

import numpy as np
import soundfile as sf
import os

def create_realistic_audios():
    print("Criando audios realistas para teste...")
    
    # Parâmetros
    sr = 22050
    duration = 60  # 60 segundos
    t = np.linspace(0, duration, sr * duration)
    
    audio_dir = "realistic_audios"
    os.makedirs(audio_dir, exist_ok=True)
    
    # 1. ÁUDIO NORMAL - Respiração regular constante
    print("Criando audio_normal_real.wav...")
    breath_freq = 0.25  # 15 respirações/min
    normal_audio = np.sin(2 * np.pi * breath_freq * t)  # Respiração base
    normal_audio += 0.3 * np.sin(2 * np.pi * breath_freq * 2 * t)  # Harmônico
    normal_audio += 0.05 * np.random.randn(len(t))  # Ruído mínimo
    normal_audio = normal_audio / np.max(np.abs(normal_audio)) * 0.7
    sf.write(f"{audio_dir}/audio_normal_real.wav", normal_audio, sr)
    
    # 2. ÁUDIO COM APNEIA - Pausas longas e frequentes
    print("Criando audio_apneia_real.wav...")
    apneia_audio = np.zeros_like(t)
    
    # Padrão: 10s respiração + 15s pausa + 10s respiração + 15s pausa...
    for i in range(0, len(t)):
        time_sec = i / sr
        cycle_pos = time_sec % 25  # Ciclo de 25 segundos
        
        if cycle_pos < 10:  # Primeiros 10s: respiração
            apneia_audio[i] = 0.8 * np.sin(2 * np.pi * breath_freq * time_sec)
        else:  # 15s seguintes: pausa (apneia)
            apneia_audio[i] = 0.02 * np.random.randn()  # Só ruído muito baixo
    
    apneia_audio += 0.03 * np.random.randn(len(t))  # Ruído de fundo
    apneia_audio = apneia_audio / np.max(np.abs(apneia_audio)) * 0.7
    sf.write(f"{audio_dir}/audio_apneia_real.wav", apneia_audio, sr)
    
    # 3. ÁUDIO MISTO - Algumas pausas menores
    print("Criando audio_misto_real.wav...")
    misto_audio = np.sin(2 * np.pi * breath_freq * t)  # Base normal
    
    # Adiciona pausas ocasionais (30% do tempo)
    for i in range(0, len(t)):
        time_sec = i / sr
        cycle_pos = time_sec % 40  # Ciclo de 40 segundos
        
        if 15 < cycle_pos < 25:  # Pausa de 10s a cada 40s
            misto_audio[i] *= 0.1  # Reduz drasticamente
    
    misto_audio += 0.04 * np.random.randn(len(t))
    misto_audio = misto_audio / np.max(np.abs(misto_audio)) * 0.7
    sf.write(f"{audio_dir}/audio_misto_real.wav", misto_audio, sr)
    
    print(f"\nAudios realistas criados em: {audio_dir}/")
    print("- audio_normal_real.wav (respiracao constante)")
    print("- audio_apneia_real.wav (pausas longas frequentes)")  
    print("- audio_misto_real.wav (pausas ocasionais)")
    
    return audio_dir

def test_realistic_audios():
    """Testa os áudios realistas"""
    audio_dir = create_realistic_audios()
    
    print(f"\nPara testar os audios realistas:")
    print(f"python inference.py --file {audio_dir}/audio_normal_real.wav")
    print(f"python inference.py --file {audio_dir}/audio_apneia_real.wav")
    print(f"python inference.py --file {audio_dir}/audio_misto_real.wav")

if __name__ == "__main__":
    test_realistic_audios()