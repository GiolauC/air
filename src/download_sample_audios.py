import os
import numpy as np
import soundfile as sf
from scipy import signal
import librosa

def create_sample_audios():
    """Cria áudios de exemplo para demonstração"""
    
    print("Criando áudios de exemplo...")
    
    # Cria diretório
    os.makedirs('sample_audios', exist_ok=True)
    
    # Configurações
    sr = 22050
    duration = 30  # 30 segundos
    t = np.linspace(0, duration, int(sr * duration))
    
    # 1. Áudio Normal - Respiração regular
    print("Criando audio_normal.wav...")
    
    # Respiração base (0.3 Hz = 18 respirações/min)
    breathing_freq = 0.3
    breathing = np.sin(2 * np.pi * breathing_freq * t)
    
    # Adiciona harmônicos para realismo
    breathing += 0.3 * np.sin(2 * np.pi * breathing_freq * 2 * t)
    breathing += 0.1 * np.sin(2 * np.pi * breathing_freq * 3 * t)
    
    # Ruído de fundo baixo
    noise = 0.05 * np.random.randn(len(t))
    
    # Combina
    normal_audio = 0.3 * breathing + noise
    
    # Normaliza
    normal_audio = normal_audio / np.max(np.abs(normal_audio)) * 0.7
    
    sf.write('sample_audios/audio_normal.wav', normal_audio, sr)
    
    # 2. Áudio com Apneia - Pausas na respiração
    print("Criando audio_apneia.wav...")
    
    apneia_audio = np.zeros_like(t)
    
    # Cria padrão de apneia: 10s respiração, 5s pausa, repetindo
    cycle_duration = 15  # segundos
    breath_duration = 10  # segundos de respiração
    
    for start_time in np.arange(0, duration, cycle_duration):
        start_idx = int(start_time * sr)
        breath_end_idx = int((start_time + breath_duration) * sr)
        
        if breath_end_idx < len(apneia_audio):
            # Período de respiração
            t_breath = t[start_idx:breath_end_idx] - start_time
            breathing_segment = np.sin(2 * np.pi * breathing_freq * t_breath)
            breathing_segment += 0.3 * np.sin(2 * np.pi * breathing_freq * 2 * t_breath)
            
            apneia_audio[start_idx:breath_end_idx] = 0.4 * breathing_segment
        
        # Período de pausa (apneia) - apenas ruído muito baixo
        pause_start_idx = breath_end_idx
        pause_end_idx = int((start_time + cycle_duration) * sr)
        
        if pause_end_idx < len(apneia_audio):
            pause_noise = 0.02 * np.random.randn(pause_end_idx - pause_start_idx)
            apneia_audio[pause_start_idx:pause_end_idx] = pause_noise
    
    # Adiciona ruído geral
    apneia_audio += 0.03 * np.random.randn(len(t))
    
    # Normaliza
    apneia_audio = apneia_audio / np.max(np.abs(apneia_audio)) * 0.7
    
    sf.write('sample_audios/audio_apneia.wav', apneia_audio, sr)
    
    # 3. Áudio Misto - Apneia moderada
    print("Criando audio_misto.wav...")
    
    misto_audio = np.zeros_like(t)
    
    # Padrão misto: respiração normal com algumas pausas
    for i, start_time in enumerate(np.arange(0, duration, 10)):
        start_idx = int(start_time * sr)
        end_idx = int((start_time + 10) * sr)
        
        if end_idx > len(misto_audio):
            end_idx = len(misto_audio)
        
        t_segment = t[start_idx:end_idx] - start_time
        
        if i % 3 == 0:  # A cada 3 segmentos, uma pausa (apneia leve)
            # Respiração reduzida
            breathing_segment = 0.2 * np.sin(2 * np.pi * breathing_freq * t_segment)
            breathing_segment += 0.1 * np.sin(2 * np.pi * breathing_freq * 2 * t_segment)
        else:
            # Respiração normal
            breathing_segment = np.sin(2 * np.pi * breathing_freq * t_segment)
            breathing_segment += 0.3 * np.sin(2 * np.pi * breathing_freq * 2 * t_segment)
        
        misto_audio[start_idx:end_idx] = 0.35 * breathing_segment
    
    # Adiciona ruído
    misto_audio += 0.04 * np.random.randn(len(t))
    
    # Normaliza
    misto_audio = misto_audio / np.max(np.abs(misto_audio)) * 0.7
    
    sf.write('sample_audios/audio_misto.wav', misto_audio, sr)
    
    print("✅ Áudios de exemplo criados com sucesso!")
    print("   - sample_audios/audio_normal.wav (respiração normal)")
    print("   - sample_audios/audio_apneia.wav (com pausas/apneia)")
    print("   - sample_audios/audio_misto.wav (apneia moderada)")
    print("\n🎵 Para testar:")
    print("   python inference.py --file sample_audios/audio_normal.wav")
    print("   python inference.py --file sample_audios/audio_apneia.wav")
    print("   python inference.py --file sample_audios/audio_misto.wav")

if __name__ == "__main__":
    create_sample_audios()