import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, List
import os

class AudioPreprocessor:
    def __init__(self, sr: int = 22050, segment_length: float = 3.0, overlap: float = 0.5):
        self.sr = sr
        self.segment_length = segment_length
        self.overlap = overlap
        self.segment_samples = int(segment_length * sr)
        self.hop_length = int(self.segment_samples * (1 - overlap))
    
    def load_audio(self, file_path: str) -> np.ndarray:
        """Carrega arquivo de áudio"""
        audio, _ = librosa.load(file_path, sr=self.sr)
        return audio
    
    def normalize_amplitude(self, audio: np.ndarray) -> np.ndarray:
        """Normaliza amplitude do áudio"""
        return librosa.util.normalize(audio)
    
    def remove_noise(self, audio: np.ndarray, noise_factor: float = 0.1) -> np.ndarray:
        """Remove ruído básico usando filtro passa-alta"""
        return librosa.effects.preemphasis(audio)
    
    def segment_audio(self, audio: np.ndarray) -> List[np.ndarray]:
        """Segmenta áudio em janelas com overlap"""
        segments = []
        for start in range(0, len(audio) - self.segment_samples + 1, self.hop_length):
            segment = audio[start:start + self.segment_samples]
            if len(segment) == self.segment_samples:
                segments.append(segment)
        return segments
    
    def add_noise(self, audio: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
        """Data augmentation: adiciona ruído branco"""
        noise = np.random.randn(len(audio))
        return audio + noise_factor * noise
    
    def pitch_shift(self, audio: np.ndarray, n_steps: float = 2.0) -> np.ndarray:
        """Data augmentation: variação de pitch"""
        return librosa.effects.pitch_shift(audio, sr=self.sr, n_steps=n_steps)
    
    def time_stretch(self, audio: np.ndarray, rate: float = 1.1) -> np.ndarray:
        """Data augmentation: time stretching"""
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def preprocess_file(self, file_path: str, augment: bool = False) -> List[np.ndarray]:
        """Pipeline completo de pré-processamento"""
        audio = self.load_audio(file_path)
        audio = self.normalize_amplitude(audio)
        audio = self.remove_noise(audio)
        
        segments = self.segment_audio(audio)
        
        if augment:
            augmented_segments = []
            for segment in segments:
                augmented_segments.append(segment)
                augmented_segments.append(self.add_noise(segment))
                augmented_segments.append(self.pitch_shift(segment))
                augmented_segments.append(self.time_stretch(segment))
            return augmented_segments
        
        return segments