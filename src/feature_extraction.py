import numpy as np
import librosa
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple

class FeatureExtractor:
    def __init__(self, sr: int = 22050, n_mfcc: int = 13, n_mels: int = 128):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        self.scaler = MinMaxScaler()
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """Extrai MFCCs"""
        mfccs = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=self.n_mfcc)
        return np.mean(mfccs.T, axis=0)
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extrai Log-Mel Spectrogram"""
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=self.sr, n_mels=self.n_mels)
        log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        return np.mean(log_mel_spec.T, axis=0)
    
    def extract_zcr(self, audio: np.ndarray) -> float:
        """Extrai Zero Crossing Rate"""
        zcr = librosa.feature.zero_crossing_rate(audio)
        return np.mean(zcr)
    
    def extract_energy(self, audio: np.ndarray) -> float:
        """Extrai energia do sinal"""
        energy = np.sum(audio ** 2) / len(audio)
        return energy
    
    def extract_pitch(self, audio: np.ndarray) -> Tuple[float, float]:
        """Extrai pitch (fundamental frequency)"""
        pitches, magnitudes = librosa.piptrack(y=audio, sr=self.sr)
        pitch_values = []
        
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)
        
        if pitch_values:
            return np.mean(pitch_values), np.std(pitch_values)
        return 0.0, 0.0
    
    def extract_features(self, audio_segments: List[np.ndarray]) -> np.ndarray:
        """Extrai todas as features de uma lista de segmentos"""
        features = []
        
        for segment in audio_segments:
            # MFCCs
            mfccs = self.extract_mfcc(segment)
            
            # Mel Spectrogram
            mel_spec = self.extract_mel_spectrogram(segment)
            
            # ZCR
            zcr = self.extract_zcr(segment)
            
            # Energy
            energy = self.extract_energy(segment)
            
            # Pitch
            pitch_mean, pitch_std = self.extract_pitch(segment)
            
            # Combina todas as features
            feature_vector = np.concatenate([
                mfccs,
                mel_spec,
                [zcr, energy, pitch_mean, pitch_std]
            ])
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def normalize_features(self, features: np.ndarray, fit: bool = True) -> np.ndarray:
        """Normaliza features usando Min-Max scaling"""
        if fit:
            return self.scaler.fit_transform(features)
        else:
            return self.scaler.transform(features)
    
    def get_feature_names(self) -> List[str]:
        """Retorna nomes das features"""
        names = []
        names.extend([f'mfcc_{i}' for i in range(self.n_mfcc)])
        names.extend([f'mel_{i}' for i in range(self.n_mels)])
        names.extend(['zcr', 'energy', 'pitch_mean', 'pitch_std'])
        return names