import os
import requests
import zipfile
from typing import List, Tuple
import numpy as np
import wfdb
import pandas as pd

class PhysioNetLoader:
    """Carregador de dados do PhysioNet para apneia do sono"""
    
    def __init__(self, data_dir: str = "data/physionet"):
        self.data_dir = data_dir
        self.base_url = "https://physionet.org/files/slpdb/1.0.0/"
        
    def download_dataset(self, records: List[str] = None):
        """Baixa dados do PhysioNet SLPDB"""
        if records is None:
            # Alguns registros exemplo
            records = ['slp01a', 'slp01b', 'slp02a', 'slp02b']
        
        os.makedirs(self.data_dir, exist_ok=True)
        
        for record in records:
            print(f"Baixando {record}...")
            
            # Baixa arquivos .dat, .hea, .st
            for ext in ['.dat', '.hea', '.st']:
                url = f"{self.base_url}{record}{ext}"
                filepath = os.path.join(self.data_dir, f"{record}{ext}")
                
                if not os.path.exists(filepath):
                    try:
                        response = requests.get(url)
                        with open(filepath, 'wb') as f:
                            f.write(response.content)
                        print(f"  ✅ {record}{ext}")
                    except:
                        print(f"  ❌ Erro ao baixar {record}{ext}")
    
    def load_record(self, record_name: str) -> Tuple[np.ndarray, dict]:
        """Carrega um registro do PhysioNet"""
        record_path = os.path.join(self.data_dir, record_name)
        
        # Carrega sinal
        record = wfdb.rdrecord(record_path)
        
        # Carrega anotações de apneia
        try:
            annotation = wfdb.rdann(record_path, 'st')
            apnea_events = self.parse_apnea_annotations(annotation)
        except:
            apnea_events = []
        
        return record.p_signal, {
            'fs': record.fs,
            'sig_name': record.sig_name,
            'apnea_events': apnea_events
        }
    
    def parse_apnea_annotations(self, annotation) -> List[dict]:
        """Extrai eventos de apneia das anotações"""
        events = []
        for i, (sample, symbol) in enumerate(zip(annotation.sample, annotation.symbol)):
            if symbol in ['A', 'H', 'O']:  # Apneia, Hipopneia, Obstrutiva
                events.append({
                    'start_sample': sample,
                    'type': symbol,
                    'duration': 30 * annotation.fs if i < len(annotation.sample)-1 
                              else annotation.sample[i+1] - sample
                })
        return events
    
    def extract_audio_segments(self, record_name: str, channel: int = 0) -> Tuple[List[np.ndarray], List[int]]:
        """Extrai segmentos de áudio com labels de apneia"""
        signal, metadata = self.load_record(record_name)
        
        if signal.ndim > 1:
            audio = signal[:, channel]  # Seleciona canal
        else:
            audio = signal
            
        fs = metadata['fs']
        apnea_events = metadata['apnea_events']
        
        # Segmenta em janelas de 30 segundos
        segment_length = 30 * fs
        segments = []
        labels = []
        
        for i in range(0, len(audio) - segment_length, segment_length // 2):
            segment = audio[i:i + segment_length]
            
            # Verifica se há apneia neste segmento
            has_apnea = self.check_apnea_in_segment(i, i + segment_length, apnea_events)
            
            segments.append(segment)
            labels.append(1 if has_apnea else 0)
        
        return segments, labels
    
    def check_apnea_in_segment(self, start_sample: int, end_sample: int, apnea_events: List[dict]) -> bool:
        """Verifica se há evento de apneia no segmento"""
        for event in apnea_events:
            event_start = event['start_sample']
            event_end = event_start + event['duration']
            
            # Verifica sobreposição
            if not (event_end <= start_sample or event_start >= end_sample):
                return True
        return False
    
    def create_dataset_from_physionet(self, records: List[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Cria dataset a partir dos dados do PhysioNet"""
        if records is None:
            records = ['slp01a', 'slp01b', 'slp02a', 'slp02b']
        
        all_segments = []
        all_labels = []
        
        for record in records:
            try:
                segments, labels = self.extract_audio_segments(record)
                all_segments.extend(segments)
                all_labels.extend(labels)
                print(f"✅ {record}: {len(segments)} segmentos")
            except Exception as e:
                print(f"❌ Erro em {record}: {e}")
        
        return np.array(all_segments), np.array(all_labels)