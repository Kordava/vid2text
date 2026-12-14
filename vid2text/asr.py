"""Load faster-whisper models and transcribe audio into timed segments."""

import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from faster_whisper import WhisperModel

from .models import Config, Segment, WhisperModel as ModelType, DeviceType, DataType
from .utils import get_logger, Timer, detect_optimal_device, detect_optimal_dtype


class ASRProcessor:
    """Класс для обработки автоматического распознавания речи"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger()
        self.model = None
        self.device = None
        self.dtype = None
        
        # Определяем устройство и тип данных
        self._setup_device_and_dtype()
        
        # Загружаем модель
        self._load_model()
    
    def _setup_device_and_dtype(self):
        """Настроить устройство и тип данных"""
        # Определяем устройство
        if self.config.device == DeviceType.AUTO:
            self.device = detect_optimal_device()
        else:
            self.device = self.config.device.value
        
        # Определяем тип данных
        if self.config.dtype == DataType.AUTO:
            self.dtype = detect_optimal_dtype(self.device)
        else:
            self.dtype = self.config.dtype.value
        
        self.logger.info(f"Используем устройство: {self.device}, тип данных: {self.dtype}")
    
    def _load_model(self):
        """Загрузить модель Whisper"""
        with Timer(f"Загрузка модели {self.config.model.value}"):
            try:
                self.logger.info(f"Загружаем модель Whisper: {self.config.model.value}")
                
                # Загружаем модель с указанными параметрами
                self.model = WhisperModel(
                    model_size_or_path=self.config.model.value,
                    device=self.device,
                    compute_type=self.dtype,
                    download_root=None,  # Используем кеш по умолчанию
                    local_files_only=False
                )
                
                self.logger.info("Модель Whisper загружена успешно")
                
            except Exception as e:
                self.logger.error(f"Ошибка загрузки модели: {e}")
                raise
    
    def transcribe_audio(self, audio_path: Path) -> Tuple[List[Segment], str]:
        """
        Транскрибировать аудиофайл
        
        Args:
            audio_path: Путь к аудиофайлу
            
        Returns:
            Кортеж (сегменты с текстом, определенный язык)
        """
        with Timer(f"Транскрипция {audio_path.name}"):
            try:
                # Определяем язык
                detected_language = self._detect_language(audio_path)
                
                # Транскрибируем весь файл целиком
                transcribed_segments = self._transcribe_full_audio(audio_path, detected_language)
                
                self.logger.debug(f"Транскрипция завершена: {len(transcribed_segments)} сегментов")
                return transcribed_segments, detected_language
                
            except Exception as e:
                self.logger.error(f"Ошибка транскрипции: {e}")
                raise
    
    def _detect_language(self, audio_path: Path) -> str:
        """Определить язык аудио"""
        if self.config.language != "auto":
            return self.config.language
        
        try:
            self.logger.debug("Определяем язык...")
            
            # Используем модель для определения языка
            segments, info = self.model.transcribe(
                str(audio_path),
                language=None,  # Автоопределение
                task="transcribe",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                initial_prompt=None,
                word_timestamps=False,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500)
            )
            
            # Получаем информацию о языке
            detected_language = info.language if info else "unknown"
            confidence = info.language_probability if info else 0.0
            
            self.logger.info(f"Определен язык: {detected_language} (уверенность: {confidence:.2f})")
            return detected_language
            
        except Exception as e:
            self.logger.warning(f"Ошибка определения языка: {e}, используем 'en'")
            return "en"
    
    
    def _transcribe_full_audio(self, audio_path: Path, language: str) -> List[Segment]:
        """Recognize speech and preserve segment timestamps for the full input."""
        try:
            # Получаем параметры транскрипции на основе настроек качества
            params = self.config.get_transcription_params()
            
            # Транскрибируем весь файл с параметрами качества
            segments, info = self.model.transcribe(
                str(audio_path),
                language=language,
                task="transcribe",
                beam_size=params["beam_size"],
                best_of=params["best_of"],
                temperature=params["temperature"],
                condition_on_previous_text=params["condition_on_previous_text"],
                word_timestamps=True,
                vad_filter=False  # Отключаем внутренний VAD, используем только внешний
            )
            
            # Конвертируем в наши сегменты
            transcribed_segments = []
            for segment in segments:
                transcribed_segments.append(Segment(
                    start=segment.start,
                    end=segment.end,
                    text=segment.text.strip(),
                    language=language
                ))
            
            return transcribed_segments
            
        except Exception as e:
            self.logger.error(f"Ошибка транскрипции полного аудио: {e}")
            raise
    
    
    
    def get_model_info(self) -> Dict[str, Any]:
        """Получить информацию о модели"""
        return {
            "model_size": self.config.model.value,
            "device": self.device,
            "dtype": self.dtype,
            "language": self.config.language
        }


# Глобальный кэш процессоров ASR
_asr_processors: Dict[str, ASRProcessor] = {}

def transcribe_audio_file(audio_path: Path, config: Config) -> Tuple[List[Segment], str]:
    """Основная функция для транскрипции аудиофайла"""
    # Создаем ключ для кэша на основе конфигурации
    cache_key = f"{config.model.value}_{config.device.value}_{config.dtype.value}_{config.language}"
    
    # Получаем или создаем процессор
    if cache_key not in _asr_processors:
        _asr_processors[cache_key] = ASRProcessor(config)
    
    processor = _asr_processors[cache_key]
    return processor.transcribe_audio(audio_path)


def create_asr_processor(config: Config) -> ASRProcessor:
    """Создать процессор ASR"""
    return ASRProcessor(config)


def validate_model_size(model_size: str) -> bool:
    """Проверить валидность размера модели"""
    valid_sizes = ["tiny", "base", "small", "medium", "large"]
    return model_size in valid_sizes


def get_model_requirements(model_size: str) -> Dict[str, Any]:
    """Получить требования модели"""
    requirements = {
        "tiny": {"memory_gb": 1, "speed": "fastest"},
        "base": {"memory_gb": 1, "speed": "fast"},
        "small": {"memory_gb": 2, "speed": "medium"},
        "medium": {"memory_gb": 5, "speed": "slow"},
        "large": {"memory_gb": 10, "speed": "slowest"}
    }
    
    return requirements.get(model_size, {"memory_gb": 2, "speed": "medium"})
