"""
Pydantic модели для конфигурации и DTO
"""

from pathlib import Path
from typing import List, Optional, Union, Literal
from pydantic import BaseModel, Field, field_validator
from enum import Enum


class DeviceType(str, Enum):
    """Типы устройств для обработки"""
    AUTO = "auto"
    CPU = "cpu"
    CUDA = "cuda"


class DataType(str, Enum):
    """Типы данных для модели"""
    AUTO = "auto"
    FLOAT16 = "float16"
    FLOAT32 = "float32"


class VADMethod(str, Enum):
    """Методы Voice Activity Detection"""
    NONE = "none"


class WhisperModel(str, Enum):
    """Модели Whisper"""
    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


class Config(BaseModel):
    """Основная конфигурация приложения"""
    
    # Входные параметры
    input_path: Union[str, Path] = Field(..., description="Путь к файлу/папке или URL")
    language: str = Field(default="auto", description="Язык для распознавания")
    model: WhisperModel = Field(default=WhisperModel.LARGE, description="Модель Whisper")
    
    # Опции обработки
    recursive: bool = Field(default=False, description="Рекурсивный обход папок")
    pattern: str = Field(default="*.mp4,*.mkv,*.mov,*.mp3,*.wav", description="Паттерн фильтрации файлов")
    out_dir: Optional[Path] = Field(default=None, description="Выходная директория")
    overwrite: bool = Field(default=True, description="Перезаписывать существующие файлы")
    concurrency: int = Field(default=1, ge=1, le=16, description="Количество параллельных процессов")
    
    # Параметры устройства и производительности
    device: DeviceType = Field(default=DeviceType.AUTO, description="Устройство для обработки")
    dtype: DataType = Field(default=DataType.AUTO, description="Тип данных")
    
    # VAD параметры
    vad: VADMethod = Field(default=VADMethod.NONE, description="Метод VAD")
    segment_silence: float = Field(default=0.5, ge=0.1, le=10.0, description="Минимальная тишина для разбиения")
    
    # Параметры качества транскрипции
    quality: str = Field(default="high", description="Качество транскрипции: fast, balanced, high")
    beam_size: int = Field(default=1, ge=1, le=10, description="Размер луча для поиска")
    best_of: int = Field(default=1, ge=1, le=10, description="Количество вариантов для выбора")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0, description="Температура для генерации")
    
    
    # Дополнительные опции
    timestamps: bool = Field(default=False, description="Сохранять временные метки в SRT")
    verbose: bool = Field(default=False, description="Подробный вывод")
    quiet: bool = Field(default=False, description="Тихий режим")
    
    @field_validator('pattern')
    @classmethod
    def validate_pattern(cls, v):
        """Валидация паттерна файлов"""
        if not v or not v.strip():
            raise ValueError("Паттерн не может быть пустым")
        return v.strip()
    
    # Валидация concurrency уже есть в Field(ge=1, le=16)
    
    @field_validator('quality')
    @classmethod
    def validate_quality(cls, v):
        """Валидация параметра качества"""
        valid_qualities = ['fast', 'balanced', 'high']
        if v not in valid_qualities:
            raise ValueError(f"Качество должно быть одним из: {', '.join(valid_qualities)}")
        return v
    
    def get_transcription_params(self) -> dict:
        """Получить параметры транскрипции на основе настроек качества"""
        if self.quality == "fast":
            return {
                "beam_size": 1,
                "best_of": 1,
                "temperature": 0.0,
                "condition_on_previous_text": True
            }
        elif self.quality == "balanced":
            return {
                "beam_size": 3,
                "best_of": 3,
                "temperature": [0.0, 0.2, 0.4],
                "condition_on_previous_text": True
            }
        elif self.quality == "high":
            return {
                "beam_size": 5,
                "best_of": 5,
                "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                "condition_on_previous_text": True
            }
        else:
            # Fallback к быстрым параметрам
            return {
                "beam_size": 1,
                "best_of": 1,
                "temperature": 0.0,
                "condition_on_previous_text": True
            }
    
    @field_validator('language')
    @classmethod
    def validate_language(cls, v):
        """Валидация языка"""
        if v != "auto" and len(v) != 2:
            raise ValueError("Язык должен быть 'auto' или двухбуквенный код (например, 'ru', 'en')")
        return v


class Segment(BaseModel):
    """Сегмент аудио с временными метками"""
    start: float = Field(..., description="Начало сегмента в секундах")
    end: float = Field(..., description="Конец сегмента в секундах")
    text: str = Field(default="", description="Текст сегмента")
    language: Optional[str] = Field(default=None, description="Определенный язык сегмента")
    
    @field_validator('end')
    @classmethod
    def validate_end(cls, v, info):
        """Валидация конца сегмента"""
        if hasattr(info, 'data') and 'start' in info.data and v <= info.data['start']:
            raise ValueError("Конец сегмента должен быть больше начала")
        return v


class SRTSegment(BaseModel):
    """Сегмент для SRT файла"""
    index: int = Field(..., description="Номер сегмента")
    start_time: str = Field(..., description="Время начала в формате SRT")
    end_time: str = Field(..., description="Время конца в формате SRT")
    text: str = Field(..., description="Текст сегмента")


class Task(BaseModel):
    """Задача для обработки файла"""
    input_path: Path = Field(..., description="Путь к входному файлу")
    output_txt_path: Path = Field(..., description="Путь к выходному TXT файлу")
    output_srt_path: Optional[Path] = Field(default=None, description="Путь к выходному SRT файлу")
    config: Config = Field(..., description="Конфигурация обработки")
    
    @field_validator('input_path')
    @classmethod
    def validate_input_path(cls, v):
        """Валидация входного пути"""
        if not v.exists():
            raise ValueError(f"Входной файл не существует: {v}")
        return v


class Result(BaseModel):
    """Результат обработки файла"""
    input_path: Path = Field(..., description="Путь к обработанному файлу")
    success: bool = Field(..., description="Успешность обработки")
    output_txt_path: Optional[Path] = Field(default=None, description="Путь к созданному TXT файлу")
    output_srt_path: Optional[Path] = Field(default=None, description="Путь к созданному SRT файлу")
    error_message: Optional[str] = Field(default=None, description="Сообщение об ошибке")
    processing_time: float = Field(default=0.0, description="Время обработки в секундах")
    language_detected: Optional[str] = Field(default=None, description="Определенный язык")
    
    @classmethod
    def success_result(cls, input_path: Path, output_txt_path: Path, 
                      output_srt_path: Optional[Path] = None,
                      processing_time: float = 0.0,
                      language_detected: Optional[str] = None) -> 'Result':
        """Создать успешный результат"""
        return cls(
            input_path=input_path,
            success=True,
            output_txt_path=output_txt_path,
            output_srt_path=output_srt_path,
            processing_time=processing_time,
            language_detected=language_detected
        )
    
    @classmethod
    def error_result(cls, input_path: Path, error_message: str, 
                    processing_time: float = 0.0) -> 'Result':
        """Создать результат с ошибкой"""
        return cls(
            input_path=input_path,
            success=False,
            error_message=error_message,
            processing_time=processing_time
        )
    
    @classmethod
    def skipped_result(cls, input_path: Path) -> 'Result':
        """Создать результат для пропущенного файла"""
        return cls(
            input_path=input_path,
            success=True,
            error_message="Файл пропущен (уже существует)"
        )


class ProcessingStats(BaseModel):
    """Статистика обработки"""
    total_files: int = Field(default=0, description="Общее количество файлов")
    processed: int = Field(default=0, description="Успешно обработано")
    skipped: int = Field(default=0, description="Пропущено")
    errors: int = Field(default=0, description="Ошибок")
    total_time: float = Field(default=0.0, description="Общее время обработки")
    average_speed: float = Field(default=0.0, description="Средняя скорость (x RT)")
    device_used: str = Field(default="unknown", description="Использованное устройство")
    
    @property
    def success_rate(self) -> float:
        """Процент успешных обработок"""
        if self.total_files == 0:
            return 0.0
        return (self.processed + self.skipped) / self.total_files * 100
