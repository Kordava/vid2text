"""
Утилиты для логов, времени, временных файлов и хешей
"""

import os
import sys
import time
import hashlib
import tempfile
import logging
import multiprocessing
from pathlib import Path
from typing import Optional, Union, Dict, Any
from contextlib import contextmanager
from datetime import datetime

import torch
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress, TaskID, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn


class Logger:
    """Централизованный логгер для приложения"""
    
    _instance: Optional['Logger'] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._console = None
            cls._instance._logger = None
        return cls._instance
    
    def __init__(self):
        if self._logger is None:
            self._setup_logger()
    
    def _setup_logger(self):
        """Configure console logging and add a file handler when writable."""
        # Настройка консоли
        self._console = Console()

        # Создаем логгер
        self._logger = logging.getLogger("vid2text")
        self._logger.setLevel(logging.DEBUG)
        
        # Очищаем существующие хендлеры
        self._logger.handlers.clear()
        
        try:
            log_dir = Path.home() / ".vid2text" / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"vid2text_{datetime.now().strftime('%Y%m%d')}.log"
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
        except (OSError, RuntimeError):
            # File logging is optional in read-only homes and containers without a home.
            pass
        else:
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            ))
            self._logger.addHandler(file_handler)
        
        # Консольный хендлер с Rich (только в главном процессе)
        if multiprocessing.current_process().name == 'MainProcess':
            console_handler = RichHandler(
                console=self._console,
                show_time=False,
                show_path=False,
                markup=True
            )
            console_handler.setLevel(logging.INFO)
            self._logger.addHandler(console_handler)
        else:
            # В дочерних процессах используем простой консольный хендлер
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.WARNING)  # Только предупреждения и ошибки
            self._logger.addHandler(console_handler)
    
    @property
    def console(self) -> Console:
        """Получить консоль для вывода"""
        return self._console
    
    def get_logger(self) -> logging.Logger:
        """Получить логгер"""
        return self._logger


def get_logger() -> logging.Logger:
    """Получить глобальный логгер"""
    return Logger().get_logger()


def get_console() -> Console:
    """Получить глобальную консоль"""
    return Logger().console


class Timer:
    """Контекстный менеджер для измерения времени"""
    
    def __init__(self, description: str = "Операция"):
        self.description = description
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
    
    def __enter__(self):
        self.start_time = time.time()
        get_logger().debug(f"Начало: {self.description}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        get_logger().debug(f"Завершено: {self.description} за {duration:.2f}с")
    
    @property
    def elapsed(self) -> float:
        """Получить прошедшее время"""
        if self.start_time is None:
            return 0.0
        end = self.end_time or time.time()
        return end - self.start_time


@contextmanager
def temp_file(suffix: str = ".tmp", prefix: str = "vid2text_", 
              delete: bool = True) -> Path:
    """Контекстный менеджер для временного файла"""
    temp_file = None
    try:
        temp_file = tempfile.NamedTemporaryFile(
            suffix=suffix, 
            prefix=prefix, 
            delete=False
        )
        temp_path = Path(temp_file.name)
        temp_file.close()
        yield temp_path
    finally:
        if temp_file and temp_path.exists() and delete:
            try:
                temp_path.unlink()
            except OSError:
                pass  # Игнорируем ошибки удаления


@contextmanager
def temp_dir(prefix: str = "vid2text_", delete: bool = True) -> Path:
    """Контекстный менеджер для временной директории"""
    temp_dir = None
    try:
        temp_dir = tempfile.mkdtemp(prefix=prefix)
        temp_path = Path(temp_dir)
        yield temp_path
    finally:
        if temp_dir and temp_path.exists() and delete:
            try:
                import shutil
                shutil.rmtree(temp_path)
            except OSError:
                pass  # Игнорируем ошибки удаления


def calculate_file_hash(file_path: Union[str, Path], algorithm: str = "md5") -> str:
    """Вычислить хеш файла"""
    hash_func = getattr(hashlib, algorithm)()
    
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_func.update(chunk)
    
    return hash_func.hexdigest()


def format_duration(seconds: float) -> str:
    """Форматировать длительность в читаемый вид"""
    if seconds < 60:
        return f"{seconds:.1f}с"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}м"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}ч"


def format_speed(rt_factor: float) -> str:
    """Форматировать скорость обработки"""
    if rt_factor >= 1:
        return f"{rt_factor:.1f}x RT"
    else:
        return f"{1/rt_factor:.1f}x быстрее"


def get_device_info() -> Dict[str, Any]:
    """Получить информацию об устройстве"""
    info = {
        "device": "cpu",
        "cuda_available": False,
        "cuda_version": None,
        "gpu_count": 0,
        "gpu_names": []
    }
    
    if torch.cuda.is_available():
        info.update({
            "device": "cuda",
            "cuda_available": True,
            "cuda_version": torch.version.cuda,
            "gpu_count": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        })
    
    return info


def detect_optimal_device(device_preference: str = "auto") -> str:
    """Определить оптимальное устройство для обработки"""
    if device_preference == "auto":
        if torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    else:
        return device_preference


def detect_optimal_dtype(device: str, dtype_preference: str = "auto") -> str:
    """Определить оптимальный тип данных"""
    if dtype_preference == "auto":
        if device == "cuda":
            return "float16"
        else:
            return "float32"
    else:
        return dtype_preference


class ProgressTracker:
    """Трекер прогресса для обработки файлов"""
    
    def __init__(self, total: int, description: str = "Обработка"):
        self.total = total
        self.description = description
        self.progress: Optional[Progress] = None
        self.task_id: Optional[TaskID] = None
        self.console = get_console()
    
    def __enter__(self):
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=self.console
        )
        self.progress.start()
        self.task_id = self.progress.add_task(
            self.description, 
            total=self.total
        )
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.progress:
            self.progress.stop()
    
    def update(self, advance: int = 1, description: Optional[str] = None):
        """Обновить прогресс"""
        if self.progress and self.task_id is not None:
            self.progress.update(
                self.task_id, 
                advance=advance,
                description=description
            )


def ensure_directory(path: Union[str, Path]) -> Path:
    """Убедиться, что директория существует"""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_size_mb(file_path: Union[str, Path]) -> float:
    """Получить размер файла в мегабайтах"""
    return Path(file_path).stat().st_size / (1024 * 1024)


def is_media_file(file_path: Union[str, Path]) -> bool:
    """Проверить, является ли файл медиафайлом"""
    media_extensions = {
        '.mp4', '.mkv', '.mov', '.avi', '.wmv', '.flv', '.webm',
        '.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a'
    }
    return Path(file_path).suffix.lower() in media_extensions


def validate_ffmpeg() -> bool:
    """Проверить наличие ffmpeg в системе"""
    import shutil
    return shutil.which("ffmpeg") is not None


def get_system_info() -> Dict[str, Any]:
    """Получить информацию о системе"""
    import platform
    
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "architecture": platform.architecture()[0],
        "ffmpeg_available": validate_ffmpeg(),
        **get_device_info()
    }
