"""
Модуль для сбора файлов из путей/URL, фильтрации и рекурсии
"""

import os
import re
import requests
from pathlib import Path
from typing import List, Union, Optional, Generator
from urllib.parse import urlparse

from .models import Config, Task
from .utils import get_logger, temp_file, is_media_file, ensure_directory


class FileDiscovery:
    """Класс для обнаружения и сбора файлов для обработки"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger()
    
    def discover_files(self) -> List[Task]:
        """Основной метод для обнаружения файлов"""
        input_path = self.config.input_path
        
        if isinstance(input_path, str):
            # Проверяем, является ли это URL
            if self._is_url(input_path):
                return self._handle_url(input_path)
            else:
                input_path = Path(input_path)
        
        if input_path.is_file():
            return self._handle_single_file(input_path)
        elif input_path.is_dir():
            return self._handle_directory(input_path)
        else:
            raise ValueError(f"Путь не существует: {input_path}")
    
    def _is_url(self, path: str) -> bool:
        """Проверить, является ли строка URL"""
        try:
            result = urlparse(path)
            return all([result.scheme, result.netloc])
        except Exception:
            return False
    
    def _handle_url(self, url: str) -> List[Task]:
        """Обработать URL - скачать и создать задачу"""
        self.logger.info(f"Скачивание файла из URL: {url}")
        
        try:
            # Скачиваем файл во временную директорию
            with temp_file(suffix=".media", delete=False) as temp_path:
                self._download_file(url, temp_path)
                
                # Создаем задачу для скачанного файла
                return self._create_task_for_file(temp_path)
                
        except Exception as e:
            self.logger.error(f"Ошибка при скачивании URL {url}: {e}")
            raise
    
    def _download_file(self, url: str, output_path: Path):
        """Скачать файл по URL"""
        try:
            self.logger.info(f"Скачиваю: {url}")
            
            with requests.get(url, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                
                total = int(response.headers.get("content-length") or 0)
                chunk_size = 1024 * 1024  # 1 MB
                written = 0
                
                with open(output_path, "wb") as f:
                    for part in response.iter_content(chunk_size=chunk_size):
                        if part:
                            f.write(part)
                            written += len(part)
                
                self.logger.debug(f"Загружено {written} байт (ожидалось {total} байт)")
            
        except requests.RequestException as e:
            raise RuntimeError(f"Ошибка загрузки {url}: {e}") from e
    
    def _is_media_content_type(self, content_type: str) -> bool:
        """Проверить, является ли Content-Type медиафайлом"""
        media_types = {
            'video/', 'audio/', 'application/octet-stream'
        }
        return any(content_type.startswith(media_type) for media_type in media_types)
    
    def _handle_single_file(self, file_path: Path) -> List[Task]:
        """Обработать одиночный файл"""
        if not is_media_file(file_path):
            self.logger.warning(f"Файл может не быть медиафайлом: {file_path}")
        
        return self._create_task_for_file(file_path)
    
    def _handle_directory(self, dir_path: Path) -> List[Task]:
        """Обработать директорию"""
        self.logger.info(f"Сканирование директории: {dir_path}")
        
        # Получаем паттерны фильтрации
        patterns = self._parse_patterns(self.config.pattern)
        
        # Собираем файлы
        files = self._collect_files(dir_path, patterns, self.config.recursive)
        
        self.logger.info(f"Найдено {len(files)} файлов для обработки")
        
        # Создаем задачи
        tasks = []
        for file_path in files:
            tasks.extend(self._create_task_for_file(file_path))
        
        return tasks
    
    def _parse_patterns(self, pattern_str: str) -> List[str]:
        """Парсить паттерны из строки"""
        patterns = [p.strip() for p in pattern_str.split(',')]
        return [p for p in patterns if p]
    
    def _collect_files(self, dir_path: Path, patterns: List[str], 
                      recursive: bool) -> List[Path]:
        """Собрать файлы по паттернам"""
        files = []
        
        if recursive:
            # Рекурсивный поиск
            for pattern in patterns:
                files.extend(dir_path.rglob(pattern))
        else:
            # Поиск только в текущей директории
            for pattern in patterns:
                files.extend(dir_path.glob(pattern))
        
        # Фильтруем только файлы (не директории)
        files = [f for f in files if f.is_file()]
        
        # Сортируем для предсказуемости
        files.sort()
        
        return files
    
    def _create_task_for_file(self, file_path: Path) -> List[Task]:
        """Создать задачу для файла"""
        # Определяем выходные пути
        output_txt_path = self._get_output_txt_path(file_path)
        output_srt_path = None
        
        if self.config.timestamps:
            output_srt_path = self._get_output_srt_path(file_path)
        
        # Проверяем, нужно ли перезаписывать
        if not self.config.overwrite and output_txt_path.exists():
            self.logger.info(f"Файл уже существует, пропускаем: {output_txt_path}")
            return []
        
        # Создаем задачу
        task = Task(
            input_path=file_path,
            output_txt_path=output_txt_path,
            output_srt_path=output_srt_path,
            config=self.config
        )
        
        return [task]
    
    def _get_output_txt_path(self, input_path: Path) -> Path:
        """Получить путь к выходному TXT файлу"""
        # Нормализуем имя файла - убираем завершающие точки
        base_name = input_path.stem.rstrip(".")
        
        if self.config.out_dir:
            # Используем указанную директорию
            output_dir = ensure_directory(self.config.out_dir)
            return output_dir / f"{base_name}.txt"
        else:
            # Используем директорию входного файла
            return input_path.parent / f"{base_name}.txt"
    
    def _get_output_srt_path(self, input_path: Path) -> Path:
        """Получить путь к выходному SRT файлу"""
        # Нормализуем имя файла - убираем завершающие точки
        base_name = input_path.stem.rstrip(".")
        
        if self.config.out_dir:
            # Используем указанную директорию
            output_dir = ensure_directory(self.config.out_dir)
            return output_dir / f"{base_name}.srt"
        else:
            # Используем директорию входного файла
            return input_path.parent / f"{base_name}.srt"


def discover_files(config: Config) -> List[Task]:
    """Основная функция для обнаружения файлов"""
    discovery = FileDiscovery(config)
    return discovery.discover_files()


def validate_input_path(input_path: Union[str, Path]) -> bool:
    """Валидировать входной путь"""
    if isinstance(input_path, str):
        # Проверяем URL
        if FileDiscovery(Config(input_path=input_path))._is_url(input_path):
            return True
        # Проверяем локальный путь
        return Path(input_path).exists()
    else:
        return input_path.exists()


def get_file_info(file_path: Path) -> dict:
    """Получить информацию о файле"""
    try:
        stat = file_path.stat()
        return {
            "size_mb": stat.st_size / (1024 * 1024),
            "modified": stat.st_mtime,
            "is_media": is_media_file(file_path),
            "extension": file_path.suffix.lower()
        }
    except Exception as e:
        return {"error": str(e)}


def estimate_processing_time(file_path: Path, model_size: str = "small") -> float:
    """Оценить время обработки файла"""
    # Базовые оценки для разных размеров моделей
    model_speeds = {
        "tiny": 0.1,    # 10x RT
        "base": 0.2,    # 5x RT  
        "small": 0.3,   # 3.3x RT
        "medium": 0.5,  # 2x RT
        "large": 1.0    # 1x RT
    }
    
    # Получаем размер файла
    try:
        file_size_mb = get_file_info(file_path)["size_mb"]
    except:
        file_size_mb = 100  # Предполагаем средний размер
    
    # Оценка времени (примерная)
    speed_factor = model_speeds.get(model_size, 0.3)
    estimated_minutes = file_size_mb * speed_factor / 10  # 10 МБ за минуту для small модели
    
    return max(estimated_minutes, 0.1)  # Минимум 6 секунд
