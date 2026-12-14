"""
Тесты для утилит
"""

import pytest
import tempfile
from pathlib import Path
from vid2text.utils import (
    Timer, temp_file, temp_dir, calculate_file_hash,
    format_duration, format_speed, get_device_info,
    detect_optimal_device, detect_optimal_dtype
)


class TestTimer:
    """Тесты для таймера"""
    
    def test_timer_context(self):
        """Тест контекстного менеджера таймера"""
        with Timer("test operation") as timer:
            import time
            time.sleep(0.1)
        
        assert timer.elapsed > 0.05
        assert timer.elapsed < 0.2
    
    def test_timer_properties(self):
        """Тест свойств таймера"""
        timer = Timer("test")
        assert timer.start_time is None
        assert timer.end_time is None
        assert timer.elapsed == 0.0


class TestTempFiles:
    """Тесты для временных файлов"""
    
    def test_temp_file_context(self):
        """Тест контекстного менеджера временного файла"""
        with temp_file(suffix=".txt") as temp_path:
            assert isinstance(temp_path, Path)
            assert temp_path.suffix == ".txt"
            # Файл создается автоматически в контексте
            assert temp_path.exists()
            
            # Создаем файл
            temp_path.write_text("test content")
            assert temp_path.exists()
            assert temp_path.read_text() == "test content"
        
        # Файл должен быть удален
        assert not temp_path.exists()
    
    def test_temp_dir_context(self):
        """Тест контекстного менеджера временной директории"""
        with temp_dir() as temp_path:
            assert isinstance(temp_path, Path)
            assert temp_path.is_dir()
            
            # Создаем файл в директории
            test_file = temp_path / "test.txt"
            test_file.write_text("test")
            assert test_file.exists()
        
        # Директория должна быть удалена
        assert not temp_path.exists()


class TestFileHash:
    """Тесты для хеширования файлов"""
    
    def test_calculate_file_hash(self):
        """Тест вычисления хеша файла"""
        with temp_file(suffix=".txt") as temp_path:
            temp_path.write_text("test content")
            
            # MD5 хеш
            md5_hash = calculate_file_hash(temp_path, "md5")
            assert len(md5_hash) == 32
            assert md5_hash.isalnum()
            
            # SHA256 хеш
            sha256_hash = calculate_file_hash(temp_path, "sha256")
            assert len(sha256_hash) == 64
            assert sha256_hash.isalnum()
    
    def test_hash_consistency(self):
        """Тест консистентности хеша"""
        with temp_file(suffix=".txt") as temp_path:
            temp_path.write_text("same content")
            
            hash1 = calculate_file_hash(temp_path, "md5")
            hash2 = calculate_file_hash(temp_path, "md5")
            assert hash1 == hash2


class TestFormatting:
    """Тесты для форматирования"""
    
    def test_format_duration(self):
        """Тест форматирования длительности"""
        assert format_duration(30) == "30.0с"
        assert format_duration(90) == "1.5м"
        assert format_duration(7200) == "2.0ч"
    
    def test_format_speed(self):
        """Тест форматирования скорости"""
        assert format_speed(2.0) == "2.0x RT"
        assert format_speed(0.5) == "2.0x быстрее"


class TestDeviceDetection:
    """Тесты для определения устройства"""
    
    def test_get_device_info(self):
        """Тест получения информации об устройстве"""
        info = get_device_info()
        assert "device" in info
        assert "cuda_available" in info
        assert "gpu_count" in info
        assert isinstance(info["device"], str)
        assert isinstance(info["cuda_available"], bool)
        assert isinstance(info["gpu_count"], int)
    
    def test_detect_optimal_device(self):
        """Тест определения оптимального устройства"""
        device = detect_optimal_device("auto")
        assert device in ["cpu", "cuda"]
        
        device = detect_optimal_device("cpu")
        assert device == "cpu"
    
    def test_detect_optimal_dtype(self):
        """Тест определения оптимального типа данных"""
        dtype = detect_optimal_dtype("cuda", "auto")
        assert dtype == "float16"
        
        dtype = detect_optimal_dtype("cpu", "auto")
        assert dtype == "float32"
        
        dtype = detect_optimal_dtype("cuda", "float32")
        assert dtype == "float32"
