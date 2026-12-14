"""Тесты для модуля writers"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from vid2text.writers import (
    TextWriter, write_txt_file, write_srt_file, write_combined_files,
    validate_output_paths, get_file_stats, backup_existing_file
)
from vid2text.models import Segment, SRTSegment


class TestTextWriter:
    """Тесты для TextWriter"""
    
    def test_write_txt(self, tmp_path):
        """Запись TXT"""
        writer = TextWriter()
        paragraphs = ["Тестовый абзац"]
        
        temp_path = tmp_path / "test.txt"
        result = writer.write_txt(paragraphs, temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content
    
    def test_write_srt(self, tmp_path):
        """Запись SRT"""
        writer = TextWriter()
        segments = [
            SRTSegment(index=1, start_time="00:00:00,000", end_time="00:00:02,000", text="Тестовый сегмент")
        ]
        
        temp_path = tmp_path / "test.srt"
        result = writer.write_srt(segments, temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый сегмент" in content
        assert "00:00:00,000 --> 00:00:02,000" in content
    
    def test_write_combined(self, tmp_path):
        """Запись комбинированного файла"""
        writer = TextWriter()
        paragraphs = ["Тестовый абзац"]
        segments = [Segment(start=0.0, end=2.0, text="Тестовый абзац")]
        
        temp_path = tmp_path / "test.txt"
        result = writer.write_combined(paragraphs, segments, temp_path)
        
        assert result["txt_success"] is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content
    
    def test_prepare_txt_content(self):
        """Подготовка TXT контента"""
        writer = TextWriter()
        paragraphs = ["Первый абзац", "Второй абзац"]
        
        content = writer._prepare_txt_content(paragraphs)
        
        assert "Первый абзац" in content
        assert "Второй абзац" in content
    
    def test_prepare_srt_content(self):
        """Подготовка SRT контента"""
        writer = TextWriter()
        segments = [
            SRTSegment(index=1, start_time="00:00:00,000", end_time="00:00:02,000", text="Первый сегмент"),
            SRTSegment(index=2, start_time="00:00:02,000", end_time="00:00:04,000", text="Второй сегмент")
        ]
        
        content = writer._prepare_srt_content(segments)
        
        assert "1\n" in content
        assert "2\n" in content
        assert "00:00:00,000 --> 00:00:02,000" in content
        assert "00:00:02,000 --> 00:00:04,000" in content
        assert "Первый сегмент" in content
        assert "Второй сегмент" in content


class TestWriterFunctions:
    """Тесты для функций writers"""
    
    def test_write_txt_file(self, tmp_path):
        """Функция write_txt_file"""
        paragraphs = ["Тестовый абзац"]
        temp_path = tmp_path / "test.txt"
        result = write_txt_file(paragraphs, temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content
    
    def test_write_srt_file(self, tmp_path):
        """Функция write_srt_file"""
        segments = [
            SRTSegment(index=1, start_time="00:00:00,000", end_time="00:00:02,000", text="Тестовый сегмент")
        ]
        
        temp_path = tmp_path / "test.srt"
        result = write_srt_file(segments, temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый сегмент" in content
        assert "00:00:00,000 --> 00:00:02,000" in content
    
    def test_write_combined_files(self, tmp_path):
        """Функция write_combined_files"""
        paragraphs = ["Тестовый абзац"]
        segments = [Segment(start=0.0, end=2.0, text="Тестовый абзац")]
        
        temp_path = tmp_path / "test.txt"
        result = write_combined_files(paragraphs, segments, temp_path)
        
        assert result["txt_success"] is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content


class TestValidation:
    """Тесты для валидации"""
    
    def test_validate_output_paths(self):
        """Валидация выходных путей"""
        result = validate_output_paths(Path("test.txt"), Path("test.srt"))
        assert result["txt_valid"] is True
        assert result["srt_valid"] is True
        
        result = validate_output_paths(Path("test.txt"), None)
        assert result["txt_valid"] is True
        assert result["srt_valid"] is True
        
        result = validate_output_paths(Path("test.mp4"), Path("test.srt"))
        assert result["txt_valid"] is False
        assert result["srt_valid"] is True
    
    def test_validate_invalid_extensions(self):
        """Валидация невалидных расширений"""
        result = validate_output_paths(Path("test.mp3"), Path("test.srt"))
        assert result["txt_valid"] is False
        assert result["srt_valid"] is True
        
        result = validate_output_paths(Path("test.txt"), Path("test.mp3"))
        assert result["txt_valid"] is True
        assert result["srt_valid"] is False


class TestFileStats:
    """Тесты для статистики файлов"""
    
    def test_get_file_stats(self, tmp_path):
        """Получение статистики файла"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Это тестовый файл\nс несколькими строками", encoding='utf-8')
        
        stats = get_file_stats(test_file)
        
        assert stats["exists"] is True
        assert stats["size_bytes"] > 0
        assert stats["line_count"] == 2
        assert stats["char_count"] > 0
        assert stats["word_count"] > 0
    
    def test_get_file_stats_nonexistent(self, tmp_path):
        """Статистика несуществующего файла"""
        nonexistent_file = tmp_path / "nonexistent.txt"
        
        stats = get_file_stats(nonexistent_file)
        
        assert stats["exists"] is False


class TestBackup:
    """Тесты для резервного копирования"""
    
    def test_backup_existing_file(self, tmp_path):
        """Создание резервной копии"""
        test_file = tmp_path / "test.txt"
        test_file.write_text("Оригинальный контент")
        
        result = backup_existing_file(test_file)
        
        assert result is True
        assert not test_file.exists()
        backup_file = tmp_path / "test.txt.bak"
        assert backup_file.exists()
        assert backup_file.read_text() == "Оригинальный контент"
    
    def test_backup_nonexistent_file(self, tmp_path):
        """Резервное копирование несуществующего файла"""
        nonexistent_file = tmp_path / "nonexistent.txt"
        
        result = backup_existing_file(nonexistent_file)
        
        assert result is True


class TestTextWriterMethods:
    """Тесты для методов TextWriter"""
    
    def test_prepare_txt_content_with_timestamps(self):
        """Подготовка TXT контента с таймингами"""
        writer = TextWriter()
        paragraphs = ["Первый абзац", "Второй абзац"]
        segments = [
            Segment(start=0.0, end=2.0, text="Первый абзац"),
            Segment(start=2.0, end=4.0, text="Второй абзац")
        ]
        
        content = writer._prepare_txt_content_with_timestamps(paragraphs, segments)
        
        assert "Первый абзац" in content
        assert "Второй абзац" in content
        assert len(content) > 0
    
    def test_prepare_srt_content(self):
        """Подготовка SRT контента"""
        writer = TextWriter()
        segments = [
            SRTSegment(index=1, start_time="00:00:00,000", end_time="00:00:02,000", text="Первый сегмент"),
            SRTSegment(index=2, start_time="00:00:02,000", end_time="00:00:04,000", text="Второй сегмент")
        ]
        
        content = writer._prepare_srt_content(segments)
        
        assert "1\n" in content
        assert "2\n" in content
        assert "00:00:00,000 --> 00:00:02,000" in content
        assert "00:00:02,000 --> 00:00:04,000" in content
        assert "Первый сегмент" in content
        assert "Второй сегмент" in content
    
    def test_write_txt_with_timestamps(self, tmp_path):
        """Запись TXT с таймингами"""
        writer = TextWriter()
        paragraphs = ["Тестовый абзац"]
        segments = [Segment(start=0.0, end=2.0, text="Тестовый абзац")]
        
        temp_path = tmp_path / "test.txt"
        result = writer.write_txt(
            paragraphs, temp_path, segments=segments, include_timestamps=True
        )
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content
        assert len(content) > 0
    
    def test_write_srt_with_empty_segments(self, tmp_path):
        """Запись SRT с пустыми сегментами"""
        writer = TextWriter()
        temp_path = tmp_path / "test.srt"
        result = writer.write_srt([], temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert content.strip() == ""
    
    def test_write_combined_with_timestamps(self, tmp_path):
        """Запись комбинированного файла с таймингами"""
        writer = TextWriter()
        paragraphs = ["Тестовый абзац"]
        segments = [Segment(start=0.0, end=2.0, text="Тестовый абзац")]
        
        temp_path = tmp_path / "test.txt"
        result = writer.write_combined(
            paragraphs, segments, temp_path, include_timestamps=True
        )
        
        assert result["txt_success"] is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content


class TestWriterUtilityFunctions:
    """Тесты для утилитарных функций writers"""
    
    def test_write_txt_file_function(self, tmp_path):
        """Функция write_txt_file"""
        paragraphs = ["Тестовый абзац"]
        temp_path = tmp_path / "test.txt"
        result = write_txt_file(paragraphs, temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content
    
    def test_write_srt_file_function(self, tmp_path):
        """Функция write_srt_file"""
        segments = [
            SRTSegment(index=1, start_time="00:00:00,000", end_time="00:00:02,000", text="Тестовый сегмент")
        ]
        
        temp_path = tmp_path / "test.srt"
        result = write_srt_file(segments, temp_path)
        
        assert result is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый сегмент" in content
        assert "00:00:00,000 --> 00:00:02,000" in content
    
    def test_write_combined_files_function(self, tmp_path):
        """Функция write_combined_files"""
        paragraphs = ["Тестовый абзац"]
        segments = [Segment(start=0.0, end=2.0, text="Тестовый абзац")]
        
        temp_path = tmp_path / "test.txt"
        result = write_combined_files(paragraphs, segments, temp_path)
        
        assert result["txt_success"] is True
        assert temp_path.exists()
        
        content = temp_path.read_text(encoding='utf-8')
        assert "Тестовый абзац" in content
    
    def test_validate_output_paths(self):
        """Валидация выходных путей"""
        result = validate_output_paths(Path("test.txt"), Path("test.srt"))
        assert result["txt_valid"] is True
        assert result["srt_valid"] is True
        
        result = validate_output_paths(Path("test.txt"), None)
        assert result["txt_valid"] is True
        assert result["srt_valid"] is True
        
        result = validate_output_paths(Path("test.mp4"), Path("test.srt"))
        assert result["txt_valid"] is False
        assert result["srt_valid"] is True
    
    def test_validate_invalid_extensions(self):
        """Валидация невалидных расширений"""
        result = validate_output_paths(Path("test.mp3"), Path("test.srt"))
        assert result["txt_valid"] is False
        assert result["srt_valid"] is True
        
        result = validate_output_paths(Path("test.txt"), Path("test.mp3"))
        assert result["txt_valid"] is True
        assert result["srt_valid"] is False
