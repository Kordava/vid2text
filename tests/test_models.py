"""
Тесты для моделей Pydantic
"""

import pytest
from pathlib import Path
from vid2text.models import Config, Segment, SRTSegment, Result, ProcessingStats


class TestConfig:
    """Тесты для конфигурации"""
    
    @pytest.mark.unit
    def test_config_creation(self):
        """Тест создания конфигурации"""
        config = Config(input_path="test.mp4")
        assert config.input_path == "test.mp4"
        assert config.language == "auto"
        assert config.model.value == "large"  # Изменили default на large
        assert config.recursive is False
        assert config.overwrite is True  # Изменили default на True
        assert config.concurrency == 1
    
    @pytest.mark.unit
    def test_config_validation(self):
        """Тест валидации конфигурации"""
        # Валидная конфигурация
        config = Config(
            input_path="test.mp4",
            language="ru",
            concurrency=4
        )
        assert config.language == "ru"
        assert config.concurrency == 4
        
        # Невалидная конфигурация
        with pytest.raises(ValueError):
            Config(input_path="test.mp4", concurrency=0)
        
        with pytest.raises(ValueError):
            Config(input_path="test.mp4", concurrency=20)
        
        with pytest.raises(ValueError):
            Config(input_path="test.mp4", language="invalid_lang")


class TestSegment:
    """Тесты для сегментов"""
    
    @pytest.mark.unit
    def test_segment_creation(self):
        """Тест создания сегмента"""
        segment = Segment(start=0.0, end=5.0, text="Привет мир")
        assert segment.start == 0.0
        assert segment.end == 5.0
        assert segment.text == "Привет мир"
        assert segment.language is None
    
    @pytest.mark.unit
    def test_segment_validation(self):
        """Тест валидации сегмента"""
        # Валидный сегмент
        segment = Segment(start=0.0, end=5.0)
        assert segment.start == 0.0
        assert segment.end == 5.0
        
        # Невалидный сегмент (конец раньше начала)
        with pytest.raises(ValueError):
            Segment(start=5.0, end=0.0)


class TestSRTSegment:
    """Тесты для SRT сегментов"""
    
    def test_srt_segment_creation(self):
        """Тест создания SRT сегмента"""
        srt = SRTSegment(
            index=1,
            start_time="00:00:00,000",
            end_time="00:00:05,000",
            text="Привет мир"
        )
        assert srt.index == 1
        assert srt.start_time == "00:00:00,000"
        assert srt.end_time == "00:00:05,000"
        assert srt.text == "Привет мир"


class TestResult:
    """Тесты для результатов"""
    
    def test_success_result(self):
        """Тест успешного результата"""
        result = Result.success_result(
            Path("test.mp4"),
            Path("test.txt"),
            processing_time=10.0,
            language_detected="ru"
        )
        assert result.success is True
        assert result.input_path == Path("test.mp4")
        assert result.output_txt_path == Path("test.txt")
        assert result.processing_time == 10.0
        assert result.language_detected == "ru"
        assert result.error_message is None
    
    def test_error_result(self):
        """Тест результата с ошибкой"""
        result = Result.error_result(
            Path("test.mp4"),
            "Ошибка обработки",
            processing_time=5.0
        )
        assert result.success is False
        assert result.input_path == Path("test.mp4")
        assert result.error_message == "Ошибка обработки"
        assert result.processing_time == 5.0
        assert result.output_txt_path is None
    
    def test_skipped_result(self):
        """Тест пропущенного результата"""
        result = Result.skipped_result(Path("test.mp4"))
        assert result.success is True
        assert result.input_path == Path("test.mp4")
        assert "пропущен" in result.error_message


class TestProcessingStats:
    """Тесты для статистики обработки"""
    
    def test_stats_creation(self):
        """Тест создания статистики"""
        stats = ProcessingStats(
            total_files=10,
            processed=8,
            skipped=1,
            errors=1,
            total_time=100.0
        )
        assert stats.total_files == 10
        assert stats.processed == 8
        assert stats.skipped == 1
        assert stats.errors == 1
        assert stats.total_time == 100.0
        assert stats.success_rate == 90.0  # (8+1)/10 * 100
    
    def test_empty_stats(self):
        """Тест пустой статистики"""
        stats = ProcessingStats()
        assert stats.total_files == 0
        assert stats.processed == 0
        assert stats.skipped == 0
        assert stats.errors == 0
        assert stats.success_rate == 0.0
