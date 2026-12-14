"""Тесты для модуля asr.py"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Мокаем все внешние зависимости перед импортом
with patch('torch.cuda.is_available', return_value=False):
    with patch('faster_whisper.WhisperModel'):
        with patch('vid2text.utils.detect_optimal_device', return_value='cpu'):
            with patch('vid2text.utils.detect_optimal_dtype', return_value='float32'):
                from vid2text.asr import ASRProcessor, transcribe_audio_file
                from vid2text.models import Config, DeviceType, DataType, WhisperModel


class TestASRProcessor:
    """Тесты для ASRProcessor"""
    
    def test_init(self):
        """Инициализация"""
        config = Config(input_path="test.mp4")
        processor = ASRProcessor(config)
        
        assert processor.config == config
        assert processor.model is not None
    
    @patch('vid2text.asr.ASRProcessor._load_model')
    def test_transcribe_audio_success(self, mock_load_model):
        """Transcribe with the detected language and no preset topic prompt."""
        mock_load_model.return_value = None
        
        config = Config(input_path="test.mp4")
        processor = ASRProcessor(config)
        
        mock_model = MagicMock()
        mock_segments = [
            MagicMock(start=0.0, end=2.0, text="Привет мир"),
            MagicMock(start=2.0, end=4.0, text="Как дела?")
        ]
        mock_info = MagicMock()
        mock_info.language = "ru"
        mock_model.transcribe.return_value = (mock_segments, mock_info)
        processor.model = mock_model
        
        result = processor.transcribe_audio(Path("test.wav"))
        
        assert result is not None
        segments, language = result
        assert len(segments) == 2
        assert segments[0].text == "Привет мир"
        assert segments[1].text == "Как дела?"
        assert mock_model.transcribe.call_args.kwargs.get("initial_prompt") is None
    
    @patch('vid2text.asr.ASRProcessor._load_model')
    def test_transcribe_audio_failure(self, mock_load_model):
        """Ошибка транскрипции аудио"""
        mock_load_model.return_value = None
        
        config = Config(input_path="test.mp4")
        processor = ASRProcessor(config)
        
        processor.transcribe_audio = MagicMock(side_effect=Exception("Transcription error"))
        
        with pytest.raises(Exception, match="Transcription error"):
            processor.transcribe_audio(Path("test.wav"))
    
    @patch('vid2text.asr.ASRProcessor._load_model')
    def test_transcribe_audio_empty_result(self, mock_load_model):
        """Пустой результат транскрипции"""
        mock_load_model.return_value = None
        
        config = Config(input_path="test.mp4")
        processor = ASRProcessor(config)
        
        mock_model = MagicMock()
        mock_segments = []
        mock_info = MagicMock()
        mock_info.language = "unknown"
        mock_model.transcribe.return_value = (mock_segments, mock_info)
        processor.model = mock_model
        
        result = processor.transcribe_audio(Path("test.wav"))
        
        assert result is not None
        segments, language = result
        assert len(segments) == 0
        assert language in ["unknown", "en"]


class TestASRFunctions:
    """Тесты для функций ASR"""

    @pytest.fixture(autouse=True)
    def isolate_processor_cache(self, monkeypatch):
        """Give each mocked processor test its own cache."""
        monkeypatch.setattr("vid2text.asr._asr_processors", {})
    
    @patch('vid2text.asr.ASRProcessor')
    def test_transcribe_audio_file_function(self, mock_processor_class):
        """Функция transcribe_audio_file"""
        mock_processor = MagicMock()
        mock_processor_class.return_value = mock_processor
        
        mock_segments = [MagicMock(start=0.0, end=2.0, text="Тест")]
        mock_processor.transcribe_audio.return_value = (mock_segments, "ru")
        
        result = transcribe_audio_file(Path("test.wav"), Config(input_path="test.mp4"))
        
        assert result is not None
        segments, language = result
        assert len(segments) == 1
        assert segments[0].text == "Тест"
    
    @patch('vid2text.asr.ASRProcessor')
    def test_transcribe_audio_file_propagates_missing_audio(self, mock_processor_class):
        """Propagate a missing audio error from the processor."""
        mock_processor = MagicMock()
        mock_processor_class.return_value = mock_processor
        mock_processor.transcribe_audio.side_effect = FileNotFoundError("File not found")
        
        with pytest.raises(FileNotFoundError):
            transcribe_audio_file(Path("nonexistent.wav"), Config(input_path="test.mp4"))
