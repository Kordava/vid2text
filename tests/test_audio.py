"""Тесты для модуля audio.py"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile

# Мокаем все внешние зависимости перед импортом
with patch('vid2text.utils.validate_ffmpeg', return_value=True):
    with patch('vid2text.audio.subprocess.run'):
        from vid2text.audio import AudioExtractor, get_audio_info, get_media_duration
        from vid2text.models import Config


class TestAudioExtractor:
    """Тесты для AudioExtractor"""
    
    def test_init(self):
        """Инициализация"""
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        assert extractor.logger is not None
    
    @patch('vid2text.audio.subprocess.run')
    @patch('pathlib.Path.exists')
    @patch('pathlib.Path.stat')
    def test_extract_audio_success(self, mock_stat, mock_exists, mock_run):
        """Return a caller-owned audio file after successful extraction."""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "audio extracted"
        mock_run.return_value = mock_result
        
        mock_exists.return_value = True
        mock_stat.return_value.st_size = 1024
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        input_path = Path("test.mp4")
        
        result = extractor.extract_audio(input_path)
        try:
            assert isinstance(result, Path)
            mock_run.assert_called_once()
        finally:
            result.unlink(missing_ok=True)
    
    @patch('vid2text.audio.subprocess.run')
    def test_extract_audio_failure(self, mock_run):
        """Ошибка извлечения аудио"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "Error"
        mock_run.return_value = mock_result
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        input_path = Path("test.mp4")
        
        with pytest.raises(RuntimeError):
            extractor.extract_audio(input_path)
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_audio_info_success(self, mock_run):
        """Успешное получение информации об аудио"""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = '{"streams": [{"codec_name": "aac", "sample_rate": "44100", "channels": "2", "duration": "120.5", "bit_rate": "128000"}]}'
        mock_run.return_value = mock_result
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        info = extractor.get_audio_info(Path("test.mp4"))
        
        assert "codec" in info
        assert info["sample_rate"] == 44100
        assert info["channels"] == 2
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_audio_info_failure(self, mock_run):
        """Ошибка получения информации об аудио"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "Error"
        mock_run.return_value = mock_result
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        info = extractor.get_audio_info(Path("test.mp4"))
        
        assert info == {}
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_media_duration_success(self, mock_run):
        """Успешное получение длительности"""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "120.5"
        mock_run.return_value = mock_result
        
        duration = get_media_duration(Path("test.mp4"))
        
        assert duration == 120.5
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_media_duration_failure(self, mock_run):
        """Ошибка получения длительности"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "Error"
        mock_run.return_value = mock_result
        
        duration = get_media_duration(Path("test.mp4"))
        
        assert duration == 0.0


class TestAudioFunctions:
    """Тесты для функций audio"""
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_audio_info_invalid_path(self, mock_run):
        """Получение информации для невалидного пути"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "No such file"
        mock_run.return_value = mock_result
        
        info = get_audio_info(Path("nonexistent.mp4"))
        assert info == {}
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_media_duration_invalid_path(self, mock_run):
        """Получение длительности для невалидного пути"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "No such file"
        mock_run.return_value = mock_result
        
        duration = get_media_duration(Path("nonexistent.mp4"))
        assert duration == 0.0


class TestAudioExtractorMethods:
    """Тесты для методов AudioExtractor"""
    
    def test_build_ffmpeg_command(self):
        """Построение команды ffmpeg"""
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        cmd = extractor._build_ffmpeg_command(
            Path("input.mp4"), Path("output.wav"), 16000, 1, "wav"
        )
        
        assert "ffmpeg" in cmd
        assert "input.mp4" in cmd
        assert "output.wav" in cmd
        assert "-ar" in cmd
        assert "16000" in cmd
        assert "-ac" in cmd
        assert "1" in cmd
        assert "-f" in cmd
        assert "wav" in cmd
        assert "-acodec" in cmd
        assert "pcm_s16le" in cmd
    
    @patch('vid2text.audio.subprocess.run')
    def test_get_audio_info_method(self, mock_run):
        """Метод get_audio_info"""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = '{"streams": [{"codec_name": "aac", "sample_rate": "44100", "channels": "2", "duration": "120.5", "bit_rate": "128000"}]}'
        mock_run.return_value = mock_result
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        info = extractor.get_audio_info(Path("test.mp4"))
        
        assert info["codec"] == "aac"
        assert info["sample_rate"] == 44100
        assert info["channels"] == 2
        assert info["duration"] == 120.5
        assert info["bit_rate"] == 128000
    
    @patch('vid2text.audio.subprocess.run')
    def test_validate_audio_file(self, mock_run):
        """Валидация аудиофайла"""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "120.5"
        mock_run.return_value = mock_result
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        is_valid = extractor.validate_audio_file(Path("test.wav"))
        
        assert is_valid is True
        mock_run.assert_called_once()
    
    @patch('vid2text.audio.subprocess.run')
    def test_validate_audio_file_invalid(self, mock_run):
        """Валидация невалидного аудиофайла"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stdout = ""
        mock_run.return_value = mock_result
        
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        is_valid = extractor.validate_audio_file(Path("invalid.wav"))
        
        assert is_valid is False
    
    def test_normalize_audio(self):
        """Нормализация аудио"""
        config = Config(input_path="test.mp4")
        extractor = AudioExtractor(config)
        
        input_path = Path("test.wav")
        output_path = extractor.normalize_audio(input_path)
        
        assert output_path == input_path


class TestAudioUtilityFunctions:
    """Тесты для утилитарных функций audio"""
    
    def test_is_audio_file(self):
        """Проверка аудиофайла"""
        from vid2text.audio import is_audio_file
        
        assert is_audio_file(Path("test.mp3"))
        assert is_audio_file(Path("test.wav"))
        assert is_audio_file(Path("test.flac"))
        assert is_audio_file(Path("test.aac"))
        assert is_audio_file(Path("test.ogg"))
        assert is_audio_file(Path("test.m4a"))
        assert is_audio_file(Path("test.wma"))
        
        assert not is_audio_file(Path("test.mp4"))
        assert not is_audio_file(Path("test.txt"))
        assert not is_audio_file(Path("test.jpg"))
    
    @patch('vid2text.audio.subprocess.run')
    def test_convert_to_whisper_format(self, mock_run):
        """Конвертация в формат Whisper"""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "converted"
        mock_run.return_value = mock_result
        
        from vid2text.audio import convert_to_whisper_format
        
        input_path = Path("test.mp3")
        output_path = convert_to_whisper_format(input_path)
        
        assert isinstance(output_path, Path)
        mock_run.assert_called_once()
    
    @patch('vid2text.audio.subprocess.run')
    def test_convert_to_whisper_format_failure(self, mock_run):
        """Ошибка конвертации в формат Whisper"""
        mock_result = MagicMock()
        mock_result.returncode = 1
        mock_result.stderr = "Error"
        mock_run.return_value = mock_result
        
        from vid2text.audio import convert_to_whisper_format
        
        input_path = Path("test.mp3")
        
        with pytest.raises(RuntimeError, match="Ошибка конвертации"):
            convert_to_whisper_format(input_path)
    
    @patch('vid2text.audio.subprocess.run')
    def test_extract_audio_from_file(self, mock_run):
        """Expose the caller-owned audio path through the extraction helper."""
        mock_result = MagicMock()
        mock_result.returncode = 0
        mock_result.stdout = "extracted"
        mock_run.return_value = mock_result
        
        from vid2text.audio import extract_audio_from_file
        
        config = Config(input_path="test.mp4")
        
        with patch('pathlib.Path.exists', return_value=True):
            with patch('pathlib.Path.stat') as mock_stat:
                mock_stat.return_value.st_size = 1024
                
                result = extract_audio_from_file(Path("test.mp4"), config)
                try:
                    assert isinstance(result, Path)
                    mock_run.assert_called_once()
                finally:
                    result.unlink(missing_ok=True)
