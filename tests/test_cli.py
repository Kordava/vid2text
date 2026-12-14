"""Тесты для модуля cli.py"""

import pytest
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import tempfile
from typer.testing import CliRunner

# Мокаем все внешние зависимости перед импортом
with patch('vid2text.utils.validate_ffmpeg', return_value=True):
    with patch('torch.cuda.is_available', return_value=False):
        with patch('faster_whisper.WhisperModel'):
            with patch('vid2text.utils.detect_optimal_device', return_value='cpu'):
                with patch('vid2text.utils.detect_optimal_dtype', return_value='float32'):
                    import torch
                    from vid2text.cli import app, transcribe, info, probe, dry_run
                    from vid2text.models import Config, DeviceType, DataType, Segment, WhisperModel, VADMethod


def test_transcribe_reports_requested_srt_write_failure(tmp_path, monkeypatch):
    """Report a failed subtitle write and keep the completed plain transcript."""
    video = tmp_path / "sample.mp4"
    video.touch()
    audio = tmp_path / "extracted.wav"
    audio.touch()
    subtitles = video.with_suffix(".srt")
    subtitles.mkdir()
    monkeypatch.setattr("vid2text.cli.extract_audio_from_file", lambda *_: audio)
    monkeypatch.setattr(
        "vid2text.cli.transcribe_audio_file",
        lambda *_: ([Segment(start=0.25, end=1.5, text="Hello there.")], "en"),
    )

    response = CliRunner().invoke(app, ["transcribe", str(video), "--timestamps"])

    assert response.exit_code == 1
    assert "Could not write SRT output" in response.output
    assert video.with_suffix(".txt").read_text(encoding="utf-8") == "Hello there."
    assert subtitles.is_dir()
    assert not audio.exists()


def test_transcribe_releases_audio_if_asr_fails(tmp_path, monkeypatch):
    """Remove extracted audio and leave outputs absent when recognition fails."""
    video = tmp_path / "sample.mp4"
    video.touch()
    audio = tmp_path / "extracted.wav"
    audio.touch()
    recognize = MagicMock(side_effect=RuntimeError("Recognition failed"))
    monkeypatch.setattr("vid2text.cli.extract_audio_from_file", lambda *_: audio)
    monkeypatch.setattr("vid2text.cli.transcribe_audio_file", recognize)

    response = CliRunner().invoke(app, ["transcribe", str(video), "--timestamps"])

    assert response.exit_code == 1
    assert "Recognition failed" in response.output
    assert not audio.exists()
    assert not video.with_suffix(".txt").exists()
    assert not video.with_suffix(".srt").exists()


class TestCLICommands:
    """Тесты для CLI команд"""
    
    @patch('vid2text.cli.discover_files')
    @patch('vid2text.cli.process_files')
    @patch('sys.exit')
    def test_transcribe_command(self, mock_exit, mock_process_files, mock_discover_files):
        """Команда transcribe"""
        mock_tasks = [MagicMock()]
        mock_discover_files.return_value = mock_tasks
        
        mock_results = [MagicMock(success=True)]
        mock_process_files.return_value = mock_results
        
        transcribe(
            input_path="test.mp4",
            language="auto",
            model=WhisperModel.LARGE,
            recursive=False,
            pattern="*.mp4",
            out_dir=None,
            overwrite=True,
            concurrency=1,
            device=DeviceType.AUTO,
            dtype=DataType.AUTO,
            vad=VADMethod.NONE,
            segment_silence=0.5,
            quality="high",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            timestamps=False,
            verbose=False,
            quiet=False
        )
        
        mock_exit.assert_called_once_with(0)
    
    @patch('vid2text.cli.get_system_info')
    def test_info_command(self, mock_get_system_info):
        """Команда info"""
        mock_info = {
            "platform": "Linux",
            "python_version": "3.11.13",
            "architecture": "x86_64",
            "ffmpeg_available": True,
            "cuda_available": True,
            "cuda_version": "12.0",
            "gpu_count": 1,
            "gpu_names": ["NVIDIA GeForce RTX 3080"]
        }
        mock_get_system_info.return_value = mock_info
        
        result = info()
        
        assert result is None
        mock_get_system_info.assert_called_once()
    
    @patch('vid2text.audio.get_audio_info')
    @patch('vid2text.audio.get_media_duration')
    @patch('vid2text.discovery.validate_input_path')
    @patch('pathlib.Path.stat')
    @patch('sys.exit')
    def test_probe_command(self, mock_exit, mock_stat, mock_validate, mock_get_duration, mock_get_info):
        """Команда probe"""
        mock_validate.return_value = True
        mock_stat.return_value.st_size = 1024
        
        mock_info = {"codec": "aac", "sample_rate": 44100}
        mock_get_info.return_value = mock_info
        mock_get_duration.return_value = 120.5
        
        result = probe(input_path="test.mp4")
        
        assert result is None
        mock_get_info.assert_called_once()
        mock_get_duration.assert_called_once()
    
    def test_dry_run_command(self):
        """Команда dry-run"""
        # Простой тест что функция существует
        assert dry_run is not None
    
    @patch('vid2text.cli.discover_files')
    def test_transcribe_command_no_files(self, mock_discover_files):
        """Команда transcribe без файлов"""
        mock_discover_files.return_value = []
        
        result = transcribe(
            input_path="test.mp4",
            language="auto",
            model=WhisperModel.LARGE,
            recursive=False,
            pattern="*.mp4",
            out_dir=None,
            overwrite=True,
            concurrency=1,
            device=DeviceType.AUTO,
            dtype=DataType.AUTO,
            vad=VADMethod.NONE,
            segment_silence=0.5,
            quality="high",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            timestamps=False,
            verbose=False,
            quiet=False
        )
        
        assert result is None
    
    @patch('vid2text.cli.discover_files')
    @patch('vid2text.cli.process_files')
    @patch('sys.exit')
    def test_transcribe_command_with_errors(self, mock_exit, mock_process_files, mock_discover_files):
        """Команда transcribe с ошибками"""
        mock_tasks = [MagicMock()]
        mock_discover_files.return_value = mock_tasks
        
        from vid2text.models import Result
        mock_result = Result(
            input_path=Path("test.mp4"),
            output_txt_path=Path("test.txt"),
            output_srt_path=None,
            success=False,
            error_message="Ошибка обработки",
            processing_time=1.0
        )
        mock_process_files.return_value = [mock_result]
        
        transcribe(
            input_path="test.mp4",
            language="auto",
            model=WhisperModel.LARGE,
            recursive=False,
            pattern="*.mp4",
            out_dir=None,
            overwrite=True,
            concurrency=1,
            device=DeviceType.AUTO,
            dtype=DataType.AUTO,
            vad=VADMethod.NONE,
            segment_silence=0.5,
            quality="high",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            timestamps=False,
            verbose=False,
            quiet=False
        )
        
        mock_exit.assert_called_once_with(1)


class TestCLIFunctions:
    """Тесты для функций CLI"""
    
    def test_app_creation(self):
        """Создание приложения"""
        assert app is not None
        assert app.info.name == "vid2text"
        assert app.info.help == "Локальный скрипт для транскрипции видео в текст"
    
    def test_app_commands(self):
        """Команды приложения"""
        assert app is not None
        assert app.info.name == "vid2text"


class TestCLIUtilityFunctions:
    """Тесты для утилитарных функций CLI"""
    
    @patch('vid2text.cli.process_single_file')
    def test_process_files_sequential(self, mock_process_single):
        """Последовательная обработка файлов"""
        from vid2text.cli import process_files
        from vid2text.models import Task, Result
        
        mock_result = Result.success_result(Path("test.mp4"), "Текст")
        mock_process_single.return_value = mock_result
        
        config = Config(input_path="test.mp4", concurrency=1)
        
        with tempfile.NamedTemporaryFile() as temp_file:
            temp_path = Path(temp_file.name)
            temp_path.write_text("test")
            tasks = [Task(input_path=temp_path, output_txt_path=Path("test.txt"), config=config)]
            
            results = process_files(tasks, config)
            
            assert len(results) == 1
            assert results[0].success is True
            mock_process_single.assert_called_once()
    
    def test_cli_imports(self):
        """Импорты CLI"""
        from vid2text.cli import app, transcribe, info, probe, dry_run
        
        assert app is not None
        assert transcribe is not None
        assert info is not None
        assert probe is not None
        assert dry_run is not None
    
    @patch('vid2text.cli.get_system_info')
    def test_show_system_info(self, mock_get_info):
        """Отображение системной информации"""
        from vid2text.cli import show_system_info
        
        mock_info = {
            "platform": "Linux",
            "python_version": "3.11.13",
            "architecture": "x86_64",
            "ffmpeg_available": True,
            "cuda_available": True,
            "cuda_version": "12.0",
            "gpu_count": 1,
            "gpu_names": ["NVIDIA GeForce RTX 3080"]
        }
        mock_get_info.return_value = mock_info
        
        show_system_info()
        mock_get_info.assert_called_once()
    
    @patch('vid2text.cli.get_system_info')
    def test_show_system_info_with_errors(self, mock_get_info):
        """Отображение системной информации с ошибками"""
        from vid2text.cli import show_system_info
        
        mock_info = {
            "platform": "Linux",
            "python_version": "3.11.13",
            "architecture": "x86_64",
            "ffmpeg_available": False,
            "cuda_available": False,
            "cuda_version": "N/A",
            "gpu_count": 0,
            "gpu_names": []
        }
        mock_get_info.return_value = mock_info
        
        show_system_info()
        mock_get_info.assert_called_once()
    
    def test_app_info(self):
        """Информация о приложении"""
        from vid2text.cli import app
        
        assert app.info.name == "vid2text"
        assert "транскрипции" in app.info.help.lower()
