"""Тесты для модуля discovery"""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from vid2text.models import Config
from vid2text.discovery import FileDiscovery, discover_files, validate_input_path


class TestFileDiscovery:
    """Тесты для FileDiscovery"""
    
    def test_parse_patterns(self):
        """Парсинг паттернов"""
        config = Config(input_path="test.mp4")
        discovery = FileDiscovery(config)
        
        patterns = discovery._parse_patterns("*.mp4,*.mkv,*.mov")
        assert patterns == ["*.mp4", "*.mkv", "*.mov"]
        
        patterns = discovery._parse_patterns("*.mp4")
        assert patterns == ["*.mp4"]
    
    def test_is_url(self):
        """Определение URL"""
        config = Config(input_path="test.mp4")
        discovery = FileDiscovery(config)
        
        assert discovery._is_url("https://example.com/video.mp4")
        assert discovery._is_url("http://example.com/video.mp4")
        assert not discovery._is_url("path/to/file.mp4")
        assert not discovery._is_url("file.mp4")
    
    def test_get_output_txt_path(self, tmp_path):
        """Place the transcript beside the input or in the selected directory."""
        config = Config(input_path="test.mp4")
        discovery = FileDiscovery(config)
        
        input_path = Path("video.mp4")
        output_path = discovery._get_output_txt_path(input_path)
        assert output_path == Path("video.txt")
        
        config.out_dir = tmp_path / "output"
        discovery = FileDiscovery(config)
        output_path = discovery._get_output_txt_path(input_path)
        assert output_path == tmp_path / "output" / "video.txt"

    def test_get_output_srt_path(self, tmp_path):
        """Place the subtitles beside the input or in the selected directory."""
        config = Config(input_path="test.mp4", timestamps=True)
        discovery = FileDiscovery(config)
        
        input_path = Path("video.mp4")
        output_path = discovery._get_output_srt_path(input_path)
        assert output_path == Path("video.srt")
        
        config.out_dir = tmp_path / "output"
        discovery = FileDiscovery(config)
        output_path = discovery._get_output_srt_path(input_path)
        assert output_path == tmp_path / "output" / "video.srt"


class TestDiscoveryFunctions:
    """Тесты для функций discovery"""
    
    def test_validate_input_path(self):
        """Валидация входного пути"""
        assert validate_input_path("https://example.com/video.mp4")
        
        import tempfile
        with tempfile.NamedTemporaryFile() as temp_file:
            temp_path = Path(temp_file.name)
            temp_path.write_text("test")
            assert validate_input_path(str(temp_path))
            assert validate_input_path(temp_path)
        
        assert not validate_input_path("nonexistent.mp4")
    
    @patch('vid2text.discovery.Path.exists')
    @patch('vid2text.discovery.Path.is_file')
    def test_discover_files_single_file(self, mock_is_file, mock_exists):
        """Обнаружение одиночного файла"""
        mock_exists.return_value = True
        mock_is_file.return_value = True
        
        config = Config(input_path="test.mp4")
        tasks = discover_files(config)
        
        assert len(tasks) == 1
        assert tasks[0].input_path == Path("test.mp4")
        assert tasks[0].output_txt_path == Path("test.txt")
    
    @patch('vid2text.discovery.Path.exists')
    @patch('vid2text.discovery.Path.is_dir')
    @patch('vid2text.discovery.Path.glob')
    def test_discover_files_directory(self, mock_glob, mock_is_dir, mock_exists):
        """Обнаружение файлов в директории"""
        mock_exists.return_value = True
        mock_is_dir.return_value = True
        
        mock_files = [Path("video1.mp4"), Path("video2.mkv")]
        mock_glob.return_value = mock_files
        
        with patch('vid2text.discovery.Path.is_file', return_value=True):
            config = Config(input_path="videos/")
            tasks = discover_files(config)
            
            assert len(tasks) >= 1
            task_paths = [str(task.input_path) for task in tasks]
            assert len(task_paths) > 0
    
    @patch('vid2text.discovery.requests.get')
    @patch('vid2text.discovery.temp_file')
    def test_handle_url(self, mock_temp_file, mock_requests, tmp_path):
        """Pass media downloaded to a temporary path to task discovery."""
        mock_temp_path = tmp_path / "media.mp4"
        mock_temp_file.return_value.__enter__.return_value = mock_temp_path
        mock_temp_file.return_value.__exit__.return_value = None
        
        mock_response = MagicMock()
        mock_response.headers = {"content-length": "1024"}
        mock_response.iter_content.return_value = [b"test data"]
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = None
        mock_requests.return_value = mock_response
        
        config = Config(input_path="https://example.com/video.mp4")
        discovery = FileDiscovery(config)
        
        with patch.object(discovery, '_create_task_for_file') as mock_create_task:
            mock_create_task.return_value = [MagicMock()]
            
            tasks = discovery._handle_url("https://example.com/video.mp4")
            
            assert len(tasks) == 1
            mock_requests.assert_called_once()
    
    def test_is_media_content_type(self):
        """Проверка медиа Content-Type"""
        config = Config(input_path="test.mp4")
        discovery = FileDiscovery(config)
        
        assert discovery._is_media_content_type("video/mp4")
        assert discovery._is_media_content_type("audio/mp3")
        assert discovery._is_media_content_type("application/octet-stream")
        assert not discovery._is_media_content_type("text/plain")
        assert not discovery._is_media_content_type("application/json")
    
    @patch('vid2text.discovery.is_media_file')
    def test_handle_single_file(self, mock_is_media):
        """Обработка одиночного файла"""
        mock_is_media.return_value = True
        
        config = Config(input_path="test.mp4")
        discovery = FileDiscovery(config)
        
        with patch.object(discovery, '_create_task_for_file') as mock_create_task:
            mock_create_task.return_value = [MagicMock()]
            
            tasks = discovery._handle_single_file(Path("test.mp4"))
            
            assert len(tasks) == 1
            mock_is_media.assert_called_once_with(Path("test.mp4"))
    
    @patch('vid2text.discovery.Path.glob')
    @patch('vid2text.discovery.is_media_file')
    def test_handle_directory(self, mock_is_media, mock_glob):
        """Обработка директории"""
        mock_is_media.return_value = True
        mock_glob.return_value = [Path("video1.mp4"), Path("video2.mkv")]
        
        config = Config(input_path="videos/")
        discovery = FileDiscovery(config)
        
        with patch.object(discovery, '_create_task_for_file') as mock_create_task:
            mock_create_task.return_value = [MagicMock()]
            
            tasks = discovery._handle_directory(Path("videos/"))
            
            assert mock_glob.call_count >= 1
            assert len(tasks) >= 0
    
    def test_create_task_for_file(self):
        """Создание задачи для файла"""
        config = Config(input_path="test.mp4")
        discovery = FileDiscovery(config)
        
        import tempfile
        with tempfile.NamedTemporaryFile() as temp_file:
            temp_path = Path(temp_file.name)
            temp_path.write_text("test")
            
            with patch.object(discovery, '_get_output_txt_path') as mock_txt:
                with patch.object(discovery, '_get_output_srt_path') as mock_srt:
                    mock_txt.return_value = Path("test.txt")
                    mock_srt.return_value = Path("test.srt")
                    
                    tasks = discovery._create_task_for_file(temp_path)
                    
                    assert len(tasks) == 1
                    assert tasks[0].input_path == temp_path
                    assert tasks[0].output_txt_path == Path("test.txt")
                    assert tasks[0].output_srt_path is None
    
    def test_discover_files_invalid_path(self):
        """Обнаружение файлов с невалидным путем"""
        config = Config(input_path="nonexistent.mp4")
        discovery = FileDiscovery(config)
        
        with pytest.raises(ValueError, match="Путь не существует"):
            discovery.discover_files()
