"""Extract normalized audio and inspect media with FFmpeg tools."""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import numpy as np

from .utils import get_logger, temp_file, validate_ffmpeg, Timer
from .models import Config


class AudioExtractor:
    """Класс для извлечения аудио из медиафайлов"""
    
    def __init__(self, config: Config):
        self.config = config
        self.logger = get_logger()
        
        # Проверяем наличие ffmpeg
        if not validate_ffmpeg():
            raise RuntimeError("ffmpeg не найден в системе. Установите ffmpeg для работы с аудио.")
    
    def extract_audio(self, input_path: Path, 
                     sample_rate: int = 16000, 
                     channels: int = 1,
                     format: str = "wav") -> Path:
        """Extract audio to a temporary path that the caller owns on success."""
        with Timer(f"Extract audio from {input_path.name}"), temp_file(
            suffix=f".{format}", prefix="audio_"
        ) as temp_audio_path:
            command = self._build_ffmpeg_command(
                input_path, temp_audio_path, sample_rate, channels, format
            )
            self.logger.debug("FFmpeg command: %s", command)
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=300,
                    stdin=subprocess.DEVNULL,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("FFmpeg timed out while extracting audio") from exc

            if result.returncode != 0:
                raise RuntimeError(
                    f"Could not extract audio (FFmpeg exit {result.returncode}): "
                    f"{result.stderr.strip()}"
                )
            if not temp_audio_path.exists() or temp_audio_path.stat().st_size == 0:
                raise RuntimeError("FFmpeg produced no audio data")

            final_audio_path = temp_audio_path.with_name(f"final_{temp_audio_path.name}")
            return temp_audio_path.replace(final_audio_path)
    
    def _build_ffmpeg_command(self, input_path: Path, output_path: Path,
                            sample_rate: int, channels: int, format: str) -> list:
        """Build the FFmpeg command with encoding options before the output path."""
        cmd = [
            "ffmpeg",
            "-hide_banner", "-nostdin",
            "-loglevel", "error" if not self.config.verbose else "info",
            "-i", str(input_path),
            "-vn", "-ac", str(channels),
            "-ar", str(sample_rate),
            "-f", format,
            "-y",
        ]
        
        # Добавляем опции для лучшего качества
        if format == "wav":
            cmd.extend(["-acodec", "pcm_s16le"])  # 16-bit PCM для WAV
        
        return [*cmd, str(output_path)]
    
    def get_audio_info(self, input_path: Path) -> Dict[str, Any]:
        """Получить информацию об аудиодорожке"""
        try:
            cmd = [
                "ffprobe",
                "-v", "quiet",
                "-print_format", "json",
                "-show_streams",
                "-select_streams", "a:0",  # Первая аудиодорожка
                str(input_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30, stdin=subprocess.DEVNULL)
            
            if result.returncode != 0:
                self.logger.warning(f"Не удалось получить информацию об аудио: {result.stderr}")
                return {}
            
            import json
            data = json.loads(result.stdout)
            
            if "streams" in data and data["streams"]:
                stream = data["streams"][0]
                return {
                    "sample_rate": int(stream.get("sample_rate", 0)),
                    "channels": int(stream.get("channels", 0)),
                    "duration": float(stream.get("duration", 0)),
                    "codec": stream.get("codec_name", "unknown"),
                    "bit_rate": int(stream.get("bit_rate", 0))
                }
            
            return {}
            
        except Exception as e:
            self.logger.warning(f"Ошибка при получении информации об аудио: {e}")
            return {}
    
    def validate_audio_file(self, audio_path: Path) -> bool:
        """Проверить валидность аудиофайла"""
        try:
            cmd = [
                "ffprobe",
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=duration",
                "-of", "csv=p=0",
                str(audio_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=10, stdin=subprocess.DEVNULL)
            
            if result.returncode != 0:
                return False
            
            # Проверяем, что есть длительность
            duration = result.stdout.strip()
            return duration and float(duration) > 0
            
        except Exception:
            return False
    
    def normalize_audio(self, audio_path: Path) -> Path:
        """Нормализовать аудио (опционально)"""
        # Пока что просто возвращаем исходный файл
        # В будущем можно добавить нормализацию громкости
        return audio_path


def extract_audio_from_file(input_path: Path, config: Config) -> Path:
    """Основная функция для извлечения аудио"""
    extractor = AudioExtractor(config)
    return extractor.extract_audio(input_path)


def get_media_duration(input_path: Path) -> float:
    """Получить длительность медиафайла в секундах"""
    try:
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            str(input_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30, stdin=subprocess.DEVNULL)
        
        if result.returncode == 0:
            duration = result.stdout.strip()
            if duration:
                return float(duration)
        
        return 0.0
        
    except Exception:
        return 0.0


def is_audio_file(input_path: Path) -> bool:
    """Проверить, является ли файл аудиофайлом"""
    audio_extensions = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma'}
    return input_path.suffix.lower() in audio_extensions


def get_audio_info(input_path: Path) -> Dict[str, Any]:
    """Получить информацию об аудиодорожке"""
    try:
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
            "-select_streams", "a:0",  # Первая аудиодорожка
            str(input_path)
        ]
        
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30, stdin=subprocess.DEVNULL)
        
        if result.returncode != 0:
            get_logger().warning(f"Не удалось получить информацию об аудио: {result.stderr}")
            return {}
        
        import json
        data = json.loads(result.stdout)
        
        if "streams" in data and data["streams"]:
            stream = data["streams"][0]
            return {
                "sample_rate": int(stream.get("sample_rate", 0)),
                "channels": int(stream.get("channels", 0)),
                "duration": float(stream.get("duration", 0)),
                "codec": stream.get("codec_name", "unknown"),
                "bit_rate": int(stream.get("bit_rate", 0))
            }
        
        return {}
        
    except Exception as e:
        get_logger().warning(f"Ошибка при получении информации об аудио: {e}")
        return {}


def convert_to_whisper_format(input_path: Path, 
                            output_path: Optional[Path] = None) -> Path:
    """Конвертировать аудио в формат, подходящий для Whisper"""
    if output_path is None:
        with temp_file(suffix=".wav", prefix="whisper_") as temp_path:
            output_path = temp_path
    
    cmd = [
        "ffmpeg",
        "-i", str(input_path),
        "-vn",                    # Отключить видео
        "-ac", "1",               # Моно
        "-ar", "16000",           # 16kHz
        "-acodec", "pcm_s16le",   # 16-bit PCM
        "-y",                     # Перезаписать
        str(output_path)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300, stdin=subprocess.DEVNULL)
    
    if result.returncode != 0:
        raise RuntimeError(f"Ошибка конвертации: {result.stderr}")
    
    return output_path
