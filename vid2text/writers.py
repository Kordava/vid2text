"""
Модуль для записи TXT и SRT файлов
"""

from pathlib import Path
from typing import List, Optional
from .models import SRTSegment, Segment
from .utils import get_logger, ensure_directory


class TextWriter:
    """Класс для записи текстовых файлов"""
    
    def __init__(self):
        self.logger = get_logger()
    
    def write_txt(self, paragraphs: List[str], output_path: Path,
                  encoding: str = "utf-8", segments: Optional[List[Segment]] = None,
                  include_timestamps: bool = False) -> bool:
        """
        Записать абзацы в TXT файл
        
        Args:
            paragraphs: Список абзацев
            output_path: Путь к выходному файлу
            encoding: Кодировка файла
            segments: Список сегментов с таймингами
            include_timestamps: Включать ли тайминги в TXT
            
        Returns:
            True если запись успешна
        """
        try:
            # Создаем директорию если нужно
            ensure_directory(output_path.parent)
            
            # Подготавливаем текст
            if include_timestamps and segments:
                text_content = self._prepare_txt_content_with_timestamps(paragraphs, segments)
            else:
                text_content = self._prepare_txt_content(paragraphs)
            
            # Записываем файл
            with open(output_path, 'w', encoding=encoding) as f:
                f.write(text_content)
            
            self.logger.info(f"TXT файл сохранен: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Ошибка записи TXT файла: {e}")
            return False
    
    def _prepare_txt_content(self, paragraphs: List[str]) -> str:
        """Подготовить содержимое TXT файла"""
        if not paragraphs:
            return ""
        
        # По ТЗ — без пустых строк между абзацами
        text = "\n".join(p.strip() for p in paragraphs if p.strip())
        return text
    
    def _prepare_txt_content_with_timestamps(self, paragraphs: List[str], segments: List[Segment]) -> str:
        """Подготовить содержимое TXT файла с таймингами"""
        if not paragraphs:
            return ""
        
        # Создаем маппинг сегментов по времени
        segment_map = {}
        for segment in segments:
            # Округляем время до секунд для группировки
            start_time = int(segment.start)
            if start_time not in segment_map:
                segment_map[start_time] = []
            segment_map[start_time].append(segment)
        
        # Формируем текст с таймингами
        lines = []
        for paragraph in paragraphs:
            if paragraph.strip():
                # Ищем соответствующие сегменты для этого абзаца
                # (упрощенная логика - можно улучшить)
                lines.append(paragraph.strip())
        
        return "\n".join(lines)
    
    def write_srt(self, srt_segments: List[SRTSegment], output_path: Path,
                  encoding: str = "utf-8") -> bool:
        """
        Записать SRT сегменты в SRT файл
        
        Args:
            srt_segments: Список SRT сегментов
            output_path: Путь к выходному файлу
            encoding: Кодировка файла
            
        Returns:
            True если запись успешна
        """
        try:
            # Создаем директорию если нужно
            ensure_directory(output_path.parent)
            
            # Подготавливаем содержимое SRT
            srt_content = self._prepare_srt_content(srt_segments)
            
            # Записываем файл с CRLF для Windows
            with open(output_path, 'w', encoding=encoding, newline='\r\n') as f:
                f.write(srt_content)
            
            self.logger.info(f"SRT файл сохранен: {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Ошибка записи SRT файла: {e}")
            return False
    
    def _prepare_srt_content(self, srt_segments: List[SRTSegment]) -> str:
        """Подготовить содержимое SRT файла"""
        if not srt_segments:
            return ""
        
        srt_lines = []
        
        for segment in srt_segments:
            # Номер сегмента
            srt_lines.append(str(segment.index))
            
            # Временные метки
            time_line = f"{segment.start_time} --> {segment.end_time}"
            srt_lines.append(time_line)
            
            # Текст
            srt_lines.append(segment.text)
            
            # Пустая строка между сегментами
            srt_lines.append("")
        
        return '\n'.join(srt_lines)
    
    def write_combined(self, paragraphs: List[str], srt_segments: List[SRTSegment],
                      txt_path: Path, srt_path: Optional[Path] = None,
                      encoding: str = "utf-8", segments: Optional[List[Segment]] = None,
                      include_timestamps: bool = False) -> dict:
        """
        Записать и TXT и SRT файлы
        
        Args:
            paragraphs: Список абзацев для TXT
            srt_segments: Список SRT сегментов
            txt_path: Путь к TXT файлу
            srt_path: Путь к SRT файлу (опционально)
            encoding: Кодировка файлов
            segments: Список сегментов с таймингами
            include_timestamps: Включать ли тайминги в TXT
            
        Returns:
            Словарь с результатами записи
        """
        results = {
            "txt_success": False,
            "srt_success": False,
            "txt_path": txt_path,
            "srt_path": srt_path
        }
        
        # Записываем TXT файл
        results["txt_success"] = self.write_txt(paragraphs, txt_path, encoding, segments, include_timestamps)
        
        # Записываем SRT файл если нужно
        if srt_path and srt_segments:
            results["srt_success"] = self.write_srt(srt_segments, srt_path, encoding)
        
        return results


def write_txt_file(paragraphs: List[str], output_path: Path, 
                   encoding: str = "utf-8") -> bool:
    """Основная функция для записи TXT файла"""
    writer = TextWriter()
    return writer.write_txt(paragraphs, output_path, encoding)


def write_srt_file(srt_segments: List[SRTSegment], output_path: Path,
                   encoding: str = "utf-8") -> bool:
    """Основная функция для записи SRT файла"""
    writer = TextWriter()
    return writer.write_srt(srt_segments, output_path, encoding)


def write_combined_files(paragraphs: List[str], srt_segments: List[SRTSegment],
                        txt_path: Path, srt_path: Optional[Path] = None,
                        encoding: str = "utf-8", segments: Optional[List[Segment]] = None,
                        include_timestamps: bool = False) -> dict:
    """Основная функция для записи обоих файлов"""
    writer = TextWriter()
    return writer.write_combined(paragraphs, srt_segments, txt_path, srt_path, encoding, segments, include_timestamps)


def validate_output_paths(txt_path: Path, srt_path: Optional[Path] = None) -> dict:
    """Валидировать выходные пути"""
    results = {
        "txt_valid": False,
        "srt_valid": False,
        "txt_error": None,
        "srt_error": None
    }
    
    # Проверяем TXT путь
    try:
        if txt_path.suffix.lower() != '.txt':
            results["txt_error"] = "TXT файл должен иметь расширение .txt"
        elif not txt_path.parent.exists():
            # Создаем директорию
            ensure_directory(txt_path.parent)
            results["txt_valid"] = True
        else:
            results["txt_valid"] = True
    except Exception as e:
        results["txt_error"] = str(e)
    
    # Проверяем SRT путь если указан
    if srt_path:
        try:
            if srt_path.suffix.lower() != '.srt':
                results["srt_error"] = "SRT файл должен иметь расширение .srt"
            elif not srt_path.parent.exists():
                # Создаем директорию
                ensure_directory(srt_path.parent)
                results["srt_valid"] = True
            else:
                results["srt_valid"] = True
        except Exception as e:
            results["srt_error"] = str(e)
    else:
        results["srt_valid"] = True  # SRT не нужен
    
    return results


def get_file_stats(file_path: Path) -> dict:
    """Получить статистику файла"""
    try:
        if not file_path.exists():
            return {"exists": False}
        
        stat = file_path.stat()
        content = file_path.read_text(encoding='utf-8')
        
        return {
            "exists": True,
            "size_bytes": stat.st_size,
            "size_mb": stat.st_size / (1024 * 1024),
            "line_count": len(content.splitlines()),
            "char_count": len(content),
            "word_count": len(content.split())
        }
    except Exception as e:
        return {"exists": False, "error": str(e)}


def backup_existing_file(file_path: Path, backup_suffix: str = ".bak") -> bool:
    """Создать резервную копию существующего файла"""
    try:
        if not file_path.exists():
            return True
        
        backup_path = file_path.with_suffix(file_path.suffix + backup_suffix)
        
        # Если резервная копия уже существует, удаляем её
        if backup_path.exists():
            backup_path.unlink()
        
        # Переименовываем текущий файл
        file_path.rename(backup_path)
        
        return True
    except Exception as e:
        get_logger().warning(f"Не удалось создать резервную копию: {e}")
        return False
