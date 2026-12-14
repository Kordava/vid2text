"""
Модуль для склейки сегментов в абзацы и титры
"""

import re
from typing import List, Tuple, Optional
from .models import Segment, SRTSegment
from .utils import get_logger


class TextAggregator:
    """Класс для агрегации текста из сегментов"""
    
    def __init__(self, min_silence_duration: float = 0.5):
        self.min_silence_duration = min_silence_duration
        self.logger = get_logger()
    
    def aggregate_segments(self, segments: List[Segment]) -> Tuple[List[str], List[SRTSegment]]:
        """
        Агрегировать сегменты в абзацы и SRT элементы
        
        Args:
            segments: Список сегментов с текстом
            
        Returns:
            Кортеж (абзацы, SRT сегменты)
        """
        if not segments:
            return [], []
        
        # Фильтруем пустые сегменты
        non_empty_segments = [s for s in segments if s.text.strip()]
        
        if not non_empty_segments:
            return [], []
        
        # Создаем абзацы
        paragraphs = self._create_paragraphs(non_empty_segments)
        
        # Создаем SRT сегменты
        srt_segments = self._create_srt_segments(non_empty_segments)
        
        self.logger.debug(f"Создано {len(paragraphs)} абзацев и {len(srt_segments)} SRT сегментов")
        
        return paragraphs, srt_segments
    
    def _create_paragraphs(self, segments: List[Segment]) -> List[str]:
        """Создать абзацы из сегментов"""
        paragraphs = []
        current_paragraph = []
        
        for i, segment in enumerate(segments):
            # Добавляем текст сегмента
            if segment.text.strip():
                current_paragraph.append(segment.text.strip())
            
            # Проверяем, нужно ли завершить абзац
            should_end_paragraph = self._should_end_paragraph(segments, i)
            
            if should_end_paragraph and current_paragraph:
                # Создаем абзац
                paragraph_text = self._join_segment_texts(current_paragraph)
                if paragraph_text.strip():
                    paragraphs.append(paragraph_text)
                current_paragraph = []
        
        # Добавляем последний абзац, если есть
        if current_paragraph:
            paragraph_text = self._join_segment_texts(current_paragraph)
            if paragraph_text.strip():
                paragraphs.append(paragraph_text)
        
        return paragraphs
    
    def _should_end_paragraph(self, segments: List[Segment], current_index: int) -> bool:
        """Определить, нужно ли завершить абзац"""
        if current_index >= len(segments) - 1:
            return True  # Последний сегмент
        
        current_segment = segments[current_index]
        next_segment = segments[current_index + 1]
        
        # Проверяем промежуток между сегментами
        gap = next_segment.start - current_segment.end
        
        # Если промежуток больше минимальной тишины, завершаем абзац
        if gap >= self.min_silence_duration:
            return True
        
        # Проверяем другие признаки окончания абзаца
        if self._is_sentence_end(current_segment.text):
            return True
        
        return False
    
    def _is_sentence_end(self, text: str) -> bool:
        """Проверить, заканчивается ли текст предложением"""
        text = text.strip()
        if not text:
            return False
        
        # Проверяем знаки препинания в конце
        sentence_endings = ['.', '!', '?', ':', ';']
        return text[-1] in sentence_endings
    
    def _join_segment_texts(self, texts: List[str]) -> str:
        """Объединить тексты сегментов в один абзац"""
        # Убираем лишние пробелы
        cleaned_texts = [text.strip() for text in texts if text.strip()]
        
        if not cleaned_texts:
            return ""
        
        # Объединяем тексты
        joined_text = " ".join(cleaned_texts)
        
        # Очищаем от лишних пробелов
        joined_text = re.sub(r'\s+', ' ', joined_text).strip()
        
        return joined_text
    
    def _create_srt_segments(self, segments: List[Segment]) -> List[SRTSegment]:
        """Создать SRT сегменты"""
        srt_segments = []
        
        for i, segment in enumerate(segments, 1):
            if not segment.text.strip():
                continue
            
            # Форматируем время для SRT
            start_time = self._format_srt_time(segment.start)
            end_time = self._format_srt_time(segment.end)
            
            srt_segment = SRTSegment(
                index=i,
                start_time=start_time,
                end_time=end_time,
                text=segment.text.strip()
            )
            
            srt_segments.append(srt_segment)
        
        return srt_segments
    
    def _format_srt_time(self, seconds: float) -> str:
        """Форматировать время для SRT формата"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millisecs = int((seconds % 1) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"
    
    def clean_text(self, text: str) -> str:
        """Очистить текст от артефактов"""
        # Убираем лишние пробелы
        text = re.sub(r'\s+', ' ', text)
        
        # Убираем повторяющиеся слова (возможные артефакты)
        words = text.split()
        cleaned_words = []
        prev_word = None
        
        for word in words:
            if word != prev_word:
                cleaned_words.append(word)
            prev_word = word
        
        return ' '.join(cleaned_words).strip()
    
    def merge_short_segments(self, segments: List[Segment], 
                           min_duration: float = 1.0) -> List[Segment]:
        """Объединить короткие сегменты"""
        if not segments:
            return segments
        
        merged_segments = []
        current_segment = None
        
        for segment in segments:
            if current_segment is None:
                current_segment = segment
                continue
            
            # Проверяем, нужно ли объединить сегменты
            gap = segment.start - current_segment.end
            duration = current_segment.end - current_segment.start
            
            if gap <= 0.5 and duration < min_duration:
                # Объединяем сегменты
                current_segment = Segment(
                    start=current_segment.start,
                    end=segment.end,
                    text=f"{current_segment.text} {segment.text}".strip(),
                    language=current_segment.language
                )
            else:
                # Добавляем текущий сегмент и начинаем новый
                merged_segments.append(current_segment)
                current_segment = segment
        
        # Добавляем последний сегмент
        if current_segment:
            merged_segments.append(current_segment)
        
        return merged_segments


def aggregate_segments(segments: List[Segment], 
                      min_silence_duration: float = 0.5) -> Tuple[List[str], List[SRTSegment]]:
    """Основная функция для агрегации сегментов"""
    aggregator = TextAggregator(min_silence_duration)
    return aggregator.aggregate_segments(segments)


def create_paragraphs_from_segments(segments: List[Segment], 
                                 min_silence_duration: float = 0.5) -> List[str]:
    """Создать абзацы из сегментов"""
    paragraphs, _ = aggregate_segments(segments, min_silence_duration)
    return paragraphs


def create_srt_from_segments(segments: List[Segment]) -> List[SRTSegment]:
    """Создать SRT сегменты из обычных сегментов"""
    _, srt_segments = aggregate_segments(segments)
    return srt_segments


def validate_text_quality(text: str) -> dict:
    """Валидировать качество текста"""
    if not text.strip():
        return {"valid": False, "reason": "Пустой текст"}
    
    # Проверяем длину
    if len(text) < 3:
        return {"valid": False, "reason": "Слишком короткий текст"}
    
    # Проверяем на артефакты
    if len(set(text.split())) < 2:
        return {"valid": False, "reason": "Слишком мало уникальных слов"}
    
    # Проверяем на повторяющиеся символы
    if re.search(r'(.)\1{4,}', text):
        return {"valid": False, "reason": "Слишком много повторяющихся символов"}
    
    return {"valid": True, "reason": "Текст валиден"}


def estimate_reading_time(text: str, words_per_minute: int = 200) -> float:
    """Оценить время чтения текста"""
    word_count = len(text.split())
    return word_count / words_per_minute
