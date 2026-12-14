"""Expose the Vid2Text command-line interface through Typer."""

import sys
import signal
import multiprocessing
from pathlib import Path
from typing import Optional, List
from concurrent.futures import ProcessPoolExecutor, as_completed

import typer
from rich.console import Console
from rich.table import Table

from .models import Config, Task, Result, ProcessingStats, DeviceType, DataType, VADMethod, WhisperModel
from .discovery import discover_files
from .audio import extract_audio_from_file
from .asr import transcribe_audio_file
from .aggregate import aggregate_segments
from .writers import write_combined_files
from .utils import get_logger, get_console, ProgressTracker, Timer, get_system_info

# Глобальный флаг для корректного завершения
shutdown_flag = False

def _graceful_shutdown(sig, frame):
    """Обработчик сигналов для корректного завершения"""
    global shutdown_flag
    shutdown_flag = True
    print("\nПолучен сигнал завершения, ожидаем завершения текущих задач...")

# Регистрируем обработчики сигналов
for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, _graceful_shutdown)

# Создаем Typer приложение
app = typer.Typer(
    name="vid2text",
    help="Локальный скрипт для транскрипции видео в текст",
    add_completion=False
)

# Глобальная консоль
console = get_console()
logger = get_logger()


def _create_config(
    input_path: str,
    language: str,
    model: WhisperModel,
    recursive: bool,
    pattern: str,
    out_dir: Optional[str],
    overwrite: bool,
    concurrency: int,
    device: DeviceType,
    dtype: DataType,
    vad: VADMethod,
    segment_silence: float,
    quality: str,
    beam_size: int,
    best_of: int,
    temperature: float,
    timestamps: bool,
    verbose: bool,
    quiet: bool
) -> Config:
    """Создать конфигурацию из параметров CLI"""
    return Config(
        input_path=input_path,
        language=language,
        model=model,
        recursive=recursive,
        pattern=pattern,
        out_dir=Path(out_dir) if out_dir else None,
        overwrite=overwrite,
        concurrency=concurrency,
        device=device,
        dtype=dtype,
        vad=vad,
        segment_silence=segment_silence,
        quality=quality,
        beam_size=beam_size,
        best_of=best_of,
        temperature=temperature,
        timestamps=timestamps,
        verbose=verbose,
        quiet=quiet
    )


def process_single_file(task: Task) -> Result:
    """Transcribe a media file and report whether its requested outputs were written."""
    logger = get_logger()
    try:
        with Timer(f"Обработка {task.input_path.name}"):
            # Извлекаем аудио
            logger.info(f"Извлечение аудио из {task.input_path.name}")
            audio_path = extract_audio_from_file(task.input_path, task.config)
            
            # Транскрибируем весь аудиофайл
            logger.info(f"Транскрипция аудиофайла")
            try:
                transcribed_segments, detected_language = transcribe_audio_file(
                    audio_path, task.config
                )
            finally:
                try:
                    audio_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove temporary audio %s: %s", audio_path, exc)
            logger.info(f"Транскрибировано {len(transcribed_segments)} сегментов")
            
            # Агрегируем в абзацы и SRT
            logger.info(f"Агрегация в абзацы")
            paragraphs, srt_segments = aggregate_segments(
                transcribed_segments, task.config.segment_silence
            )
            
            # Записываем файлы
            logger.info(f"Запись результатов в {task.output_txt_path.name}")
            write_results = write_combined_files(
                paragraphs, srt_segments, 
                task.output_txt_path, task.output_srt_path,
            )
            if not write_results["txt_success"]:
                return Result.error_result(task.input_path, "Could not write TXT output")
            if task.output_srt_path and srt_segments and not write_results["srt_success"]:
                return Result.error_result(task.input_path, "Could not write SRT output")

            return Result.success_result(
                task.input_path,
                task.output_txt_path,
                task.output_srt_path if write_results["srt_success"] else None,
                processing_time=0.0,
                language_detected=detected_language,
            )
                
    except Exception as e:
        logger.error(f"Ошибка обработки {task.input_path}: {e}")
        return Result.error_result(task.input_path, str(e))


@app.command()
def transcribe(
    input_path: str = typer.Argument(..., help="Путь к файлу/папке или URL"),
    
    # Основные опции
    language: str = typer.Option("auto", "--lang", help="Язык для распознавания (auto для автоопределения)"),
    model: WhisperModel = typer.Option(WhisperModel.LARGE, "--model", help="Модель Whisper"),
    
    # Опции обработки
    recursive: bool = typer.Option(False, "--recursive", help="Рекурсивный обход папок"),
    pattern: str = typer.Option("*.mp4,*.mkv,*.mov,*.mp3,*.wav", "--pattern", help="Паттерн фильтрации файлов"),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", help="Выходная директория"),
    overwrite: bool = typer.Option(True, "--overwrite/--no-overwrite", help="Перезаписывать существующие файлы"),
    concurrency: int = typer.Option(1, "--concurrency", help="Количество параллельных процессов (1-16)"),
    
    # Параметры устройства
    device: DeviceType = typer.Option(DeviceType.AUTO, "--device", help="Устройство для обработки"),
    dtype: DataType = typer.Option(DataType.AUTO, "--dtype", help="Тип данных"),
    
    # VAD параметры
    vad: VADMethod = typer.Option(VADMethod.NONE, "--vad", help="Метод VAD"),
    segment_silence: float = typer.Option(0.5, "--segment-silence", help="Минимальная тишина для разбиения (сек)"),
    
    # Параметры качества
    quality: str = typer.Option("high", "--quality", help="Качество транскрипции: fast, balanced, high"),
    beam_size: int = typer.Option(1, "--beam-size", help="Размер луча для поиска (1-10)"),
    best_of: int = typer.Option(1, "--best-of", help="Количество вариантов для выбора (1-10)"),
    temperature: float = typer.Option(0.0, "--temperature", help="Температура для генерации (0.0-1.0)"),
    
    
    # Дополнительные опции
    timestamps: bool = typer.Option(False, "--timestamps", help="Сохранять временные метки в SRT"),
    verbose: bool = typer.Option(False, "--verbose", help="Подробный вывод"),
    quiet: bool = typer.Option(False, "--quiet", help="Тихий режим")
):
    """Транскрибировать видео/аудио файлы в текст"""
    
    # Настройка логирования
    if quiet:
        logger.setLevel("WARNING")
    elif verbose:
        logger.setLevel("DEBUG")
    
    try:
        # Создаем конфигурацию
        config = _create_config(
            input_path, language, model, recursive, pattern, out_dir,
            overwrite, concurrency, device, dtype, vad, segment_silence,
            quality, beam_size, best_of, temperature, timestamps, verbose, quiet
        )
        
        # Показываем информацию о системе
        if verbose:
            show_system_info()
        
        # Обнаруживаем файлы для обработки
        logger.info(f"Сканирование входного пути: {input_path}")
        tasks = discover_files(config)
        
        if not tasks:
            console.print("[yellow]Файлы для обработки не найдены[/yellow]")
            return
        
        logger.info(f"Найдено {len(tasks)} файлов для обработки")
        
        # Обрабатываем файлы
        results = process_files(tasks, config)
        
        # Показываем статистику
        show_processing_stats(results)
        
        # Определяем код возврата
        error_count = sum(1 for r in results if not r.success and "пропущен" not in (r.error_message or ""))
        if error_count > 0:
            sys.exit(1)  # частичные ошибки — код 1
        else:
            sys.exit(0)
            
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        console.print(f"[red]Ошибка: {e}[/red]")
        sys.exit(2)  # критические ошибки — код 2


def process_files(tasks: List[Task], config: Config) -> List[Result]:
    """Обработать список файлов"""
    results = []
    
    if config.concurrency == 1:
        # Последовательная обработка - без ProcessPoolExecutor
        with ProgressTracker(len(tasks), "Обработка файлов") as progress:
            for task in tasks:
                if shutdown_flag:
                    break
                result = process_single_file(task)
                results.append(result)
                progress.update(description=f"Обработано: {task.input_path.name}")
    else:
        # Параллельная обработка
        with ProgressTracker(len(tasks), "Обработка файлов") as progress:
            # Используем spawn контекст для лучшей изоляции процессов
            ctx = multiprocessing.get_context("spawn")
            executor = ProcessPoolExecutor(max_workers=config.concurrency, mp_context=ctx)
            
            try:
                # Отправляем задачи
                future_to_task = {
                    executor.submit(process_single_file, task): task 
                    for task in tasks
                }
                
                # Собираем результаты
                for future in as_completed(future_to_task):
                    # Проверяем флаг завершения
                    if shutdown_flag:
                        logger.info("Получен сигнал завершения, отменяем оставшиеся задачи...")
                        break
                        
                    task = future_to_task[future]
                    try:
                        result = future.result()
                        results.append(result)
                        progress.update(description=f"Обработано: {task.input_path.name}")
                    except Exception as e:
                        logger.error(f"Ошибка обработки {task.input_path}: {e}")
                        results.append(Result.error_result(task.input_path, str(e)))
                        progress.update(description=f"Ошибка: {task.input_path.name}")
            finally:
                # Гарантированно закрываем пул
                executor.shutdown(wait=True, cancel_futures=True)
    
    return results


def show_system_info():
    """Показать информацию о системе"""
    info = get_system_info()
    
    table = Table(title="Информация о системе")
    table.add_column("Параметр", style="cyan")
    table.add_column("Значение", style="green")
    
    table.add_row("Платформа", info["platform"])
    table.add_row("Python", info["python_version"])
    table.add_row("Архитектура", info["architecture"])
    table.add_row("FFmpeg", "Доступен" if info["ffmpeg_available"] else "Недоступен")
    table.add_row("CUDA", "Доступна" if info["cuda_available"] else "Недоступна")
    
    if info["cuda_available"]:
        table.add_row("CUDA версия", info["cuda_version"])
        table.add_row("GPU", f"{info['gpu_count']} устройств")
        for i, gpu_name in enumerate(info["gpu_names"]):
            table.add_row(f"GPU {i+1}", gpu_name)
    
    console.print(table)


def show_processing_stats(results: List[Result]):
    """Показать статистику обработки"""
    stats = ProcessingStats(
        total_files=len(results),
        processed=sum(1 for r in results if r.success and "пропущен" not in (r.error_message or "")),
        skipped=sum(1 for r in results if r.success and "пропущен" in (r.error_message or "")),
        errors=sum(1 for r in results if not r.success and "пропущен" not in (r.error_message or "")),
        total_time=sum(r.processing_time for r in results),
        device_used="unknown"  # TODO: получить из результатов
    )
    
    # Создаем таблицу статистики
    table = Table(title="Статистика обработки")
    table.add_column("Метрика", style="cyan")
    table.add_column("Значение", style="green")
    
    table.add_row("Всего файлов", str(stats.total_files))
    table.add_row("Обработано", str(stats.processed))
    table.add_row("Пропущено", str(stats.skipped))
    table.add_row("Ошибок", str(stats.errors))
    table.add_row("Время обработки", f"{stats.total_time:.1f}с")
    table.add_row("Успешность", f"{stats.success_rate:.1f}%")
    
    console.print(table)
    
    # Показываем ошибки если есть
    error_results = [r for r in results if not r.success and "пропущен" not in (r.error_message or "")]
    if error_results:
        console.print("\n[red]Ошибки обработки:[/red]")
        for result in error_results:
            console.print(f"[red]• {result.input_path.name}: {result.error_message}[/red]")


@app.command()
def info():
    """Показать информацию о системе и возможностях"""
    show_system_info()
    
    # Показываем доступные модели
    console.print("\n[bold]Доступные модели Whisper:[/bold]")
    models_table = Table()
    models_table.add_column("Модель", style="cyan")
    models_table.add_column("Память", style="green")
    models_table.add_column("Скорость", style="yellow")
    
    model_info = {
        "tiny": ("1 GB", "Быстрее всего"),
        "base": ("1 GB", "Быстро"),
        "small": ("2 GB", "Средне"),
        "medium": ("5 GB", "Медленно"),
        "large": ("10 GB", "Медленнее всего")
    }
    
    for model, (memory, speed) in model_info.items():
        models_table.add_row(model, memory, speed)
    
    console.print(models_table)


@app.command()
def probe(
    input_path: str = typer.Argument(..., help="Путь к файлу для анализа")
):
    """Показать метаданные медиафайла"""
    from .audio import get_audio_info, get_media_duration
    from .discovery import validate_input_path
    from pathlib import Path
    
    try:
        if not validate_input_path(input_path):
            console.print(f"[red]Файл не найден: {input_path}[/red]")
            sys.exit(1)
        
        file_path = Path(input_path)
        
        # Получаем информацию о файле
        file_stats = file_path.stat()
        duration = get_media_duration(file_path)
        audio_info = get_audio_info(file_path)
        
        # Создаем таблицу с информацией
        table = Table(title=f"Информация о файле: {file_path.name}")
        table.add_column("Параметр", style="cyan")
        table.add_column("Значение", style="green")
        
        table.add_row("Размер файла", f"{file_stats.st_size / (1024*1024):.1f} MB")
        table.add_row("Длительность", f"{duration:.1f} секунд")
        
        if audio_info:
            table.add_row("Частота дискретизации", f"{audio_info.get('sample_rate', 'N/A')} Hz")
            table.add_row("Каналы", str(audio_info.get('channels', 'N/A')))
            table.add_row("Кодек", audio_info.get('codec', 'N/A'))
            if audio_info.get('bit_rate'):
                table.add_row("Битрейт", f"{audio_info['bit_rate']} bps")
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[red]Ошибка анализа файла: {e}[/red]")
        sys.exit(1)


@app.command()
def dry_run(
    input_path: str = typer.Argument(..., help="Путь к файлу/папке или URL"),
    language: str = typer.Option("auto", "--lang", help="Язык для распознавания"),
    model: WhisperModel = typer.Option(WhisperModel.SMALL, "--model", help="Модель Whisper"),
    recursive: bool = typer.Option(False, "--recursive", help="Рекурсивный обход папок"),
    pattern: str = typer.Option("*.mp4,*.mkv,*.mov,*.mp3,*.wav", "--pattern", help="Паттерн фильтрации файлов"),
    out_dir: Optional[str] = typer.Option(None, "--out-dir", help="Выходная директория"),
    timestamps: bool = typer.Option(False, "--timestamps", help="Сохранять временные метки в SRT")
):
    """Показать, что будет обработано, без фактической транскрипции"""
    
    try:
        # Создаем конфигурацию
        config = Config(
            input_path=input_path,
            language=language,
            model=model,
            recursive=recursive,
            pattern=pattern,
            out_dir=Path(out_dir) if out_dir else None,
            timestamps=timestamps
        )
        
        # Обнаруживаем файлы
        console.print(f"[blue]Сканирование: {input_path}[/blue]")
        tasks = discover_files(config)
        
        if not tasks:
            console.print("[yellow]Файлы для обработки не найдены[/yellow]")
            return
        
        # Показываем план обработки
        console.print(f"\n[green]Найдено {len(tasks)} файлов для обработки:[/green]")
        
        for task in tasks:
            console.print(f"{task.input_path} -> {task.output_txt_path}")
            if task.output_srt_path:
                console.print(f"  SRT: {task.output_srt_path}")
        
        # Показываем настройки
        settings_table = Table(title="Настройки обработки")
        settings_table.add_column("Параметр", style="cyan")
        settings_table.add_column("Значение", style="green")
        
        settings_table.add_row("Язык", config.language)
        settings_table.add_row("Модель", config.model.value)
        settings_table.add_row("Рекурсивно", str(config.recursive))
        settings_table.add_row("Паттерн", config.pattern)
        settings_table.add_row("Выходная папка", str(config.out_dir) if config.out_dir else "Рядом с файлом")
        settings_table.add_row("Временные метки", str(config.timestamps))
        
        console.print(settings_table)
        
    except Exception as e:
        console.print(f"[red]Ошибка: {e}[/red]")
        sys.exit(1)


@app.command()
def version():
    """Показать версию программы"""
    from . import __version__
    console.print(f"Vid2Text версия {__version__}")


if __name__ == "__main__":
    app()
