.PHONY: install test clean lint format help

# Установка зависимостей
install:
	pip install -e .

# Установка зависимостей для разработки
install-dev:
	pip install -e ".[dev]"
	pip install pytest pytest-cov black flake8 mypy

# Запуск тестов
test:
	pytest tests/ -v

# Запуск тестов с покрытием
test-cov:
	pytest tests/ --cov=vid2text --cov-report=html --cov-report=term

# Очистка временных файлов
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/
	rm -rf dist/
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .mypy_cache/

# Линтинг
lint:
	flake8 vid2text/ tests/
	mypy vid2text/

# Форматирование кода
format:
	black vid2text/ tests/

# Сборка пакета
build:
	python setup.py sdist bdist_wheel

# Установка в режиме разработки
dev:
	pip install -e .

# Помощь
help:
	@echo "Доступные команды:"
	@echo "  install     - Установить пакет"
	@echo "  install-dev - Установить пакет с зависимостями для разработки"
	@echo "  test        - Запустить тесты"
	@echo "  test-cov    - Запустить тесты с покрытием"
	@echo "  clean       - Очистить временные файлы"
	@echo "  lint        - Проверить код линтерами"
	@echo "  format      - Форматировать код"
	@echo "  build       - Собрать пакет"
	@echo "  dev         - Установить в режиме разработки"
