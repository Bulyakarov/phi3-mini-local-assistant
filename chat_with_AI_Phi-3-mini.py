# use_model.py - ИНТЕРАКТИВНЫЙ ЧАТ С PHI-3 MINI
import os
import sys
import gc
import glob
import json
import time
import signal
import threading
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TextStreamer,
    StoppingCriteria,
    StoppingCriteriaList,
)


# ---------- Путь к проекту ----------
# По умолчанию — папка, где лежит этот скрипт.
# Можно переопределить аргументом --project или переменной окружения PHI3_PROJECT.
DEFAULT_PROJECT_PATH = Path(__file__).resolve().parent


def resolve_project_path(cli_arg: str | None) -> Path:
    if cli_arg:
        return Path(cli_arg).expanduser().resolve()
    env = os.environ.get("PHI3_PROJECT")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_PROJECT_PATH


class ProgressIndicator:
    """Анимированный индикатор прогресса в отдельном потоке."""

    def __init__(self):
        self.is_running = False
        self.thread = None
        self.start_time = None
        self.spinner_chars = ['⣾', '⣽', '⣻', '⢿', '⡿', '⣟', '⣯', '⣷']
        self.current_spinner = 0

    def start(self, message="Обработка"):
        if self.is_running:
            return
        self.is_running = True
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._animate, args=(message,), daemon=True)
        self.thread.start()

    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=1)
        # Очищаем строку
        print('\r' + ' ' * 100 + '\r', end='', flush=True)

    def _animate(self, message):
        while self.is_running:
            elapsed = time.time() - self.start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            spinner = self.spinner_chars[self.current_spinner]
            self.current_spinner = (self.current_spinner + 1) % len(self.spinner_chars)
            time_text = f"{minutes:02d}:{seconds:02d}" if minutes > 0 else f"{seconds:02d}с"
            progress_text = f"\r{spinner} {message}... [{time_text}] | Для прерывания: Ctrl+C "
            print(progress_text, end='', flush=True)
            time.sleep(0.1)


class InterruptCriteria(StoppingCriteria):
    """Останавливает generate(), если пользователь нажал Ctrl+C."""

    def __init__(self, flag_holder):
        super().__init__()
        self.flag_holder = flag_holder

    def __call__(self, input_ids, scores, **kwargs):
        return bool(self.flag_holder.get("interrupted", False))


class Phi3Chat:
    def __init__(self, project_path: Path):
        self.project_path = project_path
        self.models_path = self.project_path / "models"
        self.data_files_path = self.project_path / "data_files"
        self.responses_folder = self.data_files_path / "responses"

        self.model = None
        self.tokenizer = None
        self.pipe = None
        self.conversation_history = []
        self.message_count = 0
        self.start_time = None
        self.progress = ProgressIndicator()
        self.auto_save = False

        self._interrupt_flag = {"interrupted": False}
        self.ensure_data_files_directory()
        self.ensure_responses_directory()

    # ---------- директории ----------
    def ensure_data_files_directory(self):
        if not self.data_files_path.exists():
            self.data_files_path.mkdir(parents=True, exist_ok=True)
            print(f"📁 Создана папка для файлов данных: {self.data_files_path}")

    def ensure_responses_directory(self):
        if not self.responses_folder.exists():
            self.responses_folder.mkdir(parents=True, exist_ok=True)
            print(f"📁 Создана папка для ответов: {self.responses_folder}")

    # ---------- сохранение ----------
    def generate_response_filename(self):
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        return f"response_{timestamp}.txt"

    def save_response_to_file(self, user_query, assistant_response, filename=None):
        try:
            if filename is None:
                filename = self.generate_response_filename()
            filepath = self.responses_folder / filename

            content = f"""{'='*70}
PHI-3 MINI - СОХРАНЕННЫЙ ДИАЛОГ
{'='*70}
Дата и время: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
{'='*70}

👤 ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{'-'*70}
{user_query}

🤖 ОТВЕТ PHI-3:
{'-'*70}
{assistant_response}

{'='*70}
Сохранено: {filepath}
{'='*70}
"""
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return True, str(filepath), None
        except Exception as e:
            return False, None, str(e)

    def save_full_conversation(self, filename=None):
        try:
            if not self.conversation_history:
                return False, None, "История разговора пуста"
            if filename is None:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"conversation_{timestamp}.txt"
            filepath = self.responses_folder / filename

            content = f"""{'='*70}
PHI-3 MINI - ПОЛНАЯ ИСТОРИЯ ДИАЛОГА
{'='*70}
Дата и время сохранения: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Количество сообщений: {len(self.conversation_history)}
{'='*70}

"""
            for i, msg in enumerate(self.conversation_history, 1):
                role = "👤 ПОЛЬЗОВАТЕЛЬ" if msg["role"] == "user" else "🤖 PHI-3"
                content += f"{role} (сообщение #{i}):\n{'-'*70}\n{msg['content']}\n\n"

            content += f"""{'='*70}
Конец истории диалога
Сохранено: {filepath}
{'='*70}
"""
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            return True, str(filepath), None
        except Exception as e:
            return False, None, str(e)

    def process_save_command(self, user_input):
        cmd = user_input.lower().strip()

        if cmd in ['/save', 'save', 'сохранить']:
            if len(self.conversation_history) < 2:
                print("⚠️  Нет ответов для сохранения")
                return "save"
            last_messages = self.conversation_history[-2:]
            if (len(last_messages) == 2
                    and last_messages[0]["role"] == "user"
                    and last_messages[1]["role"] == "assistant"):
                user_query = last_messages[0]["content"]
                assistant_response = last_messages[1]["content"]
                success, filepath, error = self.save_response_to_file(user_query, assistant_response)
                if success:
                    print(f"✅ Ответ сохранён: {filepath}")
                else:
                    print(f"❌ Ошибка сохранения: {error}")
            else:
                print("⚠️  Не удалось найти последний диалог")
            return "save"

        if cmd in ['/saveall', 'saveall', 'сохранить всё']:
            success, filepath, error = self.save_full_conversation()
            if success:
                print(f"✅ История диалога сохранена: {filepath}")
            else:
                print(f"❌ Ошибка: {error}")
            return "saveall"

        if cmd in ['/autosave', 'autosave', 'автосохранение']:
            self.auto_save = not self.auto_save
            status = "включено ✅" if self.auto_save else "выключено ❌"
            print(f"🔄 Автосохранение {status}")
            return "autosave"

        if cmd in ['/responses', 'responses', 'ответы']:
            files = [f for f in os.listdir(self.responses_folder) if f.endswith('.txt')]
            if files:
                print(f"\n📂 Сохранённые ответы ({len(files)} файлов):")
                files.sort(reverse=True)
                for i, file in enumerate(files[:20], 1):
                    filepath = self.responses_folder / file
                    size_kb = filepath.stat().st_size / 1024
                    mod_time = datetime.fromtimestamp(filepath.stat().st_mtime)
                    print(f"   {i}. {file} ({size_kb:.1f} KB) - {mod_time.strftime('%Y-%m-%d %H:%M')}")
                if len(files) > 20:
                    print(f"   ... и ещё {len(files) - 20} файлов")
            else:
                print(f"\n📂 Папка ответов пуста: {self.responses_folder}")
            return "responses"

        return None

    # ---------- прерывание ----------
    def setup_interrupt_handler(self):
        def signal_handler(sig, frame):
            self._interrupt_flag["interrupted"] = True
            print(f"\n\n🛑 Получен сигнал прерывания...")
        signal.signal(signal.SIGINT, signal_handler)

    def reset_interrupt_flag(self):
        self._interrupt_flag["interrupted"] = False

    # ---------- память ----------
    def cleanup_memory(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    # ---------- файлы ----------
    def get_available_files(self):
        supported_extensions = ['*.txt', '*.csv', '*.json']
        files = []
        for ext in supported_extensions:
            files.extend(glob.glob(str(self.data_files_path / ext)))
        return [os.path.basename(f) for f in files]

    def read_csv_file(self, filename, max_rows=50):
        try:
            filepath = self.data_files_path / filename
            if not filepath.exists():
                return None, f"❌ Файл '{filename}' не найден"
            self.progress.start("Чтение CSV файла")
            df = pd.read_csv(filepath)
            info = {
                'filename': filename,
                'rows': len(df),
                'columns': len(df.columns),
                'columns_list': df.columns.tolist(),
                'data_types': df.dtypes.astype(str).to_dict(),
                'sample_data': df.head(max_rows) if len(df) > max_rows else df,
                'numeric_stats': df.describe().to_dict() if len(df.select_dtypes(include=['number']).columns) > 0 else {},
                'missing_values': df.isnull().sum().to_dict(),
            }
            self.progress.stop()
            return info, None
        except Exception as e:
            self.progress.stop()
            return None, f"❌ Ошибка чтения CSV файла: {e}"

    def read_text_file(self, filename, max_chars=8000):
        try:
            filepath = self.data_files_path / filename
            if not filepath.exists():
                return None, f"❌ Файл '{filename}' не найден"
            self.progress.start("Чтение текстового файла")
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read().strip()
            if not content:
                self.progress.stop()
                return None, f"❌ Файл '{filename}' пуст"
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n\n[Файл обрезан до {max_chars} символов]"
            self.progress.stop()
            return {'filename': filename, 'content': content, 'type': 'text'}, None
        except Exception as e:
            self.progress.stop()
            return None, f"❌ Ошибка чтения файла: {e}"

    def read_json_file(self, filename, max_items=50):
        try:
            filepath = self.data_files_path / filename
            if not filepath.exists():
                return None, f"❌ Файл '{filename}' не найден"
            self.progress.start("Чтение JSON файла")
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            info = {'filename': filename, 'type': 'json', 'structure': str(type(data))}
            if isinstance(data, list):
                info['items_count'] = len(data)
                info['sample_items'] = data[:max_items] if len(data) > max_items else data
                if data and isinstance(data[0], dict):
                    info['keys'] = list(data[0].keys())
            elif isinstance(data, dict):
                info['keys'] = list(data.keys())
                info['sample_data'] = {k: data[k] for k in list(data.keys())[:10]}
            self.progress.stop()
            return info, None
        except Exception as e:
            self.progress.stop()
            return None, f"❌ Ошибка чтения JSON файла: {e}"

    def process_file_command(self, user_input):
        input_lower = user_input.lower()

        if any(cmd in input_lower for cmd in ['/files', '/файлы', 'список файлов']):
            files = self.get_available_files()
            if files:
                print(f"\n📂 Доступные файлы в {self.data_files_path}:")
                for i, file in enumerate(files, 1):
                    filepath = self.data_files_path / file
                    size_kb = filepath.stat().st_size / 1024
                    file_ext = os.path.splitext(file)[1].upper()
                    print(f"   {i}. {file} ({size_kb:.1f} KB) [{file_ext}]")
            else:
                print(f"\n📂 Папка {self.data_files_path} пуста")
            return True

        file_keywords = ['файл', 'file', 'txt', 'csv', 'json', 'документ', 'данные']
        if any(keyword in input_lower for keyword in file_keywords):
            import re
            file_matches = re.findall(r'[\'\"]([^\'\"]+\.(?:txt|csv|json))[\'\"]', user_input)
            if not file_matches:
                file_matches = re.findall(r'(\S+\.(?:txt|csv|json))', user_input)
            if file_matches:
                filename = file_matches[0]
                file_ext = os.path.splitext(filename)[1].lower()
                print(f"📖 Обнаружен файл в запросе: {filename}")

                if file_ext == '.csv':
                    file_info, error = self.read_csv_file(filename)
                    if error:
                        print(error); return False
                    return self._create_csv_analysis_prompt(file_info, user_input)
                elif file_ext == '.json':
                    file_info, error = self.read_json_file(filename)
                    if error:
                        print(error); return False
                    return self._create_json_analysis_prompt(file_info, user_input)
                else:
                    file_info, error = self.read_text_file(filename)
                    if error:
                        print(error); return False
                    return self._create_text_analysis_prompt(file_info, user_input)
        return None

    def _create_csv_analysis_prompt(self, file_info, user_input):
        df_sample = file_info['sample_data']
        return f"""Пользователь предоставил CSV файл '{file_info['filename']}' и запрос: "{user_input}"

ИНФОРМАЦИЯ О ДАННЫХ:
- Размер данных: {file_info['rows']} строк, {file_info['columns']} колонок
- Колонки: {', '.join(file_info['columns_list'])}
- Типы данных: {json.dumps(file_info['data_types'], ensure_ascii=False)}

ПЕРВЫЕ {len(df_sample)} СТРОК ДАННЫХ:
{df_sample.to_string(max_rows=10, max_cols=10)}

СТАТИСТИКА ПО ЧИСЛОВЫМ ДАННЫМ:
{json.dumps(file_info.get('numeric_stats', {}), ensure_ascii=False, indent=2, default=str)}

ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ:
{json.dumps(file_info['missing_values'], ensure_ascii=False)}

Пожалуйста, проанализируй данные и ответь на запрос пользователя. Будь внимателен к типам данных и статистике."""

    def _create_json_analysis_prompt(self, file_info, user_input):
        extra = ""
        if 'items_count' in file_info:
            extra += f"- Количество элементов: {file_info['items_count']}\n"
        if 'keys' in file_info:
            extra += f"- Ключи: {', '.join(map(str, file_info['keys']))}\n"
        return f"""Пользователь предоставил JSON файл '{file_info['filename']}' и запрос: "{user_input}"

ИНФОРМАЦИЯ О СТРУКТУРЕ:
- Тип данных: {file_info['structure']}
{extra}
ОБРАЗЕЦ ДАННЫХ:
{json.dumps(file_info.get('sample_data', file_info.get('sample_items', {})), ensure_ascii=False, indent=2, default=str)}

Пожалуйста, проанализируй структуру и содержимое JSON файла и ответь на запрос пользователя."""

    def _create_text_analysis_prompt(self, file_info, user_input):
        return f"""Пользователь предоставил текстовый файл '{file_info['filename']}' и запрос: "{user_input}"

СОДЕРЖИМОЕ ФАЙЛА:
{file_info['content']}

Пожалуйста, проанализируй содержимое файла и ответь на запрос пользователя."""

    # ---------- загрузка модели ----------
    def load_local_model(self):
        local_model_path = self.models_path / "phi3-mini"

    # Если модели нет — докачиваем из Hugging Face
        if not local_model_path.exists():
            print(f"📥 Модель не найдена в {local_model_path}")
            print("🔄 Скачиваю Phi-3-mini из Hugging Face (~7-8 ГБ)...")
            try:
                from huggingface_hub import snapshot_download
                self.progress.start("Скачивание модели")
                snapshot_download(
                    repo_id="microsoft/Phi-3-mini-4k-instruct",
                    local_dir=str(local_model_path),
                )
                self.progress.stop()
                print("✅ Модель скачана")
            except Exception as e:
                self.progress.stop()
                print(f"❌ Не удалось скачать модель: {e}")
                print("💡 Проверьте интернет или укажите --project с уже скачанной моделью")
                return False

        print(f"🔄 Загружаем модель из локальных файлов: {local_model_path}")
        self.progress.start("Загрузка модели")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(local_model_path),
                trust_remote_code=True,
                local_files_only=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                str(local_model_path),
                torch_dtype=dtype,
                device_map="auto",
                trust_remote_code=True,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            self.progress.stop()
            print("✅ Модель успешно загружена из локальных файлов!")
            print(f"📊 Устройство: {self.model.device}")
            if self.model.device.type == 'cuda':
                print(f"🎮 Используется GPU: {torch.cuda.get_device_name()}")
            else:
                print("💻 Используется CPU")
            return True
        except Exception as e:
            self.progress.stop()
            print(f"❌ Ошибка при загрузке модели: {e}")
            return False

    # ---------- команды ----------
    def process_command(self, user_input):
        cmd = user_input.lower().strip()

        save_result = self.process_save_command(user_input)
        if save_result:
            return save_result

        if cmd in ['/exit', 'exit', 'выход', 'quit']:
            self.show_stats()
            print("👋 Завершаем работу...")
            return "exit"
        elif cmd in ['/clear', 'clear', 'сброс']:
            self.conversation_history = []
            self.message_count = 0
            print("🔄 История разговора очищена")
            return "clear"
        elif cmd in ['/help', 'help', 'помощь']:
            print("\n📋 СПРАВКА ПО КОМАНДАМ:")
            print("   /help      - показать эту справку")
            print("   /clear     - очистить историю разговора")
            print("   /history   - показать историю текущего диалога")
            print("   /stats     - показать статистику сессии")
            print("   /files     - показать список доступных файлов")
            print("   /model     - информация о загруженной модели")
            print("\n💾 КОМАНДЫ СОХРАНЕНИЯ:")
            print("   /save      - сохранить последний ответ")
            print("   /saveall   - сохранить всю историю диалога")
            print("   /autosave  - включить/выключить автосохранение")
            print("   /responses - показать список сохранённых ответов")
            print("\n   /exit      - выйти из программы")
            print("\n⚡ ГЕНЕРАЦИЯ:")
            print("   Ответ печатается по мере генерации (стриминг)")
            print("   Для прерывания: Ctrl+C")
            return "help"
        elif cmd in ['/history', 'history', 'история']:
            if self.conversation_history:
                print(f"\n📜 История текущего диалога ({len(self.conversation_history)} сообщений):")
                print("-" * 50)
                for i, msg in enumerate(self.conversation_history, 1):
                    role = "👤 Вы" if msg["role"] == "user" else "🤖 Phi-3"
                    content = msg["content"][:200] + "..." if len(msg["content"]) > 200 else msg["content"]
                    print(f"{i}. {role}: {content}")
            else:
                print("📜 История диалога пуста")
            return "history"
        elif cmd in ['/stats', 'stats', 'статистика']:
            self.show_stats()
            return "stats"
        elif cmd in ['/files', '/файлы']:
            files = self.get_available_files()
            if files:
                print(f"\n📂 Доступные файлы в {self.data_files_path}:")
                for i, file in enumerate(files, 1):
                    filepath = self.data_files_path / file
                    size_kb = filepath.stat().st_size / 1024
                    file_ext = os.path.splitext(file)[1].upper()
                    print(f"   {i}. {file} ({size_kb:.1f} KB) [{file_ext}]")
            else:
                print(f"\n📂 Папка {self.data_files_path} пуста")
                print("💡 Положите файлы в эту папку для анализа")
            return "files"
        elif cmd in ['/model', 'model', 'модель']:
            print(f"\n🤖 Информация о модели:")
            print(f"   Название: Phi-3-mini-4k-instruct")
            print(f"   Устройство: {self.model.device}")
            print(f"   Загружена: из локальных файлов")
            print(f"   Токенизатор: {type(self.tokenizer).__name__}")
            if torch.cuda.is_available():
                print(f"   GPU: {torch.cuda.get_device_name()}")
            return "model"
        return None

    # ---------- генерация ----------
    def generate_response(self, user_input):
        try:
            file_result = self.process_file_command(user_input)
            if file_result is True:
                return True
            elif file_result:
                user_input = file_result

            self.conversation_history.append({"role": "user", "content": user_input})

            prompt = self.tokenizer.apply_chat_template(
                self.conversation_history,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.model.device)

            print("🤖 Phi-3: ", end="", flush=True)

            self.reset_interrupt_flag()
            self.progress.start("Генерация ответа")

            streamer = TextStreamer(
                self.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
            )
            stopping = StoppingCriteriaList([InterruptCriteria(self._interrupt_flag)])

            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=1500,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1,
                    streamer=streamer,
                    stopping_criteria=stopping,
                )

            self.progress.stop()

            if self._interrupt_flag["interrupted"]:
                print("\n🛑 Генерация прервана пользователем")
                self.conversation_history.pop()
                self.cleanup_memory()
                return False

            # Декодируем только новые токены — надёжнее, чем startswith(prompt)
            generated = outputs[0][inputs.shape[1]:]
            response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

            self.conversation_history.append({"role": "assistant", "content": response})
            self.message_count += 1

            if self.auto_save and len(self.conversation_history) >= 2:
                last_messages = self.conversation_history[-2:]
                if len(last_messages) == 2 and last_messages[0]["role"] == "user":
                    success, filepath, error = self.save_response_to_file(
                        last_messages[0]["content"],
                        last_messages[1]["content"],
                    )
                    if success:
                        print(f"\n💾 Автосохранено: {os.path.basename(filepath)}")

            return True

        except KeyboardInterrupt:
            self.progress.stop()
            print("\n🛑 Генерация прервана пользователем")
            if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                self.conversation_history.pop()
            self.cleanup_memory()
            return False
        except Exception as e:
            self.progress.stop()
            print(f"\n❌ Ошибка генерации: {e}")
            if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                self.conversation_history.pop()
            return False

    # ---------- статистика ----------
    def show_stats(self):
        if self.start_time:
            duration = datetime.now() - self.start_time
            hours, remainder = divmod(duration.total_seconds(), 3600)
            minutes, seconds = divmod(remainder, 60)
            print(f"\n📈 Статистика сессии:")
            print(f"   🕐 Время работы: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")
            print(f"   💬 Сообщений: {self.message_count}")
            print(f"   📚 Размер истории: {len(self.conversation_history)}")

    # ---------- цикл чата ----------
    def interactive_chat(self):
        print("\n" + "=" * 60)
        print("🤖 PHI-3 MINI CHAT - АНАЛИЗ ДАННЫХ")
        print("=" * 60)
        print("💡 Поддержка: TXT, CSV, JSON файлы")
        print("💡 Ответ печатается по токенам (стриминг)")
        print("💡 Для прерывания генерации: Ctrl+C")
        print("💡 Введите сообщение или команду (/help для справки)")
        print("=" * 60)

        self.start_time = datetime.now()
        self.setup_interrupt_handler()

        try:
            while True:
                try:
                    user_input = input("\n👤 Вы: ").strip()
                except KeyboardInterrupt:
                    print("\n\n🛑 Прервано пользователем")
                    break
                except EOFError:
                    print("\n\n📋 Обнаружен конец ввода")
                    break

                if not user_input:
                    print("⚠️  Пожалуйста, введите сообщение")
                    continue

                command_result = self.process_command(user_input)
                if command_result == "exit":
                    break
                elif command_result is not None:
                    continue

                self.generate_response(user_input)
        except Exception as e:
            print(f"\n💥 Критическая ошибка: {e}")
        finally:
            self.show_stats()
            print("\n🧹 Освобождаем ресурсы...")
            self.cleanup_memory()

    def run(self):
        print("🚀 Запуск интерактивного чата с Phi-3 Mini")
        print("🔒 РЕЖИМ: ТОЛЬКО локальные файлы (без интернета)")
        print("📊 ПОДДЕРЖКА: CSV, JSON, TXT файлы")
        print("⏱️  СТРИМИНГ: ответ печатается по токенам")
        print("⏳ Инициализация... Это может занять несколько секунд")
        try:
            if self.load_local_model():
                print("✅ Модель готова к анализу данных!")
                self.interactive_chat()
            else:
                print("❌ Не удалось загрузить модель")
        except KeyboardInterrupt:
            print("\n\n🛑 Программа принудительно остановлена")
        except Exception as e:
            print(f"\n💥 Неожиданная ошибка: {e}")
        finally:
            print("\n✅ Работа завершена.")


def main():
    parser = argparse.ArgumentParser(description="Интерактивный чат с Phi-3-mini")
    parser.add_argument(
        "--project",
        default=None,
        help="Путь к папке проекта (где лежат models/ и data_files/). "
             "По умолчанию — папка, где лежит этот скрипт, или PHI3_PROJECT.",
    )
    args = parser.parse_args()

    project_path = resolve_project_path(args.project)
    print(f"📁 Папка проекта: {project_path}")

    chat = Phi3Chat(project_path)
    chat.run()


if __name__ == "__main__":
    main()
