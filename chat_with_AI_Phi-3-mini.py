# use_model.py - ИНТЕРАКТИВНЫЙ ЧАТ С PHI-3 MINI С ИНДИКАТОРОМ ПРОГРЕССА
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import os
import sys
import gc
import glob
import pandas as pd
import json
from datetime import datetime
import threading
import time
import signal

import os
from datetime import datetime


class Phi3Chat:

    # место расположения проекта
    project_pass=r"X:\Phi3-project"

    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.pipe = None
        self.conversation_history = []
        self.message_count = 0
        self.start_time = None

        #назначен 
        self.data_files_path = Phi3Chat.project_pass+r"\data_files"
        self.progress = ProgressIndicator()
        self.generation_interrupted = False

        self.auto_save = False  # Автосохранение по умолчанию выключено
        self.responses_folder = os.path.join(self.data_files_path, "responses")
        self.ensure_responses_directory()
    
    def ensure_responses_directory(self):
        """Создает папку для сохранения ответов если её нет"""
        if not os.path.exists(self.responses_folder):
            os.makedirs(self.responses_folder, exist_ok=True)
            print(f"📁 Создана папка для ответов: {self.responses_folder}")
    
    def generate_response_filename(self):
        """Генерирует имя файла с датой и временем"""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        return f"response_{timestamp}.txt"
    
    def save_response_to_file(self, user_query, assistant_response, filename=None):
        """
        Сохраняет диалог (вопрос + ответ) в текстовый файл
        
        Args:
            user_query: Вопрос пользователя
            assistant_response: Ответ ассистента
            filename: Имя файла (если None, генерируется автоматически)
        
        Returns:
            tuple: (success: bool, filepath: str, error: str)
        """
        try:
            if filename is None:
                filename = self.generate_response_filename()
            
            filepath = os.path.join(self.responses_folder, filename)
            
            # Формируем содержимое файла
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
            
            # Сохраняем файл
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return True, filepath, None
            
        except Exception as e:
            return False, None, str(e)
    
    def save_full_conversation(self, filename=None):
        """
        Сохраняет всю историю разговора
        
        Args:
            filename: Имя файла (если None, генерируется автоматически)
        
        Returns:
            tuple: (success: bool, filepath: str, error: str)
        """
        try:
            if not self.conversation_history:
                return False, None, "История разговора пуста"
            
            if filename is None:
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                filename = f"conversation_{timestamp}.txt"
            
            filepath = os.path.join(self.responses_folder, filename)
            
            # Формируем содержимое
            content = f"""{'='*70}
PHI-3 MINI - ПОЛНАЯ ИСТОРИЯ ДИАЛОГА
{'='*70}
Дата и время сохранения: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Количество сообщений: {len(self.conversation_history)}
{'='*70}

"""
            
            # Добавляем все сообщения
            for i, msg in enumerate(self.conversation_history, 1):
                role = "👤 ПОЛЬЗОВАТЕЛЬ" if msg["role"] == "user" else "🤖 PHI-3"
                content += f"{role} (сообщение #{i}):\n{'-'*70}\n{msg['content']}\n\n"
            
            content += f"""{'='*70}
Конец истории диалога
Сохранено: {filepath}
{'='*70}
"""
            
            # Сохраняем файл
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return True, filepath, None
            
        except Exception as e:
            return False, None, str(e)
    
    def process_save_command(self, user_input):
        """
        Обрабатывает команды сохранения
        
        Returns:
            str: Результат команды или None если это не команда сохранения
        """
        cmd = user_input.lower().strip()
        
        # Команда сохранения последнего ответа
        if cmd in ['/save', 'save', 'сохранить']:
            if len(self.conversation_history) < 2:
                print("⚠️  Нет ответов для сохранения")
                return "save"
            
            # Получаем последний вопрос и ответ
            last_messages = self.conversation_history[-2:]
            if len(last_messages) == 2 and last_messages[0]["role"] == "user" and last_messages[1]["role"] == "assistant":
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
        
        # Команда сохранения всей истории
        elif cmd in ['/saveall', 'saveall', 'сохранить всё']:
            success, filepath, error = self.save_full_conversation()
            
            if success:
                print(f"✅ История диалога сохранена: {filepath}")
            else:
                print(f"❌ Ошибка: {error}")
            
            return "saveall"
        
        # Команда переключения автосохранения
        elif cmd in ['/autosave', 'autosave', 'автосохранение']:
            self.auto_save = not self.auto_save
            status = "включено ✅" if self.auto_save else "выключено ❌"
            print(f"🔄 Автосохранение {status}")
            return "autosave"
        
        # Команда показа папки с ответами
        elif cmd in ['/responses', 'responses', 'ответы']:
            files = [f for f in os.listdir(self.responses_folder) if f.endswith('.txt')]
            
            if files:
                print(f"\n📂 Сохранённые ответы ({len(files)} файлов):")
                # Сортируем по дате (новые сверху)
                files.sort(reverse=True)
                for i, file in enumerate(files[:20], 1):  # Показываем последние 20
                    filepath = os.path.join(self.responses_folder, file)
                    size_kb = os.path.getsize(filepath) / 1024
                    mod_time = datetime.fromtimestamp(os.path.getmtime(filepath))
                    print(f"   {i}. {file} ({size_kb:.1f} KB) - {mod_time.strftime('%Y-%m-%d %H:%M')}")
                
                if len(files) > 20:
                    print(f"   ... и ещё {len(files) - 20} файлов")
            else:
                print(f"\n📂 Папка ответов пуста: {self.responses_folder}")
            
            return "responses"
        
        return None
        
    def setup_interrupt_handler(self):
        """Устанавливает обработчик прерывания"""
        def signal_handler(sig, frame):
            self.generation_interrupted = True
            print(f"\n\n🛑 Получен сигнал прерывания...")
            
        signal.signal(signal.SIGINT, signal_handler)
        
    def cleanup_memory(self):
        """Очистка памяти"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
    def ensure_data_files_directory(self):
        """Создает папку для файлов данных если ее нет"""
        if not os.path.exists(self.data_files_path):
            os.makedirs(self.data_files_path, exist_ok=True)
            print(f"📁 Создана папка для файлов данных: {self.data_files_path}")
        
    def get_available_files(self):
        """Возвращает список доступных файлов"""
        self.ensure_data_files_directory()
        supported_extensions = ['*.txt', '*.csv', '*.json']
        files = []
        
        for ext in supported_extensions:
            files.extend(glob.glob(os.path.join(self.data_files_path, ext)))
        
        return [os.path.basename(f) for f in files]
    
    def read_csv_file(self, filename, max_rows=50):
        """Читает и анализирует CSV файл"""
        try:
            filepath = os.path.join(self.data_files_path, filename)
            
            if not os.path.exists(filepath):
                return None, f"❌ Файл '{filename}' не найден"
            
            # Показываем прогресс чтения файла
            self.progress.start("Чтение CSV файла")
            
            # Читаем CSV файл
            df = pd.read_csv(filepath)
            
            # Базовая информация о данных
            info = {
                'filename': filename,
                'rows': len(df),
                'columns': len(df.columns),
                'columns_list': df.columns.tolist(),
                'data_types': df.dtypes.astype(str).to_dict(),
                'sample_data': df.head(max_rows) if len(df) > max_rows else df
            }
            
            # Статистика для числовых колонок
            numeric_stats = df.describe().to_dict() if len(df.select_dtypes(include=['number']).columns) > 0 else {}
            info['numeric_stats'] = numeric_stats
            
            # Информация о пропущенных значениях
            info['missing_values'] = df.isnull().sum().to_dict()
            
            self.progress.stop()
            return info, None
            
        except Exception as e:
            self.progress.stop()
            return None, f"❌ Ошибка чтения CSV файла: {e}"
    
    def read_text_file(self, filename, max_chars=8000):
        """Читает текстовый файл"""
        try:
            filepath = os.path.join(self.data_files_path, filename)
            
            if not os.path.exists(filepath):
                return None, f"❌ Файл '{filename}' не найден"
            
            self.progress.start("Чтение текстового файла")
            
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read().strip()
            
            if not content:
                self.progress.stop()
                return None, f"❌ Файл '{filename}' пуст"
            
            # Ограничиваем размер
            if len(content) > max_chars:
                content = content[:max_chars] + f"\n\n[Файл обрезан до {max_chars} символов]"
            
            self.progress.stop()
            return {'filename': filename, 'content': content, 'type': 'text'}, None
            
        except Exception as e:
            self.progress.stop()
            return None, f"❌ Ошибка чтения файла: {e}"
    
    def read_json_file(self, filename, max_items=50):
        """Читает JSON файл"""
        try:
            filepath = os.path.join(self.data_files_path, filename)
            
            if not os.path.exists(filepath):
                return None, f"❌ Файл '{filename}' не найден"
            
            self.progress.start("Чтение JSON файла")
            
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            info = {
                'filename': filename,
                'type': 'json',
                'structure': str(type(data))
            }
            
            # Анализ структуры JSON
            if isinstance(data, list):
                info['items_count'] = len(data)
                info['sample_items'] = data[:max_items] if len(data) > max_items else data
                if data and isinstance(data[0], dict):
                    info['keys'] = list(data[0].keys()) if data else []
            elif isinstance(data, dict):
                info['keys'] = list(data.keys())
                info['sample_data'] = {k: data[k] for k in list(data.keys())[:10]}
            
            self.progress.stop()
            return info, None
            
        except Exception as e:
            self.progress.stop()
            return None, f"❌ Ошибка чтения JSON файла: {e}"
    
    def process_file_command(self, user_input):
        """Обрабатывает команды связанные с файлами"""
        input_lower = user_input.lower()
        
        # Команда для показа списка файлов
        if any(cmd in input_lower for cmd in ['/files', '/файлы', 'список файлов']):
            files = self.get_available_files()
            if files:
                print(f"\n📂 Доступные файлы в {self.data_files_path}:")
                for i, file in enumerate(files, 1):
                    filepath = os.path.join(self.data_files_path, file)
                    size_kb = os.path.getsize(filepath) / 1024
                    file_ext = os.path.splitext(file)[1].upper()
                    print(f"   {i}. {file} ({size_kb:.1f} KB) [{file_ext}]")
            else:
                print(f"\n📂 Папка {self.data_files_path} пуста")
            return True
        
        # Поиск упоминаний файлов в запросе
        file_keywords = ['файл', 'file', 'txt', 'csv', 'json', 'документ', 'данные']
        if any(keyword in input_lower for keyword in file_keywords):
            import re
            # Ищем имена файлов в кавычках или просто с расширениями
            file_matches = re.findall(r'[\'\"]([^\'\"]+\.(?:txt|csv|json))[\'\"]', user_input)
            if not file_matches:
                file_matches = re.findall(r'(\S+\.(?:txt|csv|json))', user_input)
            
            if file_matches:
                filename = file_matches[0]
                file_ext = os.path.splitext(filename)[1].lower()
                
                print(f"📖 Обнаружен файл в запросе: {filename}")
                
                # Читаем файл в зависимости от расширения
                file_info = None
                error = None
                
                if file_ext == '.csv':
                    file_info, error = self.read_csv_file(filename)
                elif file_ext == '.json':
                    file_info, error = self.read_json_file(filename)
                else:  # .txt и другие
                    file_info, error = self.read_text_file(filename)
                
                if error:
                    print(error)
                    return False
                
                # Создаем промпт для анализа данных
                if file_ext == '.csv':
                    file_prompt = self._create_csv_analysis_prompt(file_info, user_input)
                elif file_ext == '.json':
                    file_prompt = self._create_json_analysis_prompt(file_info, user_input)
                else:
                    file_prompt = self._create_text_analysis_prompt(file_info, user_input)
                
                return file_prompt
        
        return None
    
    def _create_csv_analysis_prompt(self, file_info, user_input):
        """Создает промпт для анализа CSV файла"""
        df_sample = file_info['sample_data']
        
        prompt = f"""Пользователь предоставил CSV файл '{file_info['filename']}' и запрос: "{user_input}"

ИНФОРМАЦИЯ О ДАННЫХ:
- Размер данных: {file_info['rows']} строк, {file_info['columns']} колонок
- Колонки: {', '.join(file_info['columns_list'])}
- Типы данных: {json.dumps(file_info['data_types'], ensure_ascii=False)}

ПЕРВЫЕ {len(df_sample)} СТРОК ДАННЫХ:
{df_sample.to_string(max_rows=10, max_cols=10)}

СТАТИСТИКА ПО ЧИСЛОВЫМ ДАННЫМ:
{json.dumps(file_info.get('numeric_stats', {}), ensure_ascii=False, indent=2)}

ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ:
{json.dumps(file_info['missing_values'], ensure_ascii=False)}

Пожалуйста, проанализируй данные и ответь на запрос пользователя. Будь внимателен к типам данных и статистике."""
        
        return prompt
    
    def _create_json_analysis_prompt(self, file_info, user_input):
        """Создает промпт для анализа JSON файла"""
        prompt = f"""Пользователь предоставил JSON файл '{file_info['filename']}' и запрос: "{user_input}"

ИНФОРМАЦИЯ О СТРУКТУРЕ:
- Тип данных: {file_info['structure']}
{'- Количество элементов: ' + str(file_info.get('items_count', '')) if 'items_count' in file_info else ''}
{'- Ключи: ' + ', '.join(file_info.get('keys', [])) if 'keys' in file_info else ''}

ОБРАЗЕЦ ДАННЫХ:
{json.dumps(file_info.get('sample_data', file_info.get('sample_items', {})), ensure_ascii=False, indent=2)}

Пожалуйста, проанализируй структуру и содержимое JSON файла и ответь на запрос пользователя."""
        
        return prompt
    
    def _create_text_analysis_prompt(self, file_info, user_input):
        """Создает промпт для анализа текстового файла"""
        prompt = f"""Пользователь предоставил текстовый файл '{file_info['filename']}' и запрос: "{user_input}"

СОДЕРЖАНИЕ ФАЙЛА:
{file_info['content']}

Пожалуйста, проанализируй содержимое файла и ответь на запрос пользователя."""
        
        return prompt
    
    def load_local_model(self):
        """Загружает модель из локальной папки"""
        local_model_path = Phi3Chat.project_pass+ r"\models\phi3-mini"
        
        if not os.path.exists(local_model_path):
            print(f"❌ Ошибка: Папка с моделью не найдена: {local_model_path}")
            return False
        
        print(f"🔄 Загружаем модель из локальных файлов: {local_model_path}")
        self.progress.start("Загрузка модели")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                local_model_path,
                trust_remote_code=True,
                local_files_only=True
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self.model = AutoModelForCausalLM.from_pretrained(
                local_model_path,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                local_files_only=True,
                low_cpu_mem_usage=True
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
    
    def process_command(self, user_input):
        """Обрабатывает специальные команды"""
        cmd = user_input.lower().strip()
        
        # Сначала проверяем команды сохранения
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
            print("\n⚡ ИНДИКАТОР ПРОГРЕССА:")
            print("   Во время обработки показывается анимация")
            print("   Время обработки и подсказка для прерывания")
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
                    filepath = os.path.join(self.data_files_path, file)
                    size_kb = os.path.getsize(filepath) / 1024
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
    
    def generate_response(self, user_input):
        """Генерирует ответ модели с индикатором прогресса"""
        try:
            # Обрабатываем файловые команды
            file_result = self.process_file_command(user_input)
            
            if file_result is True:
                return True
            elif file_result:
                user_input = file_result
            
            # Добавляем сообщение в историю
            self.conversation_history.append({"role": "user", "content": user_input})
            self.message_count += 1
            
            print("🤖 Phi-3: ", end="", flush=True)
            
            # Формируем промпт
            prompt = self.tokenizer.apply_chat_template(
                self.conversation_history,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.model.device)
            
            # Запускаем индикатор прогресса
            self.progress.start("Генерация ответа")
            self.generation_interrupted = False
            
            # Генерируем ответ
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=1500,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                    num_return_sequences=1
                )
            
            # Останавливаем индикатор
            self.progress.stop()
            
            # Проверяем не было ли прерывания
            if self.generation_interrupted:
                print("🛑 Генерация прервана пользователем")
                if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                    self.conversation_history.pop()
                    self.message_count -= 1
                return False
            
            # Декодируем ответ
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            if response.startswith(prompt):
                response = response[len(prompt):].strip()
            
            print(response)
            
            self.conversation_history.append({"role": "assistant", "content": response})
                        # ДОБАВЬТЕ ЭТО ПОСЛЕ УСПЕШНОЙ ГЕНЕРАЦИИ ОТВЕТА:
            # (после строки: self.conversation_history.append({"role": "assistant", "content": response}))
            
            # Автосохранение если включено
            if self.auto_save and len(self.conversation_history) >= 2:
                last_messages = self.conversation_history[-2:]
                if len(last_messages) == 2 and last_messages[0]["role"] == "user":
                    user_query = last_messages[0]["content"]
                    assistant_response = last_messages[1]["content"]
                    
                    success, filepath, error = self.save_response_to_file(user_query, assistant_response)
                    if success:
                        print(f"\n💾 Автосохранено: {os.path.basename(filepath)}")
            
            return True
            

            self.message_count += 1
            
            return True
            
        except KeyboardInterrupt:
            self.progress.stop()
            print("\n🛑 Генерация прервана пользователем")
            if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                self.conversation_history.pop()
                self.message_count -= 1
            return False
            
        except Exception as e:
            self.progress.stop()
            print(f"\n❌ Ошибка генерации: {e}")
            if self.conversation_history and self.conversation_history[-1]["role"] == "user":
                self.conversation_history.pop()
                self.message_count -= 1
            return False
    
    def show_stats(self):
        """Показывает статистику сессии"""
        if self.start_time:
            duration = datetime.now() - self.start_time
            hours, remainder = divmod(duration.total_seconds(), 3600)
            minutes, seconds = divmod(remainder, 60)
            
            print(f"\n📈 Статистика сессии:")
            print(f"   🕐 Время работы: {int(hours):02d}:{int(minutes):02d}:{int(seconds):02d}")
            print(f"   💬 Сообщений: {self.message_count}")
            print(f"   📚 Размер истории: {len(self.conversation_history)}")
    
    def interactive_chat(self):
        """Основной цикл интерактивного чата"""
        
        print("\n" + "="*60)
        print("🤖 PHI-3 MINI CHAT - АНАЛИЗ ДАННЫХ")
        print("="*60)
        print("💡 Поддержка: TXT, CSV, JSON файлы")
        print("💡 Индикатор прогресса с временем обработки")
        print("💡 Для прерывания генерации: Ctrl+C")
        print("💡 Введите сообщение или команду (/help для справки)")
        print("="*60)
        
        self.ensure_data_files_directory()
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
        """Запуск чата"""
        print("🚀 Запуск интерактивного чата с Phi-3 Mini")
        print("🔒 РЕЖИМ: ТОЛЬКО локальные файлы (без интернета)")
        print("📊 ПОДДЕРЖКА: CSV, JSON, TXT файлы")
        print("⏱️  ИНДИКАТОР: прогресс и время обработки")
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


class ProgressIndicator:
    def __init__(self):
        self.is_running = False
        self.thread = None
        self.start_time = None
        self.spinner_chars = ['⣾', '⣽', '⣻', '⢿', '⡿', '⣟', '⣯', '⣷']
        self.current_spinner = 0
        
    def start(self, message="Обработка"):
        """Запускает индикатор прогресса"""
        if self.is_running:
            return
            
        self.is_running = True
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._animate, args=(message,))
        self.thread.daemon = True
        self.thread.start()
        
    def stop(self):
        """Останавливает индикатор прогресса"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=1)
        # Очищаем строку
        print('\r' + ' ' * 100 + '\r', end='', flush=True)
        
    def _animate(self, message):
        """Анимация индикатора прогресса"""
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



def main():
    """Основная функция"""
    chat = Phi3Chat()
    chat.run()



if __name__ == "__main__":
    main()