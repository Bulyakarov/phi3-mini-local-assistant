"""
Автоматический установщик и настройщик Phi-3-mini
Проверяет все зависимости и устанавливает недостающие компоненты
"""

import sys
import subprocess
import os
import platform
from pathlib import Path
from huggingface_hub import snapshot_download
import os

class Colors:
    """ANSI цвета для красивого вывода"""
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_status(message, status="info"):
    """Красивый вывод статуса"""
    symbols = {
        "info": f"{Colors.BLUE}ℹ{Colors.RESET}",
        "success": f"{Colors.GREEN}✓{Colors.RESET}",
        "warning": f"{Colors.YELLOW}⚠{Colors.RESET}",
        "error": f"{Colors.RED}✗{Colors.RESET}",
        "progress": f"{Colors.YELLOW}⟳{Colors.RESET}"
    }
    print(f"{symbols.get(status, '')} {message}")

def run_command(command, check=True, capture=True):
    """Выполнение команды с обработкой ошибок"""
    try:
        if capture:
            result = subprocess.run(
                command,
                check=check,
                capture_output=True,
                text=True,
                shell=True
            )
            return result.stdout.strip()
        else:
            subprocess.run(command, check=check, shell=True)
            return True
    except subprocess.CalledProcessError as e:
        if check:
            print_status(f"Ошибка выполнения команды: {e}", "error")
        return None

def check_python_version():
    """Проверка версии Python"""
    print_status("Проверка версии Python...", "progress")
    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"
    
    if version.major >= 3 and version.minor >= 8:
        print_status(f"Python {version_str} - OK", "success")
        return True
    else:
        print_status(f"Python {version_str} - требуется версия 3.8+", "error")
        return False

def check_pip():
    """Проверка и обновление pip"""
    print_status("Проверка pip...", "progress")
    
    try:
        import pip
        print_status(f"pip установлен (версия {pip.__version__})", "success")
        
        print_status("Обновление pip...", "progress")
        run_command(f"{sys.executable} -m pip install --upgrade pip", capture=False)
        print_status("pip обновлён", "success")
        return True
    except ImportError:
        print_status("pip не найден", "error")
        return False

def check_package(package_name):
    """Проверка установлен ли пакет"""
    try:
        __import__(package_name)
        return True
    except ImportError:
        return False

def install_package(package_spec):
    """Установка пакета через pip"""
    print_status(f"Установка {package_spec}...", "progress")
    result = run_command(f"{sys.executable} -m pip install {package_spec}", capture=False)
    if result is not None:
        print_status(f"{package_spec} установлен", "success")
        return True
    else:
        print_status(f"Ошибка установки {package_spec}", "error")
        return False

def check_cuda():
    """Проверка доступности CUDA"""
    print_status("Проверка CUDA/GPU...", "progress")
    
    if not check_package('torch'):
        return None
    
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        print_status(f"CUDA доступна (версия {cuda_version})", "success")
        print_status(f"GPU: {gpu_name}", "success")
        return "cuda"
    else:
        print_status("CUDA не обнаружена, будет использоваться CPU", "warning")
        return "cpu"

def setup_project_directory(drive="X"):
    """Создание структуры проекта"""
    print_status(f"Настройка проекта на диске {drive}:...", "progress")
    
    project_path = Path(f"{drive}:/phi3-project")
    models_path = project_path / "models"
    scripts_path = project_path / "scripts"
    data_files_path = project_path / "data_files"
    
    try:
        project_path.mkdir(exist_ok=True)
        models_path.mkdir(exist_ok=True)
        scripts_path.mkdir(exist_ok=True)
        data_files_path.mkdir(exist_ok=True)
        
        print_status(f"Директория проекта: {project_path}", "success")
        print_status(f"Папка для данных: {data_files_path}", "success")
        return str(project_path), str(models_path), str(data_files_path)
    except Exception as e:
        print_status(f"Ошибка создания директории: {e}", "error")
        
        # Пробуем текущую директорию
        print_status("Использую текущую директорию...", "warning")
        current_path = Path.cwd() / "phi3-project"
        models_path = current_path / "models"
        data_files_path = current_path / "data_files"
        current_path.mkdir(exist_ok=True)
        models_path.mkdir(exist_ok=True)
        data_files_path.mkdir(exist_ok=True)
        return str(current_path), str(models_path), str(data_files_path)

def install_pytorch(device_type):
    """Установка PyTorch с правильной версией для GPU/CPU"""
    print_status("Установка PyTorch...", "progress")
    
    if device_type == "cuda":
        # Для GPU с CUDA
        install_cmd = f"{sys.executable} -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
    else:
        # Для CPU
        install_cmd = f"{sys.executable} -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu"
    
    result = run_command(install_cmd, capture=False)
    if result is not None:
        print_status("PyTorch установлен", "success")
        return True
    return False

def install_dependencies():
    """Установка всех необходимых зависимостей"""
    print_status("\n=== УСТАНОВКА ЗАВИСИМОСТЕЙ ===", "info")
    
    packages = {
        'torch': None,  # Устанавливается отдельно
        'transformers': 'transformers',
        'accelerate': 'accelerate',
        'sentencepiece': 'sentencepiece',
        'protobuf': 'protobuf'
    }
    
    # Проверяем и устанавливаем PyTorch
    if not check_package('torch'):
        device = check_cuda() if check_package('torch') else "cpu"
        install_pytorch(device)
    
    # Устанавливаем остальные пакеты
    for package_import, package_install in packages.items():
        if package_import == 'torch':
            continue
        
        if not check_package(package_import):
            print_status(f"{package_import} не найден", "warning")
            install_package(package_install)
        else:
            print_status(f"{package_import} уже установлен", "success")

    # Скачиваем Phi-3-mini

def download_phi3():
    model_path = r"X:\Phi3-project\models\phi3-mini"
    
    print("Скачивание Phi-3-mini...")
    snapshot_download(
        repo_id="microsoft/Phi-3-mini-4k-instruct",
        local_dir=model_path,
        local_dir_use_symlinks=False
    )
    print(f"Модель сохранена в: {model_path}")



def main():
    """Главная функция установщика"""
    print(f"\n{Colors.BOLD}{'='*60}")
    print("  АВТОМАТИЧЕСКИЙ УСТАНОВЩИК PHI-3-MINI")
    print(f"{'='*60}{Colors.RESET}\n")
    
    # 1. Проверка Python
    if not check_python_version():
        print_status("Пожалуйста, установите Python 3.8 или выше", "error")
        return
    
    # 2. Проверка pip
    if not check_pip():
        print_status("pip не найден. Установите pip и повторите попытку", "error")
        return
    
    # 3. Выбор диска
    print_status("\nВыберите диск для установки (по умолчанию X):", "info")
    drive = input("Введите букву диска (или Enter для X): ").strip().upper() or "X"
    
    # 4. Создание структуры проекта
    project_path, models_path, data_files_path = setup_project_directory(drive)
    
    # 5. Установка зависимостей
    install_dependencies()
    
    # 6. Проверка GPU
    device = check_cuda()
    
    #7. заливка модели 
    print(f"\n{Colors.YELLOW}Примечание: модель нейросети Phi-3-mini будет загружена из интернета (~7-8 GB){Colors.RESET}\n")
    print('')
    download_phi3()


    
    # 8. Финальная информация
    print(f"\n{Colors.GREEN}{Colors.BOLD}{'='*60}")
    print("  УСТАНОВКА ЗАВЕРШЕНА!")
    print(f"{'='*60}{Colors.RESET}\n")
    
    print_status(f"Проект создан в: {project_path}", "success")
    print_status(f"Модели будут сохранены в: {models_path}", "success")
    print_status(f"Клиентские файлы размещайте в: {data_files_path}", "success")
    
    #print(f"\n{Colors.BOLD}Следующие шаги:{Colors.RESET}")
    ##print(f"1. Запустите тест: {Colors.BLUE}python {test_file}{Colors.RESET}")
    #print(f"2. Запустите чат: {Colors.BLUE}python {chat_file}{Colors.RESET}")
    ##print(f"\n{Colors.YELLOW}Примечание: При первом запуске модель будет загружена из интернета (~7-8 GB){Colors.RESET}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print_status("\n\nУстановка прервана пользователем", "warning")
    except Exception as e:
        print_status(f"\n\nНепредвиденная ошибка: {e}", "error")
        import traceback
        traceback.print_exc()