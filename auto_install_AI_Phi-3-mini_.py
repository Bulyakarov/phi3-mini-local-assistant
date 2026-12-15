from pathlib import Path
import sys
import subprocess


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


def has_nvidia_gpu():
    """Проверка наличия NVIDIA GPU через nvidia-smi (без torch)"""
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=10
        )
        return result.returncode == 0
    except Exception:
        return False


def detect_cuda_index():
    """Перебирает индексы PyTorch и возвращает первый, где есть torch под текущий Python.
    Возвращает (tag, url) или (None, None)."""
    candidates = ["cu132", "cu128", "cu126", "cu121"]

    for tag in candidates:
        url = f"https://download.pytorch.org/whl/{tag}"
        print_status(f"Проверка индекса {tag}...", "progress")

        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--dry-run",
             "torch", "--index-url", url],
            capture_output=True, text=True
        )

        if result.returncode == 0:
            print_status(f"Индекс {tag} подходит", "success")
            return tag, url
        else:
            print_status(f"Индекс {tag} не подходит", "warning")

    return None, None


def check_cuda():
    """Проверка доступности CUDA. Возвращает 'cuda', 'cpu' или None (если torch не установлен)"""
    print_status("Проверка CUDA/GPU...", "progress")

    if not check_package('torch'):
        print_status("torch не установлен — проверка CUDA невозможна", "warning")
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

        print_status("Использую текущую директорию...", "warning")
        current_path = Path.cwd() / "phi3-project"
        models_path = current_path / "models"
        scripts_path = current_path / "scripts"
        data_files_path = current_path / "data_files"
        current_path.mkdir(exist_ok=True)
        models_path.mkdir(exist_ok=True)
        scripts_path.mkdir(exist_ok=True)
        data_files_path.mkdir(exist_ok=True)
        return str(current_path), str(models_path), str(data_files_path)


def install_pytorch(device_type):
    """Установка PyTorch. Для cuda — с автоподбором индекса."""
    print_status(f"Установка PyTorch ({device_type})...", "progress")

    if device_type == "cuda":
        tag, url = detect_cuda_index()
        if not url:
            print_status("Не найден CUDA-индекс с колёсами под ваш Python", "error")
            print_status("Ставлю CPU-версию как fallback", "warning")
            device_type = "cpu"
        else:
            print_status(f"Использую индекс {tag} ({url})", "info")

    if device_type == "cuda":
        install_cmd = (
            f"{sys.executable} -m pip install torch torchvision torchaudio "
            f"--index-url {url}"
        )
    else:
        install_cmd = (
            f"{sys.executable} -m pip install torch torchvision torchaudio "
            f"--index-url https://download.pytorch.org/whl/cpu"
        )

    result = run_command(install_cmd, capture=False)
    if result is not None:
        print_status("PyTorch установлен", "success")
        return True
    return False


def install_dependencies():
    """Установка всех необходимых зависимостей"""
    print_status("\n=== УСТАНОВКА ЗАВИСИМОСТЕЙ ===", "info")

    packages = {
        'transformers': 'transformers',
        'accelerate': 'accelerate',
        'sentencepiece': 'sentencepiece',
        'protobuf': 'protobuf',
        'huggingface_hub': 'huggingface_hub',
    }

    # --- PyTorch ---
    if not check_package('torch'):
        if has_nvidia_gpu():
            print_status("Обнаружена NVIDIA GPU — ставлю CUDA-версию PyTorch", "info")
            install_pytorch("cuda")
        else:
            print_status("NVIDIA GPU не обнаружена — ставлю CPU-версию PyTorch", "info")
            install_pytorch("cpu")
    else:
        print_status("torch уже установлен", "success")

    # --- Остальные пакеты ---
    for package_import, package_install in packages.items():
        if not check_package(package_import):
            print_status(f"{package_import} не найден", "warning")
            install_package(package_install)
        else:
            print_status(f"{package_import} уже установлен", "success")


def download_phi3(models_path):
    """Скачивание модели Phi-3-mini в указанную папку"""
    from huggingface_hub import snapshot_download

    model_path = str(Path(models_path) / "phi3-mini")
    print_status(f"Скачивание Phi-3-mini в {model_path}...", "progress")

    snapshot_download(
        repo_id="microsoft/Phi-3-mini-4k-instruct",
        local_dir=model_path,
    )
    print_status(f"Модель сохранена в: {model_path}", "success")
    return model_path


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
    drive = drive.rstrip(":").rstrip("\\").rstrip("/")

    # 4. Создание структуры проекта
    project_path, models_path, data_files_path = setup_project_directory(drive)

    # 5. Установка зависимостей
    install_dependencies()

    # 6. Проверка GPU (уже после установки torch)
    device = check_cuda()

    # 7. Заливка модели
    print(f"\n{Colors.YELLOW}Примечание: модель нейросети Phi-3-mini будет загружена из интернета (~7-8 GB){Colors.RESET}\n")
    download_phi3(models_path)

    # 8. Финальная информация
    print(f"\n{Colors.GREEN}{Colors.BOLD}{'='*60}")
    print("  УСТАНОВКА ЗАВЕРШЕНА!")
    print(f"{'='*60}{Colors.RESET}\n")

    print_status(f"Проект создан в: {project_path}", "success")
    print_status(f"Модели сохранены в: {models_path}", "success")
    print_status(f"Клиентские файлы размещайте в: {data_files_path}", "success")
    if device:
        print_status(f"Устройство для инференса: {device}", "info")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print_status("\n\nУстановка прервана пользователем", "warning")
    except Exception as e:
        print_status(f"\n\nНепредвиденная ошибка: {e}", "error")
        import traceback
        traceback.print_exc()
