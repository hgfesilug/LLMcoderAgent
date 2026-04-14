#!/usr/bin/env python3
"""
LLMchatCLI (Coder Agent Version) - Beta 1.3
- Добавлены команды /threads, /batch, /flash для управления производительностью
- Настройки сохраняются в config.json
- Исправлено лишнее "Хорошо" после выполнения инструмента (теперь не вызываем модель повторно)
"""

import os
import sys
import json
import signal
import time
import re
from pathlib import Path
from llama_cpp import Llama
from colorama import init, Fore, Style

init(autoreset=True)

stop_generation = False
generation_active = False
workspace_path = Path.cwd()

CONFIG_DIR = Path.home() / ".llm_chat"
CONFIG_FILE = CONFIG_DIR / "config.json"
WORKSPACES_FILE = CONFIG_DIR / "workspaces.json"

def setup_directories():
    CONFIG_DIR.mkdir(exist_ok=True)

def load_config():
    default = {
        "models": [], "scan_folder": None, "last_model": None,
        "temperature": 0.3, "context_size": 4096, "max_tokens": 2048,
        "n_threads": os.cpu_count(),   # новые параметры
        "batch_size": 512,
        "flash_attn": True
    }
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                for k, v in default.items():
                    cfg.setdefault(k, v)
                return cfg
        except:
            return default
    return default

def save_config(cfg):
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

def load_workspaces():
    if WORKSPACES_FILE.exists():
        try:
            with open(WORKSPACES_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("workspaces", [])
        except:
            return []
    return []

def save_workspace(path):
    workspaces = load_workspaces()
    str_path = str(Path(path).resolve())
    if str_path in workspaces:
        workspaces.remove(str_path)
    workspaces.insert(0, str_path)
    workspaces = workspaces[:10]
    with open(WORKSPACES_FILE, 'w', encoding='utf-8') as f:
        json.dump({"workspaces": workspaces}, f, ensure_ascii=False, indent=2)

def get_all_available_models():
    cfg = load_config()
    models = []
    if cfg.get("scan_folder"):
        scan = Path(cfg["scan_folder"])
        if scan.exists():
            models.extend([str(p) for p in scan.rglob("*.gguf")])
    models.extend(cfg.get("models", []))
    return list(dict.fromkeys(models))

def add_model_to_config(path):
    cfg = load_config()
    if path not in cfg["models"]:
        cfg["models"].append(path)
    cfg["last_model"] = path
    save_config(cfg)

def cleanup_missing_models():
    cfg = load_config()
    cfg["models"] = [p for p in cfg["models"] if Path(p).exists()]
    save_config(cfg)

class WorkspaceTools:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        if not self.workspace.exists():
            raise ValueError(f"Рабочая папка {workspace} не существует")

    def _resolve(self, rel_path):
        full = (self.workspace / rel_path).resolve()
        if self.workspace not in full.parents and full != self.workspace:
            raise PermissionError(f"Доступ к {full} запрещён")
        return full

    def read_file(self, path):
        full = self._resolve(path)
        if not full.is_file():
            return f"❌ Файл не найден: {path}"
        try:
            with open(full, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            return f"❌ Не удалось прочитать (бинарный): {path}"
        except Exception as e:
            return f"❌ Ошибка: {e}"

    def write_file(self, path, content):
        full = self._resolve(path)
        try:
            full.parent.mkdir(parents=True, exist_ok=True)
            with open(full, 'w', encoding='utf-8') as f:
                f.write(content)
            return f"✅ Файл {path} записан"
        except Exception as e:
            return f"❌ Ошибка записи: {e}"

    def edit_file(self, path, old_string, new_string):
        full = self._resolve(path)
        if not full.is_file():
            return f"❌ Файл не найден: {path}"
        try:
            with open(full, 'r', encoding='utf-8') as f:
                content = f.read()
            if old_string not in content:
                return f"❌ Строка для замены не найдена"
            new_content = content.replace(old_string, new_string, 1)
            with open(full, 'w', encoding='utf-8') as f:
                f.write(new_content)
            return f"✅ Файл {path} изменён"
        except Exception as e:
            return f"❌ Ошибка: {e}"

    def list_dir(self, path="."):
        full = self._resolve(path)
        if not full.is_dir():
            return f"❌ Не директория: {path}"
        try:
            items = list(full.iterdir())
            if not items:
                return "(пусто)"
            lines = []
            for item in items:
                prefix = "📁 " if item.is_dir() else "📄 "
                lines.append(prefix + item.name)
            return "\n".join(lines)
        except Exception as e:
            return f"❌ Ошибка: {e}"

def parse_tool_calls(text):
    pattern = r'<tool\s+name=["\']([^"\']+)["\']>(.*?)</tool>'
    matches = re.findall(pattern, text, re.DOTALL)
    return [(name.strip(), arg.strip()) for name, arg in matches]

def execute_tool(tools, tool_name, arg):
    if tool_name == "read_file":
        return tools.read_file(arg)
    elif tool_name == "write_file":
        lines = arg.split('\n', 1)
        if len(lines) < 2:
            return "❌ Неверный формат write_file: путь и содержимое через \\n"
        return tools.write_file(lines[0], lines[1])
    elif tool_name == "edit_file":
        parts = arg.split('\n', 2)
        if len(parts) < 3:
            return "❌ Неверный формат edit_file: путь, old_string, new_string через \\n"
        path, old, new = parts[0], parts[1], parts[2]
        return tools.edit_file(path, old, new)
    elif tool_name == "list_dir":
        return tools.list_dir(arg if arg else ".")
    else:
        return f"❌ Неизвестный инструмент: {tool_name}"

def print_colored(text, color=Fore.WHITE, end='\n'):
    print(color + text + Style.RESET_ALL, end=end)

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def signal_handler(sig, frame):
    global stop_generation, generation_active
    if generation_active:
        stop_generation = True
        print_colored("\n⏹️  Останавливаю генерацию...", Fore.YELLOW)
    else:
        print_colored("\nДля выхода используйте /exit", Fore.YELLOW)

def reload_model(model, model_path, cfg):
    """Перезагружает модель с текущими настройками из конфига"""
    try:
        new_model = Llama(
            model_path=model_path,
            n_ctx=cfg.get("context_size", 4096),
            n_threads=cfg.get("n_threads", os.cpu_count()),
            n_batch=cfg.get("batch_size", 512),
            flash_attn=cfg.get("flash_attn", True),
            n_gpu_layers=0,   # CPU only
            verbose=False
        )
        model.model = new_model
        return True
    except Exception as e:
        print_colored(f"❌ Ошибка перезагрузки модели: {e}", Fore.RED)
        return False

def agent_loop(model, model_path):
    global workspace_path, stop_generation, generation_active

    cfg = load_config()
    tools = WorkspaceTools(workspace_path)

    agent_system_prompt = """Ты — агент для работы с файлами. Правила:

1. Если пользователь просит ИЗМЕНИТЬ существующий файл, сначала прочитай его через <tool name="read_file">путь</tool>. После получения содержимого используй <tool name="edit_file">путь
старая_строка
новая_строка</tool>.

2. Если пользователь просит СОЗДАТЬ новый файл — используй write_file.

3. НЕ используй read_file или list_dir после write_file без явной просьбы.

4. Пример добавления операции: прочитай файл, затем замени нужный фрагмент.

5. Не пиши лишних объяснений. Только теги, когда они нужны."""
    messages = [{"role": "system", "content": agent_system_prompt}]

    print_colored("\n" + "="*60, Fore.CYAN)
    print_colored("🤖 LLMchatCLI (Coder Agent Version) Beta 1.3", Fore.MAGENTA)
    print_colored(f"📁 Рабочая папка: {workspace_path}", Fore.CYAN)
    print_colored(f"🧵 Потоков CPU: {cfg.get('n_threads', os.cpu_count())}", Fore.CYAN)
    print_colored(f"📦 Batch size: {cfg.get('batch_size', 512)}", Fore.CYAN)
    print_colored(f"🔥 Flash Attention: {cfg.get('flash_attn', True)}", Fore.CYAN)
    print_colored("🧠 Режим агента: ВКЛЮЧЕН", Fore.GREEN)
    print_colored("Команды:", Fore.YELLOW)
    print_colored("  /exit, /clear, /reset", Fore.YELLOW)
    print_colored("  /workspace [путь]", Fore.CYAN)
    print_colored("  /tools", Fore.CYAN)
    print_colored("  /temperature [знач]", Fore.YELLOW)
    print_colored("  /context_size [знач]", Fore.YELLOW)
    print_colored("  /max_tokens [знач]", Fore.YELLOW)
    print_colored("  /threads [число]      - кол-во потоков CPU", Fore.CYAN)
    print_colored("  /batch [число]        - размер батча", Fore.CYAN)
    print_colored("  /flash [on/off]       - Flash Attention", Fore.CYAN)
    print_colored("="*60 + "\n", Fore.CYAN)

    last_error = None
    error_repeat_count = 0

    while True:
        try:
            user_input = input(Fore.BLUE + "Вы: " + Style.RESET_ALL).strip()
            if not user_input:
                continue

            if user_input.startswith('/'):
                parts = user_input.split(maxsplit=1)
                cmd = parts[0].lower()
                args = parts[1] if len(parts) > 1 else ""

                if cmd == '/exit':
                    break
                elif cmd == '/clear':
                    clear_screen()
                    continue
                elif cmd == '/reset':
                    messages = [{"role": "system", "content": agent_system_prompt}]
                    print_colored("🔄 История сброшена", Fore.YELLOW)
                    continue
                elif cmd == '/workspace':
                    if not args:
                        print_colored(f"Текущая рабочая папка: {workspace_path}", Fore.CYAN)
                    else:
                        new_path = Path(args).resolve()
                        if new_path.is_dir():
                            workspace_path = new_path
                            tools = WorkspaceTools(workspace_path)
                            save_workspace(workspace_path)
                            print_colored(f"✅ Рабочая папка изменена на {workspace_path}", Fore.GREEN)
                        else:
                            print_colored(f"❌ Папка не существует: {args}", Fore.RED)
                    continue
                elif cmd == '/tools':
                    print_colored("\n🔧 Инструменты:", Fore.CYAN)
                    print_colored("  read_file   <путь>", Fore.WHITE)
                    print_colored("  write_file  <путь>\\n<содержимое>", Fore.WHITE)
                    print_colored("  edit_file   <путь>\\n<старое>\\n<новое>", Fore.WHITE)
                    print_colored("  list_dir    [путь]", Fore.WHITE)
                    continue
                elif cmd == '/temperature':
                    if not args:
                        print_colored(f"🌡️ Температура: {cfg.get('temperature', 0.3)}", Fore.CYAN)
                    else:
                        try:
                            val = float(args)
                            cfg['temperature'] = val
                            save_config(cfg)
                            print_colored(f"✅ Температура: {val}", Fore.GREEN)
                        except:
                            print_colored("❌ Введите число", Fore.RED)
                    continue
                elif cmd == '/context_size':
                    if not args:
                        print_colored(f"📏 Контекст: {cfg.get('context_size', 4096)}", Fore.CYAN)
                    else:
                        try:
                            val = int(args)
                            if val < 512:
                                print_colored("❌ Не меньше 512", Fore.RED)
                            else:
                                cfg['context_size'] = val
                                save_config(cfg)
                                print_colored(f"🔄 Перезагрузка модели с контекстом {val}...", Fore.YELLOW)
                                if reload_model(model, model_path, cfg):
                                    messages = [{"role": "system", "content": agent_system_prompt}]
                                    print_colored("✅ Модель перезагружена", Fore.GREEN)
                                else:
                                    print_colored("❌ Ошибка перезагрузки", Fore.RED)
                        except:
                            print_colored("❌ Введите число", Fore.RED)
                    continue
                elif cmd == '/max_tokens':
                    if not args:
                        print_colored(f"📏 Лимит токенов: {cfg.get('max_tokens', 2048)}", Fore.CYAN)
                    else:
                        try:
                            val = int(args)
                            if val < 64:
                                print_colored("❌ Не меньше 64", Fore.RED)
                            else:
                                cfg['max_tokens'] = val
                                save_config(cfg)
                                print_colored(f"✅ Лимит: {val}", Fore.GREEN)
                        except:
                            print_colored("❌ Введите число", Fore.RED)
                    continue
                elif cmd == '/threads':
                    if not args:
                        print_colored(f"🧵 Текущее количество потоков CPU: {cfg.get('n_threads', os.cpu_count())}", Fore.CYAN)
                    else:
                        try:
                            val = int(args)
                            if val < 1:
                                print_colored("❌ Количество потоков не может быть меньше 1", Fore.RED)
                            else:
                                cfg['n_threads'] = val
                                save_config(cfg)
                                print_colored(f"🔄 Перезагрузка модели с {val} потоками...", Fore.YELLOW)
                                if reload_model(model, model_path, cfg):
                                    messages = [{"role": "system", "content": agent_system_prompt}]
                                    print_colored("✅ Модель перезагружена", Fore.GREEN)
                                else:
                                    print_colored("❌ Ошибка перезагрузки", Fore.RED)
                        except:
                            print_colored("❌ Введите целое число", Fore.RED)
                    continue
                elif cmd == '/batch':
                    if not args:
                        print_colored(f"📦 Текущий размер батча: {cfg.get('batch_size', 512)}", Fore.CYAN)
                    else:
                        try:
                            val = int(args)
                            if val < 1:
                                print_colored("❌ Размер батча не может быть меньше 1", Fore.RED)
                            else:
                                cfg['batch_size'] = val
                                save_config(cfg)
                                print_colored(f"🔄 Перезагрузка модели с размером батча {val}...", Fore.YELLOW)
                                if reload_model(model, model_path, cfg):
                                    messages = [{"role": "system", "content": agent_system_prompt}]
                                    print_colored("✅ Модель перезагружена", Fore.GREEN)
                                else:
                                    print_colored("❌ Ошибка перезагрузки", Fore.RED)
                        except:
                            print_colored("❌ Введите целое число", Fore.RED)
                    continue
                elif cmd == '/flash':
                    if not args:
                        print_colored(f"🔥 Flash Attention: {cfg.get('flash_attn', True)}", Fore.CYAN)
                    else:
                        if args.lower() == 'on':
                            cfg['flash_attn'] = True
                            save_config(cfg)
                            print_colored("🔄 Перезагрузка модели с Flash Attention ON...", Fore.YELLOW)
                            if reload_model(model, model_path, cfg):
                                messages = [{"role": "system", "content": agent_system_prompt}]
                                print_colored("✅ Модель перезагружена", Fore.GREEN)
                            else:
                                print_colored("❌ Ошибка перезагрузки", Fore.RED)
                        elif args.lower() == 'off':
                            cfg['flash_attn'] = False
                            save_config(cfg)
                            print_colored("🔄 Перезагрузка модели с Flash Attention OFF...", Fore.YELLOW)
                            if reload_model(model, model_path, cfg):
                                messages = [{"role": "system", "content": agent_system_prompt}]
                                print_colored("✅ Модель перезагружена", Fore.GREEN)
                            else:
                                print_colored("❌ Ошибка перезагрузки", Fore.RED)
                        else:
                            print_colored("❌ Используйте on или off", Fore.RED)
                    continue
                else:
                    print_colored(f"❌ Неизвестная команда: {cmd}", Fore.RED)
                    continue

            # Обычный запрос пользователя
            messages.append({"role": "user", "content": user_input})
            print_colored("Модель: ", Fore.GREEN, end='')
            sys.stdout.flush()

            stop_generation = False
            generation_active = True
            start_time = time.time()
            full_response = ""

            try:
                stream = model.model.create_chat_completion(
                    messages=messages,
                    temperature=cfg.get('temperature', 0.3),
                    max_tokens=cfg.get('max_tokens', 2048),
                    stream=True
                )
                for chunk in stream:
                    if stop_generation:
                        break
                    if 'choices' in chunk and len(chunk['choices']) > 0:
                        delta = chunk['choices'][0].get('delta', {})
                        content = delta.get('content', '')
                        full_response += content
                        print(content, end='', flush=True)
                print()
                generation_active = False

                if not full_response:
                    messages.pop()  # удаляем пустой ответ
                    continue

                messages.append({"role": "assistant", "content": full_response})

                elapsed = time.time() - start_time
                if elapsed > 0.5 and len(full_response) > 100:
                    approx_tokens = len(full_response.split()) * 1.33
                    speed = approx_tokens / elapsed
                    print_colored(f"⚡ {speed:.1f} токенов/сек", Fore.CYAN)

                # Обработка тегов (выполняем только первый, и не вызываем модель повторно)
                tool_calls = parse_tool_calls(full_response)
                if tool_calls:
                    tool_name, arg = tool_calls[0]
                    print_colored(f"\n🔧 Вызов: {tool_name}", Fore.MAGENTA)
                    result = execute_tool(tools, tool_name, arg)
                    print_colored(f"📦 Результат:\n{result}", Fore.CYAN)

                    # Детектор зацикливания
                    if result.startswith("❌"):
                        if last_error == result:
                            error_repeat_count += 1
                            if error_repeat_count >= 2:
                                print_colored("⚠️ Обнаружено зацикливание. Прерываю.", Fore.RED)
                                last_error = None
                                error_repeat_count = 0
                                continue
                        else:
                            last_error = result
                            error_repeat_count = 1
                    else:
                        last_error = None
                        error_repeat_count = 0

                    # Добавляем результат в историю, но НЕ вызываем модель повторно
                    messages.append({"role": "user", "content": f"Результат выполнения {tool_name}:\n{result}"})
                else:
                    last_error = None
                    error_repeat_count = 0

            except KeyboardInterrupt:
                if not stop_generation:
                    print_colored("\n⏹️ Генерация прервана", Fore.YELLOW)
                if full_response:
                    messages.append({"role": "assistant", "content": full_response})
                else:
                    messages.pop()
            finally:
                generation_active = False
                stop_generation = False

        except KeyboardInterrupt:
            print_colored("\n🛑 Для выхода используйте /exit", Fore.YELLOW)
            continue
        except Exception as e:
            print_colored(f"\n⚠️ Ошибка: {e}", Fore.RED)
            generation_active = False
            stop_generation = False

def select_model():
    cleanup_missing_models()
    all_models = get_all_available_models()
    if not all_models:
        print_colored("❌ Нет моделей. Укажите путь к .gguf в ~/.llm_chat/config.json", Fore.RED)
        return None
    print_colored("\n📚 Доступные модели:", Fore.CYAN)
    for i, mp in enumerate(all_models, 1):
        print_colored(f"  {i}. {Path(mp).name}", Fore.WHITE)
    while True:
        choice = input(Fore.YELLOW + "Выберите номер (0 для выхода): " + Style.RESET_ALL).strip()
        if choice == '0':
            return None
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(all_models):
                return all_models[idx]
            else:
                print_colored("❌ Неверный номер", Fore.RED)
        except:
            print_colored("❌ Введите число", Fore.RED)

def select_workspace():
    workspaces = load_workspaces()
    if workspaces:
        print_colored("\n📁 Последние рабочие папки:", Fore.CYAN)
        for i, ws in enumerate(workspaces, 1):
            print_colored(f"  {i}. {ws}", Fore.WHITE)
        print_colored("  0. Ввести новую папку", Fore.YELLOW)
        choice = input(Fore.YELLOW + "Выберите номер (0 для новой): " + Style.RESET_ALL).strip()
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(workspaces):
                return Path(workspaces[idx-1])
    default_ws = Path.cwd()
    ws_input = input(Fore.YELLOW + f"Введите рабочую папку (Enter для {default_ws}): " + Style.RESET_ALL).strip()
    if ws_input:
        ws_path = Path(ws_input).resolve()
        if ws_path.is_dir():
            save_workspace(ws_path)
            return ws_path
        else:
            print_colored(f"⚠️ Папка {ws_input} не существует, использую текущую", Fore.YELLOW)
            save_workspace(default_ws)
            return default_ws
    else:
        save_workspace(default_ws)
        return default_ws

def main():
    setup_directories()
    signal.signal(signal.SIGINT, signal_handler)
    clear_screen()

    print_colored("="*60, Fore.CYAN)
    print_colored("🤖 LLMchatCLI (Coder Agent Version) Beta 1.3", Fore.MAGENTA)
    print_colored("="*60, Fore.CYAN)

    model_path = select_model()
    if not model_path:
        return

    cfg = load_config()
    context = cfg.get("context_size", 4096)
    n_threads = cfg.get("n_threads", os.cpu_count())
    batch_size = cfg.get("batch_size", 512)
    flash_attn = cfg.get("flash_attn", True)

    print_colored(f"🔄 Загрузка модели {Path(model_path).name}...", Fore.YELLOW)
    print_colored(f"   🧵 Потоков CPU: {n_threads}", Fore.CYAN)
    print_colored(f"   📦 Batch size: {batch_size}", Fore.CYAN)
    print_colored(f"   🔥 Flash Attention: {flash_attn}", Fore.CYAN)
    try:
        model = Llama(
            model_path=model_path,
            n_ctx=context,
            n_threads=n_threads,
            n_batch=batch_size,
            flash_attn=flash_attn,
            n_gpu_layers=0,   # CPU only
            verbose=False
        )
        print_colored("✅ Модель загружена", Fore.GREEN)
    except Exception as e:
        print_colored(f"❌ Ошибка: {e}", Fore.RED)
        return

    global workspace_path
    workspace_path = select_workspace()

    class Wrapper:
        def __init__(self, m):
            self.model = m
    wrapped = Wrapper(model)
    agent_loop(wrapped, model_path)

if __name__ == "__main__":
    main()
