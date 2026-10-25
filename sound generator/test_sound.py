import ctypes
import os
import sys

dll_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sound_generator.dll")
dll = ctypes.CDLL(dll_path)
dll.GenerateCharacterSounds.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
dll.GenerateCharacterSounds.restype = ctypes.c_int

def generate_sounds(character_name: str, output_dir: str = "sounds") -> int:
    os.makedirs(output_dir, exist_ok=True)
    result = dll.GenerateCharacterSounds(
        character_name.encode("utf-8"),
        output_dir.encode("utf-8"),
    )
    if result > 0:
        print(f"[OK] Сгенерировано {result} звуковых файлов в '{output_dir}'")
    else:
        print(f"[FAIL] Ошибка. Код: {result} (-1 параметры, -2 сеть, -3 не найдено)")
    return result

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "gorilla"
    generate_sounds(name)