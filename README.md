<div align="center">

<img src="docs/hero.jpg" alt="AI Combat" width="100%">

# AI Combat

**Платформенный файтинг, бойцов для которого генерируют нейросети прямо на твоём компьютере.**

Напиши «Шрек», «Наполеон» или «кот в сапогах», и через ~15 минут он выйдет на арену:
со своими анимациями, спецприёмами, ультой, голосом и мемом.

[![Скачать](https://img.shields.io/github/v/release/Den-Industries/ai_combat?label=%D0%A1%D0%BA%D0%B0%D1%87%D0%B0%D1%82%D1%8C&style=for-the-badge&color=ffdc5c&labelColor=0c0e18)](https://github.com/Den-Industries/ai_combat/releases/latest)

![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0c0e18?style=flat-square&logo=windows)
![Python](https://img.shields.io/badge/Python-3.13-0c0e18?style=flat-square&logo=python)
![SDXL](https://img.shields.io/badge/SDXL-ComfyUI-0c0e18?style=flat-square)
![Ollama](https://img.shields.io/badge/LLM-Ollama-0c0e18?style=flat-square)
![pygame](https://img.shields.io/badge/game-pygame-0c0e18?style=flat-square)

<img src="docs/trailer.gif" alt="Трейлер" width="640">

</div>

---

## Что это

Smash-подобный файтинг на двоих: урон копится в процентах, и чем их больше, тем дальше улетаешь от удара.
Вылетел за край арены — минус жизнь, боец разлетается рэгдоллом. Играть можно вдвоём за одной клавиатурой,
против компьютера или на геймпадах.

Главное — бойцы. Их не рисовал художник: всё, от стойки до крика ульты, делает конвейер из нейросетей,
который работает локально, без облачных API и ключей.

<div align="center">
<img src="docs/fight.jpg" alt="Бой Шрека и Кота в сапогах" width="100%">
<sub>Шрек против Кота в сапогах на арене, которую нейросеть придумала и нарисовала для этой пары</sub>
</div>

## Бойцы

В релизе 14 готовых бойцов. Новых можно делать сколько угодно: на экране выбора жми «+» и пиши, кто это,
на любом языке. Оба игрока выбирают бойцов, и все новые рисуются за один заход.

<div align="center"><img src="docs/roster.png" alt="Готовые бойцы" width="100%"></div>

## Как рождается боец

<div align="center"><img src="docs/pipeline.png" alt="Конвейер на примере Шрека" width="100%"></div>

```mermaid
flowchart LR
    A["«Шрек»"] --> B["LLM: Википедия,<br/>описание, приёмы,<br/>ульта, фраза"]
    A --> C["Поиск фото<br/>SearXNG"]
    C --> D["VLM: что надето"]
    B --> E["SDXL + ControlNet<br/>+ IP-Adapter:<br/>референс"]
    D --> E
    E --> F["Портрет, спецприёмы,<br/>снаряд"]
    E --> G["17 анимаций<br/>по скелетам поз"]
    E --> H["Рэгдолл"]
    B --> I["Голос Piper,<br/>мем, звуки"]
    F & G & H & I --> J["Пакет бойца"]
    J --> K["Арена пары"]
```

1. **План.** Языковая модель (Qwen 2.5 в Ollama) читает Википедию, решает, человек это или нет, придумывает
   ульту, четыре спецприёма, снаряд и фразу. Фото ищутся через локальный SearXNG, а маленькая визуальная модель
   читает с них, что надето.
2. **Референс.** SDXL рисует бойца в стойке по скелету позы, глядя на фото через IP-Adapter. Реальным людям
   лицо дорисовывается по фото через InstantID.
3. **Всё остальное.** Портрет, спецприёмы, снаряд, листы анимаций (каждый лист — одна генерация всех кадров по
   картам глубины поз), рэгдолл из T-позы, голос, звуки. Фон вырезает BiRefNet.

Принцип конвейера: он не перерисовывает «пока не получится». Всё решается до генерации — позами, договором
о цветах, начальными картинками. Подробности в [sprite_forge/README.md](sprite_forge/README.md).

<div align="center">
<img src="docs/arenas.png" alt="Арены" width="100%">
<sub>Арены: LLM придумывает место для каждой пары бойцов, SDXL его рисует</sub>
</div>

## Установка

1. Скачай `AI_Combat.zip` из [последнего релиза](https://github.com/Den-Industries/ai_combat/releases/latest)
   и распакуй туда, где много места, например в `D:\Games\AI_Combat`.
2. Запусти **`install.bat`**. Он сам скачает Python, ComfyUI, нейросети и Ollama.
   Это от получаса до нескольких часов, смотря какой интернет. Если загрузка оборвётся, запусти его ещё раз:
   скачанное не пропадёт.
3. Играй через ярлык **AI Combat** на рабочем столе или `play.bat`.

### Что нужно

| | |
| --- | --- |
| Система | Windows 10 / 11, 64 бита, 16 ГБ оперативной памяти |
| Видеокарта | NVIDIA от 6 ГБ видеопамяти, чтобы создавать бойцов. Без неё ставится только игра, и играть можно готовыми бойцами |
| Место | ~45 ГБ на диске с игрой и ~8 ГБ на диске C (языковые модели) |
| Время на бойца | ~14 минут на RTX 4050 Laptop |

## Управление

| | Игрок 1 | Игрок 2 | Геймпад |
| --- | --- | --- | --- |
| Ходить / прыжок | `A` `D` / `W` | стрелки | стик, `A` |
| Удар, спецприём | `F`, `G` | `K`, `L` (или `Num1`, `Num2`) | `X`, `B` |
| Щит, ульта | `H`, `R` | `J`, `I` (или `Num3`, `Num0`) | `LB`/`RB`, `Y` |

Удар и спецприём зависят от направления: нейтральный спецприём — снаряд, вбок — рывок, вверх — взлёт обратно
на арену, вниз — удар по земле с волной. `Esc` — пауза, `F1` — управление.

## Для разработчиков

```bat
git clone https://github.com/Den-Industries/ai_combat
cd ai_combat
install.bat          :: всё окружение: ComfyUI, библиотеки, модели, Ollama
play.bat             :: игра
make_package.bat     :: dist\AI_Combat.zip — архив для релиза
```

В git лежат только код, планы бойцов и их утверждённые референсы. Готовые бойцы (сотни кадров) приходят
в архиве релиза, а SearXNG — только в нём: без него фото ищутся в Википедии и Openverse.

Конвейер можно запускать и без игры:

```bash
cd sprite_forge
PY=../ComfyUI_windows_portable/python_embeded/python.exe
$PY forge.py "Шрек" --seed 4242                 # один боец -> characters/<slug>/
$PY forge.py --roster roster.json --only pikachu  # набор
$PY arena.py shrek kot_v_sapogah                  # арена пары
$PY test_forge.py                                 # быстрые тесты (без ComfyUI и LLM)
```

```
├── install.bat, play.bat, make_package.bat
├── setup/              установщик (install.ps1), сборка архива, зависимости
├── sprite_forge/       игра (game.py) и конвейер (forge.py и всё вокруг)
│   ├── characters/     бойцы: plan.json + референс в git, остальное в релизе
│   ├── arenas/         арены пар
│   └── sfx/            общие звуки (Kenney, CC0)
├── searxng_cfg/        настройки локального поиска фото
└── docs/               картинки для этого README
```

## Благодарности

[ComfyUI](https://github.com/Comfy-Org/ComfyUI) ·
[SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) ·
[xinsir ControlNet](https://huggingface.co/xinsir) ·
[IP-Adapter](https://github.com/cubiq/ComfyUI_IPAdapter_plus) ·
[InstantID](https://github.com/cubiq/ComfyUI_InstantID) ·
[pixel-art-xl](https://huggingface.co/nerijs/pixel-art-xl) ·
[BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) ·
[DWPose](https://huggingface.co/yzd-v/DWPose) ·
[Ollama](https://ollama.com) + [Qwen 2.5](https://huggingface.co/Qwen) ·
[Piper](https://github.com/rhasspy/piper) ·
[SearXNG](https://github.com/searxng/searxng) ·
[pygame](https://www.pygame.org) · [pymunk](https://www.pymunk.org) ·
звуки [Kenney](https://kenney.nl) (CC0)

<sub>Бойцы — генерации нейросетей по описанию и найденным в сети фото. Персонажи и люди принадлежат их правообладателям,
проект некоммерческий и сделан ради эксперимента.</sub>
