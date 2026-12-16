# PyDecorrelation Stretch

[![DOI](https://zenodo.org/badge/1047210737.svg)](https://doi.org/10.5281/zenodo.17172811)

**PyDecorrelation Stretch** es una implementación avanzada y validada del algoritmo decorrelation stretch para el realce de imágenes arqueológicas, especialmente arte rupestre, en Python. Replica matemáticamente el plugin DStretch de ImageJ (Jon Harman), con arquitectura moderna, interfaces CLI/GUI y 23 espacios de color validados.

## Motivación

PyDecorrelation Stretch permite revelar pigmentos y detalles invisibles en fotografías de arte rupestre y otros contextos arqueológicos. Utiliza análisis estadístico de color (PCA decorrelation stretch) y matrices predefinidas para separar y realzar colores de interés, facilitando la documentación, análisis y preservación digital.

## Características

- **Replicación exacta** del algoritmo DStretch ImageJ (validación >99.97% SSIM)
- **23 espacios de color** (YDS, CRGB, LRE, LAB, RGB, etc.)
- **Soporte para Imágenes Masivas**: procesamiento por chunks (streaming) para imágenes de cualquier tamaño: el pico de RAM se mantiene acotado (~1–2 GB) independientemente del tamaño del archivo, tanto en CLI como en GUI.
- **Nueva Interfaz "Premium"**: GUI moderna con tema oscuro (CustomTkinter).
- **Interfaces CLI y GUI** multiplataforma (Windows, macOS, Linux)
- **API de Python** para scripting y procesamiento por lotes.
- **Optimización para imágenes grandes** con uso eficiente de memoria.
- **Arquitectura extensible** para fácil integración en pipelines científicos.
- **Documentación completa** técnica y de uso.

## Formatos de Imagen Soportados

- JPEG (`.jpg`, `.jpeg`)
- PNG (`.png`)
- BMP (`.bmp`)
- TIFF (`.tif`, `.tiff`)
- WebP (`.webp`)

## Instalación

Instalar ambiente [uv](https://docs.astral.sh/uv/getting-started/installation/) según sistema operativo: 

- Windows:
```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

- macOS y linux
```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

Descargar repositorio:

```bash
git clone https://github.com/arqueomendez/pydecorrelation-stretch.git
```

Instalar Decorrelation Stretch:
Con UV:
```bash
cd pydecorrelation-stretch
uv sync
```

O usando pip:
```bash
uv pip install -r requirements.txt
```

> **Nota:** la instalación base incluye el núcleo del algoritmo y la CLI. Para usar la interfaz gráfica (GUI) instalá también el extra `gui`:
>
> ```bash
> uv sync --extra gui
> ```
> o, con pip: `uv pip install -e ".[gui]"`.

## Descarga de Ejecutable (Windows)

Para usuarios de **Windows** que prefieren no usar la línea de comandos ni instalar Python, ofrecemos un **ejecutable autot contenido (.exe)**.

1.  Ve a la sección de **[Releases](https://github.com/arqueomendez/pydecorrelation-stretch/releases)** del repositorio.
2.  Descarga el archivo `DStretch-GUI-vX.Y.Z.exe` de la última versión.
3.  Ejecuta el archivo directamente para iniciar la interfaz gráfica (GUI).

Este ejecutable contiene todo lo necesario para funcionar y ofrece la misma experiencia que la versión instalada manualmente.

## Tutorial en Video 📹

Para una explicación completa y visual del proyecto PyDecorrelation Stretch, incluyendo instalación, uso y ejemplos prácticos, consulta este video tutorial en español:

[![DStretch Python - Tutorial Completo](https://img.youtube.com/vi/0bSW_uju6TI/0.jpg)](https://www.youtube.com/watch?v=0bSW_uju6TI)

**🎥 [Ver tutorial en YouTube: DStretch Python - Explicación completa en español](https://www.youtube.com/watch?v=0bSW_uju6TI)**

## Uso Rápido

El proyecto se puede utilizar de dos maneras: a través de una Interfaz de Línea de Comandos (CLI) para scripting y procesamiento por lotes, o mediante una Interfaz Gráfica de Usuario (GUI) para análisis visual e interactivo.

Para asegurar que los comandos se ejecuten correctamente dentro del entorno virtual gestionado por `uv`, se recomienda usar `uv run`. Esto evita conflictos con otras instalaciones de Python o paquetes en el sistema.

### CLI
La CLI es ideal para procesar imágenes de forma automática o integrar DStretch en flujos de trabajo existentes.

```bash
# Procesamiento básico
uv run pydecorrelation-stretch input.jpg

# Especificar espacio de color, intensidad y archivo de salida
uv run pydecorrelation-stretch input.jpg --colorspace CRGB --scale 25 --output enhanced.jpg

# Listar espacios disponibles
uv run pydecorrelation-stretch --list-colorspaces
```

### GUI
```bash
uv run pydecorrelation-stretch-gui
# Interfaz gráfica similar a ImageJ DStretch
```

### Python API
```python
from pydecorrelation_stretch import DecorrelationStretch
import cv2
image = cv2.imread("input.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
dstretch = DecorrelationStretch()
result = dstretch.process(image, colorspace="YDS", scale=15.0)
enhanced = result.processed_image
cv2.imwrite("output.jpg", cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR))
```

## Espacios de Color Disponibles

- **Estándar:** RGB, LAB
- **Serie Y (YUV):** YDS, YBR, YBK, YRE, YRD, YWE, YBL, YBG, YUV, YYE
- **Serie L (LAB):** LAX, LDS, LRE, LRD, LBK, LBL, LWE, LYE
- **Predefinidos:** CRGB, RGB0, LABI

## Ejemplos de Aplicación

- **Documentación de pictografías:** realce de pigmentos rojos, amarillos, negros y blancos
- **Análisis de pigmentos:** separación de minerales y composición
- **Registro de sitios:** mejora de fotografías para informes y publicaciones
- **Investigación:** revelado de arte rupestre invisible

### Recomendaciones por Pigmento

- Rojo ocre/hematita: CRGB, LRE, YBR
- Amarillo ocre: YDS, LDS, YYE
- Carbón negro: YBK, LBK
- Caolín blanco: YWE, LWE
- Realce general: YDS, LDS, LAB

## Validación y Precisión

- Validación pixel a pixel contra DStretch ImageJ (SSIM global promedio >0.9997 sobre el set de imágenes de validación)
- 40/40 imágenes EXCELLENT en la última ejecución registrada de la suite de validación
- 23/23 espacios de color implementados y validados
- Métricas: SSIM (estadísticas globales), MSE, diferencias por canal

> La métrica SSIM usada en la validación es una versión simplificada con estadísticas globales (no el SSIM estándar de ventana deslizante). La suite y sus imágenes de referencia no están incluidas en el repositorio; para reproducirla ver `scripts/validation.py` y su documentación.

## Arquitectura y Detalles Técnicos

- Núcleo matemático desacoplado de interfaces
- Procesadores independientes (preprocesamiento: flatten, auto-contraste, balance de color, etc.)
- Pipeline configurable y extensible
- Optimización: LUTs precomputadas, procesamiento por chunks (streaming) para imágenes masivas, float32 en conversiones de color, threading en GUI

> **Imágenes masivas**: a partir de ~256 MB de datos sin comprimir, el procesamiento entra en modo streaming por chunks (el CLI carga vía memmap en disco automáticamente). El argumento `--selection-mask` (máscara de selección) es compatible con el modo streaming y calibra el realce solo con los píxeles seleccionados (la transformación se aplica a toda la imagen, estilo DStretch); la máscara debe caber en memoria (~1 byte por píxel).
>
> El preprocesamiento también corre en streaming: `invert`, `auto_contrast`, `hue_shift` y `color_balance` soportan imágenes de cualquier tamaño (con estadísticas globales en dos pasadas). `flatten` en imágenes masivas usa **reducción de resolución adaptativa** (factor automático según presupuesto de memoria: el fondo se estima en la imagen reducida y se retro-proyecta por chunks; desviación ~0,6-1% del rango). Los métodos morfológicos (`sliding_paraboloid`, `rolling_ball`) y la supresión de bandas FFT no están disponibles en este modo (error claro).
- Documentación inline y en `docs/`

## Estructura del Proyecto

```
pydecorrelation-stretch/
├── src/pydecorrelation_stretch/  # Paquete principal
│   ├── decorrelation.py    # Algoritmo principal
│   ├── colorspaces.py      # Transformaciones de color
│   ├── cli.py              # Interfaz CLI
│   ├── gui.py              # Interfaz gráfica
│   └── ...
├── scripts/               # Scripts auxiliares (validación, build)
├── tests/                 # Pruebas automáticas
├── examples/              # Ejemplos de uso
├── docs/                  # Documentación técnica
└── validation_images/     # Imágenes de validación (no versionadas)
```

## Contribución

¡Contribuciones bienvenidas! Puedes ayudar en:
- Nuevos espacios de color o procesadores
- Optimización de rendimiento
- Mejoras en la GUI
- Documentación y tutoriales
- Casos de estudio arqueológicos

## Licencia

Este proyecto está licenciado bajo **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.

- Puedes usar, modificar y compartir el software libremente **solo para fines no comerciales**.
- Es obligatorio citar el proyecto y a los autores originales.
- Para uso comercial, contacta a los autores.

Ver el archivo LICENSE para detalles completos.

## Cita y Autores

Si utilizas PyDecorrelation Stretch en trabajos académicos, por favor cita el software utilizando su DOI de Zenodo, que garantiza una referencia permanente y rastreable.

Formato de cita sugerido (APA 7 para software):

> Méndez, V. (2025). *PyDecorrelation Stretch* (Version 0.7.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.17172811

### Autores y Agradecimientos

- **Autor principal:** Víctor Méndez
- **Asistido por:** Claude Sonnet 4, Gemini 2.5 Pro, Copilot con GPT-4.1
- **Agradecimientos:** A Jon Harman por crear el plugin DStretch original para ImageJ y a la comunidad arqueológica por su retroalimentación.

> Harmand, J. (2008). Using Decorrelation Stretch to Enhance Rock Art Images. American Rock Art Research Association Annual Meeting. American Rock Art Research Association Annual Meeting. 15-12-2024. https://www.dstretch.com/AlgorithmDescription.html

## Soporte y Comunidad

- Issues: Reporta bugs y solicita mejoras en GitHub Issues
- Documentación: Consulta la documentación técnica en `docs/`
- Comunidad: Únete a foros y discusiones científicas

---