# Proceso de reorganización y optimización — pydecorrelation-stretch

Este documento resume el trabajo completo realizado sobre el repositorio (sesión de diciembre 2025–enero 2026), con la evidencia de commits correspondiente. Todo el trabajo fue verificado localmente (ruff, ruff format, pyright, pytest) y publicado a `main` tras autorización explícita del usuario.

---

## Fase 1 — Reorganización del repositorio para consumo externo

**Objetivo**: dejar el repositorio en el mejor estado de orden y estructura para ser abordado y consumido por otros proyectos (instalación git/uv, GitHub Releases; sin PyPI, por decisión del usuario).

### Exploración (3 subagentes en paralelo)
- **API/packaging**: deps de runtime contaminadas con build/dev/GUI; `__version__` desincronizado (0.0.2 vs 0.7.1); `examples/basic_usage.py` roto; `requirements.txt` inusable (export previo al rename con `-e .`).
- **Higiene**: `.gitignore` incompleto; `dist/` con 104 MB de artefactos viejos (`dstretch_python-0.5.0`); CI escuchando rama inexistente `implementacion`; 5 PRs de Dependabot contra requirements-only obsoleto.
- **Docs/validación**: licencia contradictoria (MIT en pyproject vs CC BY-NC en LICENSE); CITATION.cff apuntando al DOI de otro proyecto; reclamos de validación no reproducibles.

### Decisiones del usuario
- Licencia oficial: **CC BY-NC 4.0**
- Distribución: **GitHub Releases** (sin PyPI)
- README: **solo español** (correcciones)
- **Sin Dependabot, sin CI en GitHub** — trabajo local primero, publicación después; los PRs abiertos se cerraron como superseded.

### Cambios (commits `eeb944a`..`3539190`)
| Área | Cambio | Commit |
|---|---|---|
| `.gitignore` | caches de herramientas, outputs de validación, reports | `eeb944a` |
| `pyproject.toml` | runtime mínimo (numpy/scipy/opencv-range/pillow/numba); extras `gui`/`dev`/`build`; licencia CC BY-NC-4.0 | `95f2edf` |
| Workflows | `ci.yml` + `dependabot.yml` eliminados; `release.yml` ajustado a extras | `166e10f` |
| `__init__.py` | `__version__` vía `importlib.metadata` | `aa47724` |
| CLI | help con nombre real `pydecorrelation-stretch` (antes `dstretch`, "v2.0") | `aa47724`, `28a3165` |
| Ejemplo | `basic_usage.py` reparado + smoke test que lo ejecuta | `e985bdf` |
| `requirements.txt` | regenerado con `uv export` (15 líneas, sin `-e .`) | `cc7227a` |
| Metadatos | CITATION.cff DOI correcto (17172811), CONTRIBUTING/SECURITY actualizados | `6ae4200` |
| Estructura | `validation.py` → `scripts/validation.py` | `add26f7` |
| Comunidad | CoC (Contributor Covenant 2.1), plantillas de issue/PR, description del repo | `3539190` |

**Resultado**: GitHub Community Standards **8/8** (health 100%), FAIR 4/5 (desviaciones: sin PyPI y sin CI, ambas decisiones del usuario).

---

## Fase 2 — Optimización para imágenes masivas

**Problema reportado**: fallos al procesar archivos de varios GB.

**Diagnóstico** (auditoría del camino de memoria): para un JPEG de 4 GB, el pico de RAM era >100 GB — copias redundantes (~24 GB), conversión YDS a float64 (~115 GB), `np.cov` con copia interna (~38 GB), CLI sin streaming, `streaming.py` semi-muerto, cero tests de streaming.

### Soluciones (commits `2284f22`..`94904a1` + `f63ba48`/`1def725`)

1. **Copias redundantes eliminadas** (`2284f22`): semántica por referencia en pipeline/decorrelation (−20 GB); threshold del cargador conservador.
2. **float32 en conversiones** (`ada4061`): familias YXX y LAB; planos prealocados en vez de `np.stack`. Equivalencia verificada: máx. diff 1 nivel uint8 (0.016% de píxeles).
3. **CLI con carga inteligente** (`473b42e`): `smart_load_image` con memmap para archivos grandes, sin copia BGR→RGB duplicada.
4. **Estadísticas por Gram acumulado** (`2db39ce`): `StreamingCovariance` reemplaza `np.cov` también en modo RAM (elimina la copia interna de ~38 GB).
5. **Streaming para todo input grande** (`5a2e911`): `_should_stream()` = memmap OR nbytes > 256 MB — el modo por chunks ya no depende de `isinstance(np.memmap)`.
6. **Guardado streaming de GUI** (`8434758`): BMP incremental (header + filas bottom-up BGR con padding por fila) + re-encode único; bit-exacto verificado en formas borde.
7. **Defectos de la verificación final** (`f63ba48`, `1def725`): el umbral del cargador ahora es `min(10% RAM, umbral de streaming)` (coherencia carga/proceso — causa raíz residual del problema original) y `Image.MAX_IMAGE_PIXELS` elevado a 2×10⁹ para imágenes científicas.

### Medición clave
Streaming `process()`: pico **203 MB para 108 MB raw (~1,9×)** vs ~8-16× anterior. Extrapolado a 4 GB: ~8 GB constantes en vez de >100 GB.

---

## Fase 3 — Preprocesamiento streaming

**Evaluación de pendientes** → decisión del usuario: implementar P1 completo.

- **Módulo `streaming_preprocessing.py`** (`d562f91`): single-pass para `invert`/`hue_shift`; **dos pasadas** con histogramas exactos (bincount + `percentile_from_counts` replicando la interpolación lineal de `np.percentile`) para `auto_contrast`/`color_balance` (gray_world/white_patch). Equivalencia: bit-exacta en invert/hue_shift/auto_contrast; ≤1 nivel en color_balance.
- **Ruteo GUI** (`2b31a1f`): `_run_processor` despacha por `_should_stream`; resuelve el TODO de `gui.py:757-760`; parámetros salen de los settings reales de la GUI.
- **Flatten adaptativo** (`0a66b40`, propuesta del usuario): reducción de resolución con factor automático `ceil(√(raw/32 MB))` acotado 2..64 → estimación del fondo en la reducida (radios escalados) → retro-proyección por chunks. Fidelidad: gaussian ~0,01; bandpass ~2,9 (1% del rango); métodos morfológicos (`sliding_paraboloid`, `rolling_ball`) **rechazados** con error claro (sus máximos por píxel no sobreviven al promediado de bloques).
- **selection_mask en streaming** (`f36a309`, plan T1-T6 ejecutado): la máscara **calibra** las estadísticas (media/cov de los píxeles seleccionados; la transformación se aplica a toda la imagen, estilo DStretch). Implementación: fancy-index por chunk con máscara alineada por el mismo slicing de filas. **Paridad bit-exacta** streaming vs RAM en YDS y CRGB.

### Verificación extremo a extremo (imagen real de 432 MB, 12000×12000)
| Camino | Pico medido |
|---|---|
| Pipeline completo (preproc streaming + decorrelación + máscara) | 550 MB |
| Flatten streaming adaptativo (×4) | 555 MB |
| Guardado streaming del output memmap | O(chunk), exacto |
| CLI sobre el archivo grande | exit 0 |

Suite final: **57 passed + 1 skipped**, pyright 0 errores, ruff limpio.

---

## Fase 4 — Documentación, README detallado y suite completa de tests

- `docs/PROCESS.md` (este documento).
- README actualizado en detalle (arquitectura, imágenes masivas, tests, límites).
- Metadatos del repositorio: keywords en pyproject, topics de GitHub.
- Suite de tests expandida: cobertura CLI real (argv + subprocess), GUI headless, io_utils, 23 colorspaces con roundtrip, procesadores + helpers + numba_utils + exact_matrices.

## Estado final

- `main` sincronizada con `origin/main`; sin Dependabot ni CI en GitHub (política del usuario); `release.yml` listo para generar Releases al etiquetar (`git tag vX.Y.Z && git push origin vX.Y.Z`).
- Límites documentados: FFT de bandas no disponible en imágenes masivas (fidelidad); máscara debe caber en RAM (~1 byte/px); máscara vacía replica el comportamiento existente del camino RAM.
- Pendiente opcional (P2, no aprobado): `tifffile`/`pyvips` para decode acotado de TIFF/JPEG gigante.
