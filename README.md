# harvy-movilidad
Asistente de movilidad de bajo recurso con YOLO y Python/Android para alertar obstáculos cercanos por voz con dirección, control de frecuencia y registro en CSV.
# HARVY — Asistente de Movilidad de Bajo Recurso

**HARVY** es un prototipo de asistente de movilidad y alerta de entorno diseñado para apoyar el desplazamiento de personas con discapacidad visual. Está construido con **YOLO** y **Python** (con opción de exportación a **TensorFlow Lite** para ejecución móvil en **Android**), priorizando el **bajo consumo de recursos**, la **seguridad auditiva** y la **discreción física**.


## Características principales

* **Optimización para bajos recursos:** utiliza modelos ligeros (`yolo11n`) con resolución reducida (`imgsz=320`), procesamiento selectivo de cuadros (`process_every_n`) y síntesis de voz en segundo plano para operar en equipos modestos sin depender de infraestructura en la nube.
* **Priorización por cercanía y ubicación:** filtra objetos lejanos mediante el área relativa de detección (`area_ratio`), atiende primero el obstáculo más cercano y clasifica su posición horizontal (`a la izquierda`, `al frente` o `a la derecha`).
* **Control de frecuencia de voz (`cooldown`):** evita repetir la misma alerta de forma continua para no saturar al usuario ni bloquear sonidos reales del entorno.
* **Diseño discreto y seguro:** pensado para usarse con cámara fija o teléfono sujeto en canguro/bolso frontal o arnés (evitando llevar el dispositivo expuesto en la mano) y con audio en un solo oído o conducción ósea.
* **Registro de eventos en CSV:** guarda cada alerta emitida (`timestamp`, `objeto`, `zona`, `area_ratio`, `confianza`, `mensaje`) para analizar métricas y calibrar umbrales con datos reales.

---

## Estructura del proyecto

```text
harvy-movilidad/
├── harvy.py
├── requirements.txt
├── .gitignore
├── data/
│   └── prueba.mp4
└── logs/
    └── alertas_harvy.csv
Requisitos e instalación (Python)
Clona el repositorio y entra a la carpeta del proyecto:

Bash
git clone [https://github.com/mariahdz1/harvy-movilidad.git](https://github.com/mariahdz1/harvy-movilidad.git)
cd harvy-movilidad
Crea y activa un entorno virtual:

Bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS / Git Bash:
source .venv/bin/activate
Instala las dependencias:

Bash
pip install ultralytics opencv-python pyttsx3
Uso rápido
Coloca un video de prueba en data/prueba.mp4 (o configura la URL de cámara IP / índice de cámara USB).

Ejecuta el asistente:

Bash
python harvy.py
Para ahorrar recursos en pruebas reales sin monitor, configura show_window=False dentro de harvy.py.

Exportación a móvil (Android / TensorFlow Lite)
Para llevar el modelo ligero a una aplicación nativa Android con CameraX y TextToSpeech:

Python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.export(format="tflite", imgsz=320, half=True)
Alcance y uso responsable
HARVY es un proyecto educativo y prototipo experimental de asistencia de entorno. No constituye un dispositivo médico, no reemplaza el bastón blanco, perro guía ni el entrenamiento de orientación y movilidad, y debe probarse siempre en entornos controlados y seguros.


---

### Cómo guardarlo y subirlo rápido

1. Crea un archivo llamado `README.md` dentro de tu carpeta `harvy-movilidad` y pega el contenido anterior.
2. Verifica que tu `requirements.txt` tenga:
   ```text
   ultralytics
   opencv-python
   pyttsx3
Ejecuta en la terminal dentro de harvy-movilidad:

Bash
git init
git add .
git commit -m "Initial commit: HARVY mobility assistant"
git branch -M main
git remote add origin https://github.com/mariahdz1/harvy-movilidad.git
git push -u origin main
