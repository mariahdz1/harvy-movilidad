import csv
from datetime import datetime
from pathlib import Path
import queue
import threading
import time
import cv2
import pyttsx3
from ultralytics import YOLO


PRIORITY_CLASSES = {
    "person": "persona",
    "bicycle": "bicicleta",
    "car": "vehículo",
    "motorcycle": "motocicleta",
    "bus": "autobús",
    "bench": "banca",
    "chair": "silla",
    "traffic light": "semáforo",
}


class HarvyAssistant:
    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        imgsz: int = 320,
        process_every_n: int = 3,
        min_area_ratio: float = 0.09,
        cooldown_sec: float = 4.5,
        log_csv: str = "logs/alertas_harvy.csv",
    ) -> None:
        self.model = YOLO(model_name)
        self.imgsz = imgsz
        self.process_every_n = process_every_n
        self.min_area_ratio = min_area_ratio
        self.cooldown_sec = cooldown_sec
        self.log_path = Path(log_csv)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self.speech_queue: queue.Queue[str | None] = queue.Queue(maxsize=2)
        self.last_spoken: dict[tuple[str, str], float] = {}
        self._init_csv()
        self._start_voice_worker()

    def _init_csv(self) -> None:
        if not self.log_path.exists():
            with open(self.log_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "objeto",
                    "zona",
                    "area_ratio",
                    "confianza",
                    "mensaje",
                ])

    def _log_event(
        self,
        objeto: str,
        zona: str,
        area_ratio: float,
        conf: float,
        mensaje: str,
    ) -> None:
        with open(self.log_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(timespec="seconds"),
                objeto,
                zona,
                round(area_ratio, 4),
                round(conf, 3),
                mensaje,
            ])

    def _start_voice_worker(self) -> None:
        engine = pyttsx3.init()
        engine.setProperty("rate", 175)

        def loop() -> None:
            while True:
                msg = self.speech_queue.get()
                if msg is None:
                    break
                engine.say(msg)
                engine.runAndWait()
                self.speech_queue.task_done()

        threading.Thread(target=loop, daemon=True).start()

    def say(self, text: str, force: bool = False) -> None:
        print(f"[HARVY]: {text}")
        if force or not self.speech_queue.full():
            try:
                self.speech_queue.put_nowait(text)
            except queue.Full:
                pass

    @staticmethod
    def _zone(x_center: float, width: int) -> str:
        if x_center < width / 3:
            return "a la izquierda"
        if x_center > (2 * width) / 3:
            return "a la derecha"
        return "al frente"

    def run(self, source: str | int, show_window: bool = False) -> None:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la fuente: {source}")

        self.say("Harvy activo", force=True)
        frame_idx = 0
        last_frame = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame_idx += 1
                h, w = frame.shape[:2]
                frame_area = float(h * w)
                now = time.time()

                if frame_idx % self.process_every_n == 0:
                    res = self.model.predict(
                        source=frame,
                        imgsz=self.imgsz,
                        conf=0.45,
                        verbose=False,
                    )[0]
                    last_frame = res.plot() if show_window else None

                    alertas: list[tuple[float, str, str, float]] = []
                    if res.boxes is not None and len(res.boxes) > 0:
                        for box in res.boxes:
                            cls_name = self.model.names[int(box.cls[0])]
                            if cls_name not in PRIORITY_CLASSES:
                                continue

                            conf = float(box.conf[0])
                            x1, y1, x2, y2 = box.xyxy[0].tolist()
                            area_ratio = ((x2 - x1) * (y2 - y1)) / frame_area
                            if area_ratio < self.min_area_ratio:
                                continue

                            zona = self._zone((x1 + x2) / 2.0, w)
                            objeto = PRIORITY_CLASSES[cls_name]
                            alertas.append((area_ratio, objeto, zona, conf))

                    alertas.sort(key=lambda item: item[0], reverse=True)
                    for area_ratio, objeto, zona, conf in alertas:
                        clave = (objeto, zona)
                        if now - self.last_spoken.get(clave, 0.0) >= self.cooldown_sec:
                            self.last_spoken[clave] = now
                            mensaje = f"{objeto} {zona}"
                            self.say(mensaje)
                            self._log_event(objeto, zona, area_ratio, conf, mensaje)
                            break

                if show_window:
                    vis = last_frame if last_frame is not None else frame
                    cv2.imshow("HARVY", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        finally:
            cap.release()
            self.say("Harvy en pausa", force=True)
            self.speech_queue.put(None)
            if show_window:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    harvy = HarvyAssistant(
        imgsz=320,
        process_every_n=3,
        min_area_ratio=0.09,
        cooldown_sec=4.5,
    )
    # Cambia por la ruta de un video local ("data/prueba.mp4"), índice de cámara (0)
    # o URL de cámara IP del celular ("http://192.168.1.50:8080/video")
    harvy.run(source="data/prueba.mp4", show_window=True)
