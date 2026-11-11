import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.macros import cargar_macros, ejecutar

macros = cargar_macros("macros.json")
print("Gestos cargados:", list(macros))

print("1) Abrir el Bloc de notas en 3 segundos...")
time.sleep(3)
ejecutar({"tipo": "abrir_app", "ruta": "notepad.exe"})
time.sleep(2)

print("2) Volumen: sube y baja una vez...")
ejecutar({"tipo": "tecla", "tecla": "volumeup"})
time.sleep(0.5)
ejecutar({"tipo": "tecla", "tecla": "volumedown"})

print("3) Secuencia de varios pasos...")
ejecutar({"tipo": "secuencia", "pasos": [
    {"tipo": "tecla", "tecla": "volumeup"},
    {"tipo": "esperar", "seg": 0.5},
    {"tipo": "tecla", "tecla": "volumedown"},
]})

print("4) Macro leída del JSON ('paz' = captura de pantalla). Presiona Esc para cancelarla.")
time.sleep(2)
ejecutar(macros["paz"])
print("Fin")