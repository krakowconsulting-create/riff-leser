# Riff-Leser

Web-App, die Gitarrenriffs, Solos und Akkorde aus einer Audiodatei oder Mikrofon-Aufnahme erkennt und als Tabulatur, Griffbrett und Griffbilder zum Nachspielen zeigt. Läuft komplett im Browser, auch offline, und lässt sich auf dem iPhone zum Home-Bildschirm hinzufügen.

- Notenerkennung: [Basic Pitch](https://github.com/spotify/basic-pitch-ts) von Spotify (Apache-2.0), TensorFlow.js 3.21.0
- `music.js`: Tabulatur-Zuordnung, Akkorderkennung, Griffbilder
- `app.js`: Oberfläche, Wiedergabe, Aufnahme, Speichern (IndexedDB)

Kein Build-Schritt: die Dateien werden so wie sie sind ausgeliefert (z. B. über GitHub Pages).
Später lässt sich derselbe Code mit Capacitor in eine native iPhone-App packen.

## Nur Gitarre herausfiltern

In der eigenständigen Version (nicht im Claude-Artifact) kann vor der Notenerkennung die Gitarre aus dem Mix getrennt werden:
[HT-Demucs 6-Stem als ONNX](https://huggingface.co/StemSplitio/htdemucs-6s-onnx) (MIT, 136 MB, wird beim ersten Mal von Hugging Face geladen und danach vom Service Worker gespeichert), ausgeführt mit onnxruntime-web 1.18.0 (MIT, in `lib/ort/`).
