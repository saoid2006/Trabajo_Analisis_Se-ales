import sys
import numpy as np
import sounddevice as sd
from scipy.io import wavfile
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QPushButton, QSlider, QLabel, QComboBox, QCheckBox,
    QTabWidget, QFileDialog, QGroupBox, QMessageBox
)
from PySide6.QtCore import Qt, QTimer
import pyqtgraph as pg

class Oscillator:
    def __init__(self, harmonic_index: int, fs: int = 48000):
        self.k = harmonic_index  # Número de armónico (1 = fundamental)
        self.fs = fs
        self.active = (harmonic_index == 1)
        self.amplitude = 1.0 if harmonic_index == 1 else 0.0
        self.phase_offset = 0.0  # phi_k en radianes
        self.phase_acc = 0.0     # Acumulador de fase theta_k[n]

    def generate(self, num_samples: int, f0: float, anti_aliasing: bool = True) -> np.ndarray:
        if not self.active or self.amplitude == 0.0:
            return np.zeros(num_samples, dtype=np.float32)

        fk = self.k * f0

        # Protección contra aliasing (Sección 9.4: k * f0 < fs / 2)
        if anti_aliasing and fk >= (self.fs / 2.0):
            return np.zeros(num_samples, dtype=np.float32)

        # Incremento de fase por muestra: 2 * pi * fk / fs
        phase_step = 2.0 * np.pi * fk / self.fs

        # Vector de fases continuas para el bloque actual (Ecuación 12)
        n = np.arange(num_samples, dtype=np.float64)
        phases = (self.phase_acc + phase_step * n) % (2.0 * np.pi)

        # Actualizar acumulador para el siguiente bloque (Continuidad de fase)
        self.phase_acc = (self.phase_acc + phase_step * num_samples) % (2.0 * np.pi)

        # Ecuación 13: x_k[n] = A_k * sin(theta_k[n] + phi_k)
        signal = self.amplitude * np.sin(phases + self.phase_offset)
        return signal.astype(np.float32)

# MÓDULO 2: MOTOR DE SÍNTESIS Y PREAJUSTES DE FORMAS DE ONDA
class SynthEngine:
    def __init__(self, num_oscillators: int = 8, fs: int = 48000):
        self.fs = fs
        self.f0 = 440.0
        self.master_gain = 0.3  # Inicia con volumen reducido (Sección 9.5)
        self.anti_aliasing = True
        self.oscillators = [Oscillator(k + 1, fs) for k in range(num_oscillators)]

    def apply_preset(self, waveform: str):
        """Configura coeficientes relativos según el Cuadro 1 (Sección 8.5)."""
        for osc in self.oscillators:
            k = osc.k
            osc.phase_acc = 0.0  # Reinicio limpio al cambiar forma de onda

            if waveform == "Senosoidal":
                osc.active = (k == 1)
                osc.amplitude = 1.0 if k == 1 else 0.0
                osc.phase_offset = 0.0

            elif waveform == "Cuadrada":
                # Solo armónicos impares: 1/k
                if k % 2 != 0:
                    osc.active = True
                    osc.amplitude = 1.0 / k
                    osc.phase_offset = 0.0
                else:
                    osc.active = False
                    osc.amplitude = 0.0

            elif waveform == "Triangular":
                # Solo armónicos impares alternando signo: (-1)^m / k^2
                if k % 2 != 0:
                    osc.active = True
                    osc.amplitude = 1.0 / (k ** 2)
                    m = (k - 1) // 2
                    osc.phase_offset = np.pi if (m % 2 != 0) else 0.0
                else:
                    osc.active = False
                    osc.amplitude = 0.0

            elif waveform == "Diente de Sierra":
                # Pares e impares: (-1)^(k+1) / k
                osc.active = True
                osc.amplitude = 1.0 / k
                osc.phase_offset = np.pi if (k % 2 == 0) else 0.0

    def synthesize_block(self, num_samples: int) -> np.ndarray:
        mix = np.zeros(num_samples, dtype=np.float32)
        for osc in self.oscillators:
            mix += osc.generate(num_samples, self.f0, self.anti_aliasing)

        # Aplicar ganancia general y limitar rango [-1, 1] (Sección 9.5)
        output = mix * self.master_gain
        return np.clip(output, -1.0, 1.0)

# MÓDULO 3: BÚFER CIRCULAR DE MUESTRAS
class RingBuffer:
    def __init__(self, size: int = 16384):
        self.buffer = np.zeros(size, dtype=np.float32)

    def write(self, data: np.ndarray):
        n = len(data)
        self.buffer = np.roll(self.buffer, -n)
        self.buffer[-n:] = data

    def read_latest(self, n: int) -> np.ndarray:
        return self.buffer[-n:].copy()

# MÓDULO 4: ANALIZADOR ESPECTRAL (DFT Directa, FFT y Reconstrucción IDFT)
class SpectralAnalyzer:
    @staticmethod
    def compute_dft_direct(x: np.ndarray) -> np.ndarray:
        """Implementación directa de la DFT por definición (Etapa 3)."""
        N = len(x)
        n = np.arange(N)
        m = n.reshape((N, 1))
        M = np.exp(-2j * np.pi * m * n / N)
        return np.dot(M, x)

    @staticmethod
    def analyze_spectrum(x: np.ndarray, fs: int, window_type: str = "Hann", use_db: bool = False):
        N = len(x)
        # Selección de ventana (Sección 9.7)
        if window_type == "Hann":
            w = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N) / (N - 1)))
        else:
            w = np.ones(N)

        xw = x * w
        X = np.fft.rfft(xw)
        freqs = np.fft.rfftfreq(N, d=1.0 / fs)

        # Normalización de amplitud unilateral (Ecuación 28)
        w_sum = np.sum(w)
        mag = (2.0 * np.abs(X)) / w_sum
        mag[0] /= 2.0  # Componente DC no lleva factor 2
        if N % 2 == 0:
            mag[-1] /= 2.0  # Componente Nyquist no lleva factor 2

        # Espectro de fase (en radianes)
        phase = np.angle(X)
        # Limpiar fase donde la magnitud es despreciable para evitar ruido visual
        phase[mag < 1e-4] = 0.0

        if use_db:
            eps = 1e-12
            mag = 20.0 * np.log10(np.maximum(mag, eps) / 1.0)

        return freqs, mag, phase

    @staticmethod
    def reconstruct_from_top_percent(x: np.ndarray, keep_percent: float):
        """Reconstrucción mediante IDFT conservando el % de mayores coeficientes (Exp. C)."""
        X = np.fft.rfft(x)
        N_coeffs = len(X)
        k_keep = max(1, int(np.ceil(N_coeffs * (keep_percent / 100.0))))

        # Ordenar índices por magnitud descendente
        sorted_indices = np.argsort(np.abs(X))[::-1]
        X_filtered = np.zeros_like(X)
        X_filtered[sorted_indices[:k_keep]] = X[sorted_indices[:k_keep]]

        # Reconstrucción inversa manteniendo simetría conjugada automáticamente via irfft
        x_rec = np.fft.irfft(X_filtered, n=len(x))

        # Métricas de error (Ecuaciones 35 y 36)
        mse = np.mean(np.abs(x - x_rec) ** 2)
        signal_power = np.sum(np.abs(x) ** 2)
        noise_power = np.sum(np.abs(x - x_rec) ** 2)
        if noise_power < 1e-15:
            ser_db = float('inf')
        else:
            ser_db = 10.0 * np.log10(signal_power / noise_power)

        return x_rec, mse, ser_db

# MÓDULO 5: INTERFAZ GRÁFICA PRINCIPAL
class FourierSynthLabGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Fourier Synth Lab - Análisis y Síntesis Digital de Señales")
        self.resize(1280, 820)

        self.fs = 48000
        self.audio_block_size = 512
        self.is_playing = False

        self.synth = SynthEngine(num_oscillators=8, fs=self.fs)
        self.ring_buffer = RingBuffer(size=16384)
        self.loaded_wav_data = None
        self.loaded_wav_fs = self.fs

        self._init_ui()
        self._init_audio_stream()

        # Temporizador para refresco gráfico (25 Hz -> cada 40 ms)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plots)
        self.timer.start(40)

    def _init_audio_stream(self):
        self.stream = sd.OutputStream(
            samplerate=self.fs,
            blocksize=self.audio_block_size,
            channels=1,
            dtype='float32',
            callback=self._audio_callback
        )

    def _audio_callback(self, outdata, frames, time_info, status):
        if self.is_playing:
            block = self.synth.synthesize_block(frames)
            outdata[:, 0] = block
            self.ring_buffer.write(block)
        else:
            outdata.fill(0.0)

    def _init_ui(self):
        tabs = QTabWidget()
        self.setCentralWidget(tabs)

        # Pestaña 1: Sintetizador y Analizador en Tiempo Real
        tab_realtime = QWidget()
        tabs.addTab(tab_realtime, "1. Síntesis y Análisis en Tiempo Real")
        self._build_realtime_tab(tab_realtime)

        # Pestaña 2: Modo de Reconstrucción IDFT (Experimento C)
        tab_recon = QWidget()
        tabs.addTab(tab_recon, "2. Modo de Reconstrucción (IDFT / WAV)")
        self._build_reconstruction_tab(tab_recon)

    def _build_realtime_tab(self, parent):
        main_layout = QHBoxLayout(parent)

        # --- PANEL IZQUIERDO: CONTROLES ---
        controls_layout = QVBoxLayout()
        main_layout.addLayout(controls_layout, stretch=1)

        # 1. Panel General
        grp_gen = QGroupBox("Panel de Configuración General")
        grid_gen = QGridLayout(grp_gen)

        self.btn_play = QPushButton("▶ Iniciar Audio")
        self.btn_play.setCheckable(True)
        self.btn_play.clicked.connect(self.toggle_audio)
        grid_gen.addWidget(self.btn_play, 0, 0, 1, 2)
        grid_gen.addWidget(QLabel("Forma de onda:"), 1, 0)
        self.combo_wave = QComboBox()
        self.combo_wave.addItems(["Senosoidal", "Cuadrada", "Triangular", "Diente de Sierra"])
        self.combo_wave.currentTextChanged.connect(self.on_preset_changed)
        grid_gen.addWidget(self.combo_wave, 1, 1)
        self.lbl_f0 = QLabel("Frecuencia f0: 440 Hz")
        grid_gen.addWidget(self.lbl_f0, 2, 0)
        self.slider_f0 = QSlider(Qt.Horizontal)
        self.slider_f0.setRange(50, 2000)
        self.slider_f0.setValue(440)
        self.slider_f0.valueChanged.connect(self.on_f0_changed)
        grid_gen.addWidget(self.slider_f0, 2, 1)
        self.lbl_gain = QLabel("Volumen General: 0.30")
        grid_gen.addWidget(self.lbl_gain, 3, 0)
        self.slider_gain = QSlider(Qt.Horizontal)
        self.slider_gain.setRange(0, 100)
        self.slider_gain.setValue(30)
        self.slider_gain.valueChanged.connect(self.on_gain_changed)
        grid_gen.addWidget(self.slider_gain, 3, 1)
        self.chk_antialias = QCheckBox("Protección Anti-Aliasing (fk < fs/2)")
        self.chk_antialias.setChecked(True)
        self.chk_antialias.toggled.connect(lambda val: setattr(self.synth, 'anti_aliasing', val))
        grid_gen.addWidget(self.chk_antialias, 4, 0, 1, 2)
        controls_layout.addWidget(grp_gen)
        # 2. Panel de Osciladores (8 Osciladores)
        grp_osc = QGroupBox("Banco de Osciladores (Armónicos 1 al 8)")
        grid_osc = QGridLayout(grp_osc)
        grid_osc.addWidget(QLabel("Act"), 0, 0)
        grid_osc.addWidget(QLabel("Frec."), 0, 1)
        grid_osc.addWidget(QLabel("Amplitud (0-1)"), 0, 2)
        grid_osc.addWidget(QLabel("Fase (0-2π)"), 0, 3)
        self.osc_widgets = []
        for idx, osc in enumerate(self.synth.oscillators):
            row = idx + 1
            chk = QCheckBox(f"H{osc.k}")
            chk.setChecked(osc.active)
            lbl_f = QLabel(f"{osc.k * 440} Hz")
            sld_amp = QSlider(Qt.Horizontal)
            sld_amp.setRange(0, 100)
            sld_amp.setValue(int(osc.amplitude * 100))
            sld_phi = QSlider(Qt.Horizontal)
            sld_phi.setRange(0, 360)
            sld_phi.setValue(0)
            # Conectar eventos
            chk.toggled.connect(lambda val, o=osc: setattr(o, 'active', val))
            sld_amp.valueChanged.connect(lambda val, o=osc: setattr(o, 'amplitude', val / 100.0))
            sld_phi.valueChanged.connect(lambda val, o=osc: setattr(o, 'phase_offset', np.deg2rad(val)))
            grid_osc.addWidget(chk, row, 0)
            grid_osc.addWidget(lbl_f, row, 1)
            grid_osc.addWidget(sld_amp, row, 2)
            grid_osc.addWidget(sld_phi, row, 3)
            self.osc_widgets.append((chk, lbl_f, sld_amp, sld_phi))
        controls_layout.addWidget(grp_osc)
        # 3. Panel de Configuración de Análisis
        grp_ana = QGroupBox("Configuración del Analizador Espectral")
        grid_ana = QGridLayout(grp_ana)
        grid_ana.addWidget(QLabel("Tamaño bloque N:"), 0, 0)
        self.combo_n = QComboBox()
        self.combo_n.addItems(["1024", "2048", "4096", "8192"])
        self.combo_n.setCurrentText("4096")
        grid_ana.addWidget(self.combo_n, 0, 1)
        grid_ana.addWidget(QLabel("Ventana:"), 1, 0)
        self.combo_win = QComboBox()
        self.combo_win.addItems(["Hann", "Rectangular"])
        grid_ana.addWidget(self.combo_win, 1, 1)
        grid_ana.addWidget(QLabel("Escala Magnitud:"), 2, 0)
        self.combo_scale = QComboBox()
        self.combo_scale.addItems(["Lineal", "Logarítmica (dB)"])
        grid_ana.addWidget(self.combo_scale, 2, 1)
        controls_layout.addWidget(grp_ana)
        # --- PANEL DERECHO: GRÁFICAS EN TIEMPO REAL ---
        plots_layout = QVBoxLayout()
        main_layout.addLayout(plots_layout, stretch=2)
        # Gráfica 1: Osciloscopio
        self.plot_time = pg.PlotWidget(title="Dominio del Tiempo (Osciloscopio)")
        self.plot_time.setLabel('left', 'Amplitud')
        self.plot_time.setLabel('bottom', 'Tiempo', units='s')
        self.plot_time.setYRange(-1.1, 1.1)
        self.plot_time.showGrid(x=True, y=True)
        self.curve_time = self.plot_time.plot(pen='y')
        plots_layout.addWidget(self.plot_time)
        # Gráfica 2: Espectro de Magnitud
        self.plot_mag = pg.PlotWidget(title="Analizador Espectral - Magnitud (FFT)")
        self.plot_mag.setLabel('left', 'Magnitud')
        self.plot_mag.setLabel('bottom', 'Frecuencia', units='Hz')
        self.plot_mag.setXRange(0, 5000)
        self.plot_mag.showGrid(x=True, y=True)
        self.curve_mag = self.plot_mag.plot(pen='c')
        plots_layout.addWidget(self.plot_mag)
        # Gráfica 3: Espectro de Fase
        self.plot_phase = pg.PlotWidget(title="Analizador Espectral - Fase (rad)")
        self.plot_phase.setLabel('left', 'Fase', units='rad')
        self.plot_phase.setLabel('bottom', 'Frecuencia', units='Hz')
        self.plot_phase.setXRange(0, 5000)
        self.plot_phase.setYRange(-3.5, 3.5)
        self.plot_phase.showGrid(x=True, y=True)
        self.curve_phase = self.plot_phase.plot(pen='m')
        plots_layout.addWidget(self.plot_phase)
    def _build_reconstruction_tab(self, parent):
        layout = QVBoxLayout(parent)
        top_bar = QHBoxLayout()
        btn_load = QPushButton("📂 Cargar Archivo WAV")
        btn_load.clicked.connect(self.load_wav_file)
        top_bar.addWidget(btn_load)
        btn_use_synth = QPushButton("🎹 Capturar Señal Actual del Sintetizador")
        btn_use_synth.clicked.connect(self.capture_synth_for_recon)
        top_bar.addWidget(btn_use_synth)
        top_bar.addWidget(QLabel("Conservar % de componentes espectrales:"))
        self.sld_keep = QSlider(Qt.Horizontal)
        self.sld_keep.setRange(1, 100)
        self.sld_keep.setValue(10)
        self.sld_keep.valueChanged.connect(self.run_reconstruction)
        top_bar.addWidget(self.sld_keep)
        self.lbl_keep = QLabel("10 %")
        top_bar.addWidget(self.lbl_keep)
        btn_play_rec = QPushButton("🔊 Escuchar Reconstruida")
        btn_play_rec.clicked.connect(self.play_reconstructed)
        top_bar.addWidget(btn_play_rec)
        layout.addLayout(top_bar)
        self.lbl_metrics = QLabel("Métricas de Reconstrucción -> MSE: -- | SER: -- dB")
        self.lbl_metrics.setStyleSheet("font-weight: bold; font-size: 14px; padding: 5px;")
        layout.addWidget(self.lbl_metrics)
        self.plot_recon = pg.PlotWidget(title="Comparación: Señal Original (Blanco) vs Reconstruida IDFT (Verde)")
        self.plot_recon.setLabel('left', 'Amplitud')
        self.plot_recon.setLabel('bottom', 'Muestras [n]')
        self.plot_recon.showGrid(x=True, y=True)
        self.curve_orig = self.plot_recon.plot(pen=pg.mkPen('w', width=1), name="Original")
        self.curve_rec = self.plot_recon.plot(pen=pg.mkPen('g', width=1.5), name="Reconstruida")
        layout.addWidget(self.plot_recon)
        # --- EVENTOS Y ACTUALIZACIONES ---
    def toggle_audio(self, checked):
        self.is_playing = checked
        if checked:
            self.stream.start()
            self.btn_play.setText("⏸ Pausar Audio")
        else:
            self.stream.stop()
            self.btn_play.setText("▶ Iniciar Audio")
    def on_f0_changed(self, val):
        self.synth.f0 = float(val)
        self.lbl_f0.setText(f"Frecuencia f0: {val} Hz")
        for osc, (_, lbl_f, _, _) in zip(self.synth.oscillators, self.osc_widgets):
            lbl_f.setText(f"{osc.k * val} Hz")
    def on_gain_changed(self, val):
        self.synth.master_gain = val / 100.0
        self.lbl_gain.setText(f"Volumen General: {self.synth.master_gain:.2f}")
    def on_preset_changed(self, waveform):
        self.synth.apply_preset(waveform)
        for osc, (chk, _, sld_amp, sld_phi) in zip(self.synth.oscillators, self.osc_widgets):
            chk.blockSignals(True)
            sld_amp.blockSignals(True)
            sld_phi.blockSignals(True)
            chk.setChecked(osc.active)
            sld_amp.setValue(int(osc.amplitude * 100))
            sld_phi.setValue(int(np.rad2deg(osc.phase_offset)))
            chk.blockSignals(False)
            sld_amp.blockSignals(False)
            sld_phi.blockSignals(False)
    def update_plots(self):
        if not self.is_playing:
            return
        N = int(self.combo_n.currentText())
        win = self.combo_win.currentText()
        use_db = (self.combo_scale.currentText() == "Logarítmica (dB)")
        samples = self.ring_buffer.read_latest(N)
        # Actualizar osciloscopio (mostrando ~15 ms para apreciar ciclos)
        view_samples = min(N, int(0.015 * self.fs))
        t = np.arange(view_samples) / self.fs
        self.curve_time.setData(t, samples[-view_samples:])
        # Calcular espectro desde las muestras sintetizadas (Sección 4.2)
        freqs, mag, phase = SpectralAnalyzer.analyze_spectrum(samples, self.fs, win, use_db)
        self.curve_mag.setData(freqs, mag)
        self.curve_phase.setData(freqs, phase)
    def load_wav_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Abrir WAV", "", "Archivos WAV (*.wav)")
        if path:
            fs, data = wavfile.read(path)
            if data.ndim > 1:
                data = np.mean(data, axis=1)  # Convertir a mono (Exp. C paso 2)
            # Normalizar a float32 [-1, 1]
            if np.issubdtype(data.dtype, np.integer):
                data = data.astype(np.float32) / np.iinfo(data.dtype).max
            else:
                data = data.astype(np.float32)
            self.loaded_wav_fs = fs
            self.loaded_wav_data = data[:fs * 3]  # Limitar a 3 seg para fluidez
            self.run_reconstruction()
    def capture_synth_for_recon(self):
        self.loaded_wav_fs = self.fs
        self.loaded_wav_data = self.ring_buffer.read_latest(4096)
        self.run_reconstruction()
    def run_reconstruction(self):
        pct = self.sld_keep.value()
        self.lbl_keep.setText(f"{pct} %")
        if self.loaded_wav_data is None:
            return
        x_rec, mse, ser_db = SpectralAnalyzer.reconstruct_from_top_percent(self.loaded_wav_data, pct)
        self.reconstructed_signal = x_rec
        self.lbl_metrics.setText(
            f"Métricas (Conservando {pct}% coeficientes) -> MSE: {mse:.6e} | SER: {ser_db:.2f} dB"
        )
        # Mostrar segmento de 2000 muestras para visualización clara
        limit = min(2000, len(self.loaded_wav_data))
        self.curve_orig.setData(self.loaded_wav_data[:limit])
        self.curve_rec.setData(x_rec[:limit])
    def play_reconstructed(self):
        if hasattr(self, 'reconstructed_signal'):
            sd.play(self.reconstructed_signal.astype(np.float32), self.loaded_wav_fs)
    def closeEvent(self, event):
        self.stream.stop()
        self.stream.close()
        event.accept()
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FourierSynthLabGUI()
    window.show()
    sys.exit(app.exec())
