import sys
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QLabel, QSlider, QGroupBox, QCheckBox, QPushButton
)
from PyQt6.QtCore import Qt, QTimer
import pyqtgraph as pg
from sim import reg

pg.setConfigOptions(antialias=True)
pg.setConfigOption('background', '#1e1e1e')
pg.setConfigOption('foreground', 'w')


class Sim(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SMPS Simulator")
        self.resize(1100, 700)

        # --- Data ---
        self.num_points = 1500
        self.x = np.linspace(0, 100, self.num_points)
        self.y_i = np.full(self.num_points, np.nan)
        self.y_v = np.full(self.num_points, np.nan)

        self.iL = 0.0
        self.q = 0.0
        self.vC = 0.0
        self.phase = 0.0

        # Drawing state
        self.draw_index = 0
        self.freq = 1.0
        self.points_per_tick = 1
        self.is_paused = False

        # --- Layout ---
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        # --- Plot with dual Y-axis ---
        self.plot = pg.PlotWidget()
        self.plot.setLabel('bottom', 'Time [µs]')
        self.plot.setLabel('left', 'Current [A]', color='#ff6b6b')
        self.plot.showGrid(x=True, y=True, alpha=0.3)
        self.plot.setYRange(0, 10.0)          # left axis range (Current)

        # Left axis curve (Current)
        self.curve_i = self.plot.plot(
            pen=pg.mkPen(color='#ff6b6b', width=2.5), name="current"
        )

        # === Right axis setup ===
        self.viewbox_right = pg.ViewBox()
        self.plot.scene().addItem(self.viewbox_right)

        # Show and configure the right axis
        self.plot.showAxis('right')
        self.plot.getAxis('right').setLabel('Voltage [V]', color='#00d4ff')
        self.plot.getAxis('right').linkToView(self.viewbox_right)

        # Link X axes
        self.viewbox_right.setXLink(self.plot.getViewBox())

        # Keep the right ViewBox aligned on resize
        self.plot.getViewBox().sigResized.connect(self.update_views)
        self.update_views()

        # Right axis curve (Voltage)
        self.curve_v = pg.PlotDataItem(
            pen=pg.mkPen(color='#00d4ff', width=2.5), name="voltage"
        )
        self.viewbox_right.addItem(self.curve_v)
        self.viewbox_right.setYRange(0, 10.0)   # right axis range (Voltage)

        main_layout.addWidget(self.plot, stretch=4)

        # --- Control panel ---
        control_panel = QGroupBox("Parameters")
        control_layout = QVBoxLayout(control_panel)
        control_layout.setSpacing(12)

        self.sliders = {}
        self.labels = {}

        params = [
            ("Input Voltage [V]", "vin",        10,  300, 200, 0.1),
            ("Output Voltage [V]","vout",       10,  300, 50, 0.1),
            ("Current [A]",       "i",          10,  100, 50, 0.1),
            ("Inductor [µH]",     "l",          1,  1000, 100, 1.0),
            ("Capacitor [µF]",    "c",          1,  1000, 100, 1.0),
            ("Load [\u03A9]",     "r",          1, 1000, 10, 0.1),
            ("Freq [kHz]",        "f",          1,  500, 100, 1.0),
            ("Duty Cycle [%]",    "d",          0,  100, 50, 1.0),
            ("Drawing Speed",     "speed",     20, 800, 200, 1.0),
        ]

        for name, key, min_v, max_v, default, scale in params:
            group = QVBoxLayout()

            label = QLabel(f"{name}: {default * scale:.2f}")
            self.labels[key] = label
            group.addWidget(label)

            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setMinimum(min_v)
            slider.setMaximum(max_v)
            slider.setValue(default)
            slider.valueChanged.connect(self.on_slider_changed)

            self.sliders[key] = (slider, scale)
            group.addWidget(slider)

            control_layout.addLayout(group)

        #disable some sliders
        disable = ("i")
        for key in disable:
            slider, scale = self.sliders[key]
            slider.setEnabled(False)

        # --- Visibility & Behaviour ---
        visibility_group = QGroupBox("Visibility & Behaviour")
        visibility_layout = QVBoxLayout(visibility_group)

        self.cb_i = QCheckBox("Show Current")
        self.cb_i.setStyleSheet("color: #ff6b6b;")
        self.cb_i.setChecked(True)
        self.cb_i.stateChanged.connect(self.update_visibility)
        visibility_layout.addWidget(self.cb_i)

        self.cb_v = QCheckBox("Show Voltage")
        self.cb_v.setStyleSheet("color: #00d4ff;")
        self.cb_v.setChecked(True)
        self.cb_v.stateChanged.connect(self.update_visibility)
        visibility_layout.addWidget(self.cb_v)

        self.cb_clear = QCheckBox("Clear previous chart")
        self.cb_clear.setChecked(False)
        self.cb_clear.stateChanged.connect(self.on_clear_toggled)
        visibility_layout.addWidget(self.cb_clear)

        control_layout.addWidget(visibility_group)

        # --- Buttons ---
        buttons_layout = QHBoxLayout()

        self.pause_button = QPushButton("Pause")
        self.pause_button.clicked.connect(self.toggle_pause)
        buttons_layout.addWidget(self.pause_button)

        self.reset_button = QPushButton("Reset")
        self.reset_button.clicked.connect(self.reset_plot)
        buttons_layout.addWidget(self.reset_button)

        control_layout.addLayout(buttons_layout)

        control_layout.addStretch()
        main_layout.addWidget(control_panel, stretch=1)

        # Timer
        self.timer = QTimer()
        self.timer.timeout.connect(self.draw_next_point)

        # Initialize
        self.on_slider_changed()
        self.update_visibility()
        self.curve_i.setData(self.x, self.y_i)
        self.curve_v.setData(self.x, self.y_v)

    def update_views(self):
        """Keep the right ViewBox aligned with the main ViewBox"""
        self.viewbox_right.setGeometry(self.plot.getViewBox().sceneBoundingRect())
        self.viewbox_right.linkedViewChanged(self.plot.getViewBox(), self.viewbox_right.XAxis)

    def get_value(self, key):
        slider, scale = self.sliders[key]
        return slider.value() * scale

    def on_slider_changed(self):
        for key, (slider, scale) in self.sliders.items():
            value = slider.value() * scale
            name = {
                "vin": "Input Voltage [V]",
                "vout": "Output Voltage [V]",
                "i": "Current [A]",
                "l": "Inductor [µH]",
                "c": "Capacitor [µF]",
                "r": "Load [\u03A9]",
                "f": "Freq [kHz]",
                "d": "Duty Cycle [%]",
                "speed": "Drawing Speed",
            }[key]
            unit = " points/s" if key == "speed" else ""
            self.labels[key].setText(f"{name}: {value:.1f}{unit}")

        speed = self.get_value("speed")
        self.points_per_tick = max(1, int(speed // 30))
        interval = max(1, int(1000 * self.points_per_tick / speed))

        #print(f"points_per_tick: {self.points_per_tick} interval: {interval}")

        self.timer.setInterval(interval)

        if not self.is_paused and not self.timer.isActive():
            self.timer.start()

    def update_visibility(self):
        self.curve_i.setVisible(self.cb_i.isChecked())
        self.curve_v.setVisible(self.cb_v.isChecked())

    def on_clear_toggled(self, state):
        if self.cb_clear.isChecked():
            self.y_i[self.draw_index:] = np.nan
            self.y_v[self.draw_index:] = np.nan
            self.curve_i.setData(self.x, self.y_i)
            self.curve_v.setData(self.x, self.y_v)

    def toggle_pause(self):
        if self.is_paused:
            self.is_paused = False
            self.pause_button.setText("Pause")
            self.timer.start()
        else:
            self.is_paused = True
            self.pause_button.setText("Go")
            self.timer.stop()

    def reset_plot(self):
        self.y_i[:] = np.nan
        self.y_v[:] = np.nan
        self.draw_index = 0
        self.iL = 0.0
        self.vC = 0.0
        self.freq = 1.0
        self.phase = 0.0

        self.curve_i.setData(self.x, self.y_i)
        self.curve_v.setData(self.x, self.y_v)
        self.plot.setTitle("Reset – ready to draw", color='w', size='11pt')

    def set_value(self, key, real_value):
        """Set a slider to a real-world value"""
        slider, scale = self.sliders[key]
        position = int(round(real_value / scale))
        # Make sure the value stays inside the allowed range
        position = max(slider.minimum(), min(slider.maximum(), position))
        slider.setValue(position)

    def draw_next_point(self):
        for _ in range(self.points_per_tick):
            if self.draw_index >= self.num_points:
                self.draw_index = 0

                if self.cb_clear.isChecked():
                    self.y_i[:] = np.nan
                    self.y_v[:] = np.nan

            x_val = self.x[self.draw_index]

            # main calculations
            time_window = 100 * 10**-6 #100uS
            dt = time_window / self.num_points

            dPhase = dt * self.get_value("f") * 1000
            self.phase += dPhase

            if self.phase > 1.0:
                self.phase = 0.0

            #reg
            d = reg.reg(self.vC, self.get_value("vout"))
            print(f"{d=}")
            self.set_value("d", d)

            if self.phase < (self.get_value("d") / 100):
                self.iL += dt * (self.get_value("vin") - self.vC) / (self.get_value("l") * 10**-6)
            else:
                self.iL += dt * (0 - self.vC) / (self.get_value("l") * 10**-6)

            self.y_i[self.draw_index] = self.iL

            self.vC += dt * (self.iL - self.vC / self.get_value("r")) / (self.get_value("c") * 10**-6)
            self.y_v[self.draw_index] = self.vC

            self.draw_index += 1

        if self.draw_index < self.num_points and not self.cb_clear.isChecked():
            self.y_i[self.draw_index] = np.nan
            self.y_v[self.draw_index] = np.nan

        self.curve_i.setData(self.x, self.y_i)
        self.curve_v.setData(self.x, self.y_v)

        self.plot.setTitle(
            f"(drawing {self.draw_index}/{self.num_points})",
            color='w', size='11pt'
        )

def main() -> None:
    app = QApplication(sys.argv)
    window = Sim()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()

