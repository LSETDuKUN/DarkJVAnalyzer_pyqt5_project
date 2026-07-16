from typing import Sequence
import numpy as np
from PyQt5.QtWidgets import QWidget, QVBoxLayout
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from models.dataset import JVDataset


class PlotWidget(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 5), tight_layout=True)
        self.canvas = FigureCanvas(self.figure)
        self.toolbar = NavigationToolbar(self.canvas, self)

        layout = QVBoxLayout()
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)
        self.setLayout(layout)

    def plot_dark_jv(self, datasets: Sequence[JVDataset], title='Dark JV / Dark Current') -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)

        for ds in datasets:
            v = ds.voltage
            abs_j = np.abs(ds.current)
            mask = np.isfinite(v) & np.isfinite(abs_j) & (abs_j > 0)
            if not np.any(mask):
                continue
            ax.semilogy(v[mask], abs_j[mask], linewidth=2, label=ds.name)

        ax.set_xlabel("Device Voltage (V)")
        ax.set_ylabel("|Device Current| (mA/cm²)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.4)
        if datasets:
            ax.legend(loc="best", frameon=True)

        self.canvas.draw()

    def save_dark_jv_plot(self, datasets: Sequence[JVDataset], output_path: str) -> None:
        self.plot_dark_jv(datasets)
        self.figure.savefig(output_path, dpi=300)
