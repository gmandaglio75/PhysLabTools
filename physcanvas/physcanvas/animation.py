"""Figures that change while they are displayed: used by Canvas."""
from __future__ import annotations

import base64
import tempfile
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib._pylab_helpers import Gcf
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backend_bases import FigureManagerBase


def is_inline():
    """True in Jupyter with its usual static figures."""
    return "inline" in mpl.get_backend().lower()


def window(figure):
    """Manager of the figure in pyplot, or ``None`` if it was closed."""
    for manager in Gcf.figs.values():
        if manager.canvas.figure is figure:
            return manager
    return None


def refresh_inline(figure, pause):
    """Replace the output of the Jupyter cell with the figure."""
    from IPython.display import clear_output, display

    display(figure)
    # It takes effect at the next output: another update, or the figure that
    # Jupyter shows at the end of the cell. Only one figure remains.
    clear_output(wait=True)
    time.sleep(pause)


def refresh_window(figure, pause, *, first):
    """Draw the figure and let its window process the pending events."""
    if type(window(figure)) is FigureManagerBase:  # no window, as with Agg
        figure.canvas.draw()
        return
    if first:
        plt.show(block=False)
    figure.canvas.draw_idle()
    figure.canvas.start_event_loop(max(pause, 0.001))  # 0 would wait forever


class Animation(FuncAnimation):
    """Animation returned by :meth:`Canvas.animate`; Jupyter shows it as a GIF."""

    def __init__(self, figure, frame, frames, *, interval, repeat):
        self._milliseconds = interval
        # Without init_func Matplotlib would draw the first frame twice
        super().__init__(figure, frame, frames=frames, init_func=lambda: [],
                         interval=interval, repeat=repeat, cache_frame_data=False)

    def save(self, filename, writer=None, fps=None, dpi=None, **kwargs):
        """Save the animation, as a GIF or in a format known to Matplotlib."""
        if fps is None:
            fps = 1000 / self._milliseconds
        if writer is None and str(filename).lower().endswith(".gif"):
            writer = PillowWriter(fps=fps)
        super().save(str(filename), writer=writer, fps=None if writer else fps,
                     dpi=dpi or self._fig.dpi, **kwargs)

    def _repr_html_(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "animation.gif"
            self.save(path)
            data = base64.b64encode(path.read_bytes()).decode("ascii")
        return f'<img src="data:image/gif;base64,{data}">'
