# Manual 9: live plots and online monitors

[Index](README.md) · Previous chapter: [Saving and resuming your work](manual-8-files.md)

So far all the data were already there. In the laboratory they arrive a little at a time instead, and it is worth looking at them **while** they arrive: an unplugged cable or a wrong threshold is discovered at once, not at the end of the day. In this last chapter we build a plot that updates, up to the outline of an **online monitor**, the program that keeps an eye on data taking (**DAQ**, *data acquisition*).

`physcanvas` 0.8.0 or later is needed. The examples are at their best in a script run from a terminal, where a real window opens; they also work in Jupyter.

## A histogram that fills

A live plot is a loop of four steps: read, accumulate, redraw, let the window breathe. Let us simulate 300 measurements of the period of the pendulum, arriving ten at a time:

```python
import numpy as np
from physanalysis import Histogram1D
from physcanvas import Canvas

rng = np.random.default_rng(42)
h = Histogram1D(bins=20, range=(1.8, 2.2))

c = Canvas("Data taking")
c.x_title("Period [s]").y_title("Measurements")
for _ in range(30):
    new = rng.normal(2.006, 0.05, 10)       # read
    h.fill(new)                             # accumulate
    h.Draw("HIST")                            # redraw
    c.title(f"{h.entries:.0f} measurements")
    if not c.update(0.05):                    # the window breathes; if it is closed, stop
        break
c.show()
```

![The histogram at the end of data taking](img/manual-9-histogram.png)

- **`c.update(0.05)`** shows the canvas as it is at that moment and gives the window 0.05 s to respond. Without this step the loop takes all the time, and the window stays empty until the end.
- **It returns `False`** when you close the window: with `break` the program stops.
- **`c.show()`** at the end keeps the window open until you close it.
- **In Jupyter** the figure updates below the cell, and the last one remains. `update` always returns `True`: to stop earlier use the ■ button.

## An animation to save

If the frames are known in advance, `animate` prepares them all and can save them in a GIF, for a lecture or a presentation. Here is a damped pendulum, the same curve as the discharge of an RLC circuit:

```python
t = np.linspace(0, 20, 400)
angle = 10 * np.exp(-t / 8) * np.cos(2 * np.pi * t / 2.006)

c = Canvas("Damped pendulum", width=600, height=400)
c.x_title("Time [s]").y_title("Angle [degrees]")
c.x_range(0, 20).y_range(-11, 11)
curve, = c.axes.plot([], [])


def frame(n):
    curve.set_data(t[:n], angle[:n])


animation = c.animate(frame, range(0, 401, 20))
animation.save("pendulum.gif")
c.show()
```

![The last frame of the animation](img/manual-9-pendulum.png)

| | `update` | `animate` |
|---|---|---|
| who drives the loop | your program | the canvas |
| the data | arrive live | are all there already |
| result | a window that updates | a window, or a GIF |

The function given to `animate` must depend only on its argument: it is run again from the beginning to show and to save.

## How often to redraw

A drawing takes a few hundredths of a second, adding an event to a histogram much less. Redrawing at every event, one could not go beyond some tens of events per second. So **the clock decides how often to draw**, not the number of events: two to five times per second are enough for the eye.

## The outline of a monitor

One problem remains: while the program draws it does not read, and data can be lost. The solution is to divide the work into two parts that go on **together**:

- **the acquisition**, in a separate *thread*, reads one value at a time and puts it in a **queue**;
- **the monitor** empties the queue every now and then, updates the histogram and redraws.

If a drawing is slow, the data wait in the queue. Here the setup is simulated, and sends about 500 measurements per second:

```python
import queue
import threading
import time


def acquisition(data):
    rng = np.random.default_rng(1)
    for _ in range(500):
        time.sleep(0.002)                     # waits for the next value
        data.put(rng.normal(2.006, 0.05))


data = queue.Queue()
reader = threading.Thread(target=acquisition, args=(data,), daemon=True)
h = Histogram1D(bins=20, range=(1.8, 2.2))
c = Canvas("Monitor")
c.x_title("Period [s]").y_title("Measurements")

reader.start()
running = True
while running:
    running = reader.is_alive()             # before emptying the queue
    new = []
    while not data.empty():
        new.append(data.get())
    if new:
        h.fill(new)
        h.Draw("HIST")
        c.title(f"{h.entries:.0f} measurements")
    if not c.update(0.2):
        break
print(f"{h.entries:.0f} measurements")
c.show()
```

```text
500 measurements
```

![The monitor at the end](img/manual-9-monitor.png)

All 500 arrived, even though the drawings were few. `is_alive` must be read **before** emptying the queue: otherwise the data arrived at the last moment would be left out. Graphics must stay in the main program: on macOS windows work only from there.

## Connecting an instrument

With a real instrument only the `acquisition` function changes; the monitor stays the same. This is the outline:

```text
forever:
    value = read from the instrument
    write value and time to the file  <- first save
    data.put(value)                   <- then show
```

- **First save, then show**: if the monitor freezes, the data are already safe.
- **A phenomenon too fast** to be followed live, such as a transient of a few microseconds, must be recorded in blocks by the microcontroller and transferred afterwards.

The [eighth notebook](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/08_animation.ipynb) develops this outline: it adds the event rate over time to the monitor, shows how to read a serial port and contains the same examples as ROOT macros.

## Where to go next

You have seen all the main tools. To carry on:

- **The notebooks** show complete analyses: [the muon lifetime](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/01_muon_lifetime.ipynb), [signal and background](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/02_signal_and_background.ipynb), [the U boson limit](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/03_u_boson_limit.ipynb) and [muon decay](https://github.com/gmandaglio75/PhysLabTools/blob/main/notebooks_eng/04_muon_decay.ipynb).
- **The reference pages** explain every option: start from the [index](README.md).
- **The [cheat sheet](cheatsheet.md)** lists classes, methods and arguments on one page.
- **If you know ROOT**, the correspondences are in [Coming from ROOT](from-root.md).

## Summary

| To | Code |
|---|---|
| redraw while the data arrive | `c.update(0.05)` |
| stop when the window is closed | `if not c.update(0.05): break` |
| prepare an animation | `c.animate(frame, values)` |
| save it as a GIF | `animation.save("file.gif")` |
| separate acquisition and graphics | `threading.Thread`, `queue.Queue` |

All the options are on the [Plots](plots.md#plots-that-update) page.
