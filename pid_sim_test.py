"""
TRUE PID LINE FOLLOWER SIMULATOR
Uses proper second-order control-system dynamics
"""

import tkinter as tk
from tkinter import ttk
import numpy as np

import matplotlib
matplotlib.use("TkAgg")

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


# ==========================================================
# REAL CONTROL-SYSTEM MODEL
# ==========================================================

def simulate_pid(
    Kp,
    Ki,
    Kd,
    initial_error=1.0,
    dt=0.01,
    t_end=20.0,
    mass=1.0,
    damping=2.0,
    response_gain=8.0,
):

    n = int(t_end / dt)

    t = np.linspace(0, t_end, n)

    # system states
    error = np.zeros(n)
    velocity = np.zeros(n)

    error[0] = initial_error

    # PID memory
    integral = 0.0
    prev_error = error[0]

    # output storage
    control = np.zeros(n)

    for i in range(1, n):

        e = error[i - 1]

        # ==================================================
        # PID CONTROLLER
        # ==================================================

        derivative = (e - prev_error) / dt
        prev_error = e

        # filtered derivative
        derivative *= 0.75

        integral += e * dt

        # anti-windup
        integral = np.clip(integral, -5, 5)

        u = (
            -Kp * e
            -Ki * integral
            -Kd * derivative
        )

        # actuator saturation
        u = np.clip(u, -50, 50)

        control[i] = u

        # ==================================================
        # SECOND ORDER SYSTEM
        #
        # y'' + damping*y' = gain*u
        #
        # realistic inertia + overshoot
        # ==================================================

        acceleration = (
            response_gain * u
            - damping * velocity[i - 1]
        ) / mass

        velocity[i] = (
            velocity[i - 1]
            + acceleration * dt
        )

        error[i] = (
            error[i - 1]
            + velocity[i] * dt
        )

    return t, error


# ==========================================================
# GUI
# ==========================================================

class PIDSimulator(tk.Tk):

    def __init__(self):

        super().__init__()

        self.title("PID Controller Simulator")
        self.geometry("1450x850")

        self.configure(bg="#0f1117")

        self.build_layout()
        self.build_plot()
        self.build_controls()

        self.update_plot()

    # ======================================================

    def build_layout(self):

        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=0)

        self.rowconfigure(0, weight=1)

        # plot
        self.plot_frame = tk.Frame(
            self,
            bg="#0f1117"
        )

        self.plot_frame.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=10,
            pady=10
        )

        # ==================================================
        # SCROLLABLE CONTROL PANEL
        # ==================================================

        outer = tk.Frame(
            self,
            bg="#1a1d27",
            width=400
        )

        outer.grid(
            row=0,
            column=1,
            sticky="ns",
            padx=10,
            pady=10
        )

        outer.grid_propagate(False)

        self.ctrl_canvas = tk.Canvas(
            outer,
            bg="#1a1d27",
            highlightthickness=0
        )

        scrollbar = ttk.Scrollbar(
            outer,
            orient="vertical",
            command=self.ctrl_canvas.yview
        )

        self.ctrl_canvas.configure(
            yscrollcommand=scrollbar.set
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        self.ctrl_canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.ctrl_frame = tk.Frame(
            self.ctrl_canvas,
            bg="#1a1d27"
        )

        self.ctrl_canvas.create_window(
            (0, 0),
            window=self.ctrl_frame,
            anchor="nw"
        )

        self.ctrl_frame.bind(
            "<Configure>",
            lambda e: self.ctrl_canvas.configure(
                scrollregion=self.ctrl_canvas.bbox("all")
            )
        )

        # mouse wheel scrolling
        self.ctrl_canvas.bind_all(
            "<MouseWheel>",
            self.on_mousewheel
        )

    # ======================================================

    def on_mousewheel(self, event):

        self.ctrl_canvas.yview_scroll(
            int(-1 * (event.delta / 120)),
            "units"
        )

    # ======================================================

    def build_plot(self):

        self.fig = Figure(
            figsize=(10, 7),
            facecolor="#0f1117"
        )

        self.ax = self.fig.add_subplot(111)

        self.ax.set_facecolor("#1a1d27")

        self.ax.set_title(
            "PID Step Response",
            color="white",
            fontsize=16
        )

        self.ax.set_xlabel(
            "Time (seconds)",
            color="white"
        )

        self.ax.set_ylabel(
            "Error",
            color="white"
        )

        self.ax.grid(
            True,
            color="#333333",
            linestyle="--",
            alpha=0.5
        )

        self.ax.tick_params(colors="white")

        self.ax.axhline(
            0,
            color="#7bed9f",
            linestyle="--",
            linewidth=2,
            label="Target"
        )

        self.response_line, = self.ax.plot(
            [],
            [],
            linewidth=3,
            color="#00d4ff",
            label="System Response"
        )

        self.ax.legend(
            facecolor="#1a1d27",
            labelcolor="white"
        )

        self.canvas_plot = FigureCanvasTkAgg(
            self.fig,
            master=self.plot_frame
        )

        self.canvas_plot.get_tk_widget().pack(
            fill="both",
            expand=True
        )

    # ======================================================

    def build_controls(self):

        f = self.ctrl_frame

        title = tk.Label(
            f,
            text="PID CONTROLLER",
            bg="#1a1d27",
            fg="#00d4ff",
            font=("Arial", 20, "bold")
        )

        title.pack(pady=(20, 10))

        desc = tk.Label(
            f,
            text="Real second-order dynamic system",
            bg="#1a1d27",
            fg="#aaaaaa",
            font=("Arial", 10)
        )

        desc.pack(pady=(0, 20))

        # ==================================================
        # VARIABLES
        # ==================================================

        self.kp = tk.DoubleVar(value=6.0)
        self.ki = tk.DoubleVar(value=0.0)
        self.kd = tk.DoubleVar(value=0.0)

        self.mass = tk.DoubleVar(value=1.0)
        self.damping = tk.DoubleVar(value=2.0)
        self.gain = tk.DoubleVar(value=8.0)

        self.offset = tk.DoubleVar(value=1.0)

        # ==================================================
        # SLIDERS
        # ==================================================

        self.make_slider(
            f,
            "Initial Error",
            self.offset,
            0,
            3,
            0.01
        )

        self.make_slider(
            f,
            "Kp",
            self.kp,
            0,
            20,
            0.01
        )

        self.make_slider(
            f,
            "Ki",
            self.ki,
            0,
            10,
            0.01
        )

        self.make_slider(
            f,
            "Kd",
            self.kd,
            0,
            10,
            0.01
        )

        self.make_slider(
            f,
            "System Mass",
            self.mass,
            0.2,
            5,
            0.01
        )

        self.make_slider(
            f,
            "System Damping",
            self.damping,
            0,
            10,
            0.01
        )

        self.make_slider(
            f,
            "Plant Gain",
            self.gain,
            1,
            20,
            0.01
        )

        # ==================================================
        # PRESETS
        # ==================================================

        presets = [
            ("P Only Oscillation", 6, 0, 0),
            ("Underdamped PID", 8, 0.3, 1),
            ("Good PID", 7, 0.8, 3),
            ("Overdamped", 4, 0.2, 7),
        ]

        for text, kp, ki, kd in presets:

            tk.Button(
                f,
                text=text,
                bg="#252836",
                fg="white",
                relief="flat",
                height=2,
                command=lambda p=kp, i=ki, d=kd:
                self.set_pid(p, i, d)
            ).pack(
                fill="x",
                padx=25,
                pady=5
            )

        tk.Button(
            f,
            text="RESET",
            bg="#ff4757",
            fg="white",
            relief="flat",
            font=("Arial", 11, "bold"),
            command=self.reset
        ).pack(
            fill="x",
            padx=25,
            pady=25
        )

        tk.Label(
            f,
            text="Scroll to see all controls",
            bg="#1a1d27",
            fg="#777777"
        ).pack(pady=(0, 30))

    # ======================================================

    def make_slider(
        self,
        parent,
        label,
        variable,
        minv,
        maxv,
        res
    ):

        frame = tk.Frame(
            parent,
            bg="#1a1d27"
        )

        frame.pack(
            fill="x",
            padx=25,
            pady=8
        )

        tk.Label(
            frame,
            text=label,
            bg="#1a1d27",
            fg="white"
        ).pack(anchor="w")

        tk.Label(
            frame,
            textvariable=variable,
            bg="#1a1d27",
            fg="#00ffcc",
            font=("Consolas", 12, "bold")
        ).pack(anchor="e")

        ttk.Scale(
            frame,
            from_=minv,
            to=maxv,
            variable=variable,
            orient="horizontal",
            command=lambda e: self.update_plot()
        ).pack(
            fill="x",
            pady=4
        )

    # ======================================================

    def set_pid(self, kp, ki, kd):

        self.kp.set(kp)
        self.ki.set(ki)
        self.kd.set(kd)

        self.update_plot()

    # ======================================================

    def reset(self):

        self.kp.set(7)
        self.ki.set(0.8)
        self.kd.set(3)

        self.mass.set(1.0)
        self.damping.set(2.0)
        self.gain.set(8.0)

        self.offset.set(1.0)

        self.update_plot()

    # ======================================================

    def update_plot(self):

        t, y = simulate_pid(
            self.kp.get(),
            self.ki.get(),
            self.kd.get(),
            initial_error=self.offset.get(),
            mass=self.mass.get(),
            damping=self.damping.get(),
            response_gain=self.gain.get(),
        )

        self.response_line.set_data(t, y)

        self.ax.set_xlim(0, t[-1])

        margin = max(
            np.max(np.abs(y)) * 1.2,
            0.5
        )

        self.ax.set_ylim(
            -margin,
            margin
        )

        self.canvas_plot.draw_idle()


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    app = PIDSimulator()

    app.mainloop()