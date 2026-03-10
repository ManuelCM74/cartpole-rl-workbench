from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle


def _downsample(
    states: np.ndarray, actions: np.ndarray | None, max_frames: int
) -> tuple[np.ndarray, np.ndarray | None]:
    if states.shape[0] <= max_frames:
        return states, actions

    idx = np.linspace(0, states.shape[0] - 1, num=max_frames, dtype=np.int32)
    sampled_states = states[idx]
    sampled_actions: np.ndarray | None = None
    if actions is not None and actions.size > 0:
        clipped_idx = np.clip(idx[:-1], 0, actions.size - 1)
        sampled_actions = actions[clipped_idx]
    return sampled_states, sampled_actions


def build_cartpole_animation_html(
    states: Sequence[Sequence[float]] | np.ndarray,
    actions: Sequence[int] | np.ndarray | None = None,
    interval_ms: int = 40,
    max_frames: int = 250,
) -> str:
    states_arr = np.asarray(states, dtype=np.float32)
    if states_arr.ndim != 2 or states_arr.shape[1] < 4:
        raise ValueError("states must have shape [T, 4] with CartPole observations.")

    actions_arr: np.ndarray | None = None
    if actions is not None:
        actions_arr = np.asarray(actions, dtype=np.int32)

    states_arr, actions_arr = _downsample(
        states=states_arr,
        actions=actions_arr,
        max_frames=max(10, int(max_frames)),
    )

    x_span = float(max(2.6, np.max(np.abs(states_arr[:, 0])) + 0.8))
    cart_w = 0.45
    cart_h = 0.22
    cart_y = -0.1
    pole_len = 1.0
    wheel_r = 0.05

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(-x_span, x_span)
    ax.set_ylim(-0.45, 1.35)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("Cart position")
    ax.set_yticks([])

    cart = Rectangle((-cart_w / 2.0, cart_y), cart_w, cart_h, facecolor="#1f77b4")
    ax.add_patch(cart)
    left_wheel = Circle((-0.12, cart_y - wheel_r), wheel_r, facecolor="#333333")
    right_wheel = Circle((0.12, cart_y - wheel_r), wheel_r, facecolor="#333333")
    ax.add_patch(left_wheel)
    ax.add_patch(right_wheel)

    (pole_line,) = ax.plot([], [], color="#ff7f0e", linewidth=4)
    info = ax.text(0.02, 0.95, "", transform=ax.transAxes, va="top")

    def _set_frame(frame_idx: int) -> None:
        x = float(states_arr[frame_idx, 0])
        theta = float(states_arr[frame_idx, 2])

        cart.set_xy((x - cart_w / 2.0, cart_y))
        left_wheel.center = (x - 0.12, cart_y - wheel_r)
        right_wheel.center = (x + 0.12, cart_y - wheel_r)

        pole_base_x = x
        pole_base_y = cart_y + cart_h / 2.0
        pole_tip_x = pole_base_x + pole_len * np.sin(theta)
        pole_tip_y = pole_base_y + pole_len * np.cos(theta)
        pole_line.set_data([pole_base_x, pole_tip_x], [pole_base_y, pole_tip_y])

        action_text = ""
        if actions_arr is not None and frame_idx < actions_arr.size:
            action_text = f" | action={int(actions_arr[frame_idx])}"
        info.set_text(f"t={frame_idx}{action_text}")

    def _init() -> tuple:
        _set_frame(0)
        return cart, left_wheel, right_wheel, pole_line, info

    def _update(frame_idx: int) -> tuple:
        _set_frame(frame_idx)
        return cart, left_wheel, right_wheel, pole_line, info

    ani = animation.FuncAnimation(
        fig=fig,
        func=_update,
        init_func=_init,
        frames=states_arr.shape[0],
        interval=max(10, int(interval_ms)),
        blit=True,
    )
    html = ani.to_jshtml(default_mode="once")
    plt.close(fig)
    return html


def build_state_traces_figure(
    states: Sequence[Sequence[float]] | np.ndarray, actions: Sequence[int] | np.ndarray
) -> Figure:
    states_arr = np.asarray(states, dtype=np.float32)
    actions_arr = np.asarray(actions, dtype=np.int32)

    t = np.arange(states_arr.shape[0], dtype=np.int32)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True)

    axes[0].plot(t, states_arr[:, 0], label="x")
    axes[0].plot(t, states_arr[:, 2], label="theta")
    axes[0].set_ylabel("State")
    axes[0].legend(loc="best")

    if actions_arr.size > 0:
        axes[1].step(np.arange(actions_arr.size), actions_arr, where="post")
    axes[1].set_ylabel("Action")
    axes[1].set_xlabel("Timestep")
    axes[1].set_yticks([0, 1])
    axes[1].set_ylim(-0.2, 1.2)

    fig.tight_layout()
    return fig
