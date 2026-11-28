"""Dynamic and static obstacle / target object models for 2D and 3D workspaces."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class DynamicObstacle:
    """Point/sphere obstacle or reaching target supporting static, linear, and cycling motion."""

    def __init__(
        self,
        index: int,
        center: Sequence[float],
        radius: float = 0.3,
        vel: Optional[Sequence[float]] = None,
        mode: str = "dynamic",
        goal: Optional[Sequence[float]] = None,
        cycling: bool = False,
        arrival_threshold: float = 0.05,
    ) -> None:
        self.id = int(index)
        self.radius = float(radius)
        self.init_state = np.asarray(center, dtype=float).copy()
        self.state = self.init_state.copy()
        self.dim = int(self.state.shape[0])

        if vel is None:
            self.vel = np.zeros(self.dim, dtype=float)
        else:
            self.vel = np.asarray(vel, dtype=float).copy()
        self.init_vel = self.vel.copy()

        self.mode = str(mode)
        self.goal = np.asarray(goal, dtype=float).copy() if goal is not None else None
        self.cycling = bool(cycling)
        self.arrival_threshold = float(arrival_threshold)
        self.direction = "forward"
        self.arrived = False

    @property
    def is_static(self) -> bool:
        return self.mode == "static" or bool(np.allclose(self.vel, 0.0))

    def step(self, dt: float) -> None:
        """Advance obstacle position by one time step `dt`."""
        if self.mode == "static":
            return

        if self.goal is None:
            self.state = self.state + self.vel * dt
            return

        if self.direction == "forward":
            if np.linalg.norm(self.state - self.goal) <= self.arrival_threshold:
                if self.cycling:
                    self.direction = "backward"
                    self.vel = -self.init_vel.copy()
                else:
                    self.arrived = True
                    self.vel = np.zeros(self.dim, dtype=float)
            else:
                self.state = self.state + self.vel * dt
        elif self.direction == "backward":
            if np.linalg.norm(self.state - self.init_state) <= self.arrival_threshold:
                if self.cycling:
                    self.direction = "forward"
                    self.vel = self.init_vel.copy()
                else:
                    self.arrived = True
                    self.vel = np.zeros(self.dim, dtype=float)
            else:
                self.state = self.state + self.vel * dt

    def reset(self) -> None:
        self.state = self.init_state.copy()
        self.vel = self.init_vel.copy()
        self.direction = "forward"
        self.arrived = False

    def copy(self) -> "DynamicObstacle":
        obs = DynamicObstacle(
            index=self.id,
            center=self.init_state,
            radius=self.radius,
            vel=self.init_vel,
            mode=self.mode,
            goal=self.goal,
            cycling=self.cycling,
            arrival_threshold=self.arrival_threshold,
        )
        obs.state = self.state.copy()
        obs.vel = self.vel.copy()
        obs.direction = self.direction
        obs.arrived = self.arrived
        return obs
