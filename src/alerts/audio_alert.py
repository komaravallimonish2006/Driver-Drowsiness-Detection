"""Non-blocking tiered audio alert manager using pygame.mixer with winsound fallback."""

from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Dict, Optional

import config


class AudioAlertManager:
    """Manages soft, urgent, and siren fatigue alerts with cooldown and mute controls."""

    def __init__(
        self,
        soft_path: Path = config.SOFT_BEEP_PATH,
        urgent_path: Path = config.URGENT_BEEP_PATH,
        siren_path: Path = config.SIREN_ALARM_PATH,
        cooldown_seconds: float = config.ALERT_COOLDOWN_SECONDS,
        enable_audio: bool = True,
    ) -> None:
        self.sound_paths: Dict[int, Path] = {
            1: Path(soft_path),
            2: Path(urgent_path),
            3: Path(siren_path),
        }
        self.cooldown_seconds = cooldown_seconds
        self.muted = False
        self.active_level = 0
        self.last_triggered_at = 0.0
        self.last_triggered_level = 0
        self._pygame = None
        self._sounds: Dict[int, object] = {}
        self._siren_playing = False
        self._lock = threading.Lock()
        self.backend = "disabled"

        if enable_audio:
            self._init_audio()

    def _init_audio(self) -> None:
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init()
            self._pygame = pygame
            for lvl in (1, 2):
                p = self.sound_paths[lvl]
                if p.exists() and p.stat().st_size > 0:
                    self._sounds[lvl] = pygame.mixer.Sound(str(p))
            self.backend = "pygame"
        except Exception:
            self._pygame = None
            try:
                import winsound  # noqa: F401
                self.backend = "winsound"
            except Exception:
                self.backend = "noop"

    def set_muted(self, muted: bool) -> bool:
        self.muted = bool(muted)
        if self.muted:
            self.stop()
        return self.muted

    def toggle_mute(self) -> bool:
        return self.set_muted(not self.muted)

    def trigger(self, level: int, now: Optional[float] = None) -> bool:
        """Trigger tiered alert (`0`=stop, `1`=soft, `2`=urgent, `3`=siren)."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if level <= 0 or self.muted:
                if self._siren_playing or self.active_level > 0:
                    self._stop_locked()
                self.active_level = 0
                return False

            level = min(3, max(1, int(level)))
            if level == self.active_level and (ts - self.last_triggered_at) < self.cooldown_seconds:
                return False
            if level < self.active_level and (ts - self.last_triggered_at) < self.cooldown_seconds:
                return False

            self.active_level = level
            self.last_triggered_at = ts
            self.last_triggered_level = level

            if self._pygame is not None:
                try:
                    if level == 3:
                        siren = self.sound_paths[3]
                        if siren.exists() and siren.stat().st_size > 0 and not self._siren_playing:
                            self._pygame.mixer.music.load(str(siren))
                            self._pygame.mixer.music.set_volume(0.9)
                            self._pygame.mixer.music.play(-1)
                            self._siren_playing = True
                    else:
                        if self._siren_playing:
                            self._pygame.mixer.music.stop()
                            self._siren_playing = False
                        snd = self._sounds.get(level)
                        if snd is not None:
                            snd.play()
                    return True
                except Exception:
                    return False

            if self.backend == "winsound":
                freq = 900 if level == 1 else (1800 if level == 2 else 2500)
                dur = 180 if level == 1 else 280
                threading.Thread(
                    target=self._play_winsound,
                    args=(freq, dur),
                    daemon=True,
                ).start()
                return True

            return True

    @staticmethod
    def _play_winsound(freq: int, dur_ms: int) -> None:
        try:
            import winsound
            winsound.Beep(freq, dur_ms)
        except Exception:
            pass

    def _stop_locked(self) -> None:
        if self._pygame is not None and self._siren_playing:
            try:
                self._pygame.mixer.music.stop()
            except Exception:
                pass
        self._siren_playing = False

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()
            self.active_level = 0

    def close(self) -> None:
        self.stop()
