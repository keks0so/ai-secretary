from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable

HardwareCallback = Callable[[str], Awaitable[None] | None]


class BaseHardware(ABC):
    """Hardware abstraction for physical/software mute, offline, PTT, and record toggles."""

    @abstractmethod
    def is_muted(self) -> bool:
        """True if microphone input is muted."""

    @abstractmethod
    def is_offline_mode(self) -> bool:
        """True if external internet access must be blocked."""

    @abstractmethod
    def set_led_state(self, state: str) -> None:
        """Reflect DeviceState on physical LED ring or software indicator."""


class MockHardware(BaseHardware):
    """Software hardware emulation for macOS / desktop development and Web UI."""

    def __init__(self, *, muted: bool = False, offline: bool = False) -> None:
        self._muted = muted
        self._offline = offline
        self._led_state = "IDLE"
        self._listeners: list[HardwareCallback] = []

    def is_muted(self) -> bool:
        return self._muted

    def is_offline_mode(self) -> bool:
        return self._offline

    @property
    def led_state(self) -> str:
        return self._led_state

    def set_led_state(self, state: str) -> None:
        self._led_state = state

    def on_action(self, callback: HardwareCallback) -> None:
        if callback not in self._listeners:
            self._listeners.append(callback)

    async def _emit(self, action: str) -> None:
        for cb in list(self._listeners):
            res = cb(action)
            if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
                await res

    async def toggle_mute(self) -> bool:
        self._muted = not self._muted
        await self._emit("mute_on" if self._muted else "mute_off")
        return self._muted

    async def set_muted(self, muted: bool) -> bool:
        self._muted = muted
        await self._emit("mute_on" if self._muted else "mute_off")
        return self._muted

    async def toggle_offline(self) -> bool:
        self._offline = not self._offline
        await self._emit("offline_on" if self._offline else "offline_off")
        return self._offline

    async def set_offline_mode(self, offline: bool) -> bool:
        self._offline = offline
        await self._emit("offline_on" if self._offline else "offline_off")
        return self._offline

    async def trigger_push_to_talk(self) -> None:
        await self._emit("push_to_talk")

    async def trigger_start_meeting(self) -> None:
        await self._emit("start_meeting")

    async def trigger_stop_meeting(self) -> None:
        await self._emit("stop_meeting")


class GpioPinMap:
    """Default BCM/Jetson GPIO pin mapping for physical desk station buttons & LEDs."""

    def __init__(
        self,
        *,
        mute_switch_pin: int = 17,
        offline_switch_pin: int = 27,
        record_button_pin: int = 22,
        ptt_button_pin: int = 23,
        led_red_pin: int = 5,
        led_green_pin: int = 6,
        led_blue_pin: int = 13,
    ) -> None:
        self.mute_switch_pin = mute_switch_pin
        self.offline_switch_pin = offline_switch_pin
        self.record_button_pin = record_button_pin
        self.ptt_button_pin = ptt_button_pin
        self.led_red_pin = led_red_pin
        self.led_green_pin = led_green_pin
        self.led_blue_pin = led_blue_pin


class GpioHardware(MockHardware):
    """Physical GPIO hardware backend for Jetson Orin Nano / Raspberry Pi.

    Extends MockHardware so Web UI software buttons remain usable alongside physical
    switches. Automatically detects `Jetson.GPIO` or `RPi.GPIO` and safely degrades
    to software-only mode when running on macOS/desktop Linux without GPIO hardware.
    """

    def __init__(
        self,
        pins: GpioPinMap | None = None,
        *,
        muted: bool = False,
        offline: bool = False,
    ) -> None:
        super().__init__(muted=muted, offline=offline)
        self.pins = pins or GpioPinMap()
        self._gpio = self._try_import_gpio()
        self._initialized = False

    @staticmethod
    def _try_import_gpio():
        for mod_name in ("Jetson.GPIO", "RPi.GPIO"):
            try:
                return __import__(mod_name, fromlist=["GPIO"])
            except Exception:
                continue
        return None

    @property
    def has_physical_gpio(self) -> bool:
        return self._gpio is not None

    def setup(self) -> bool:
        """Initialize physical GPIO input/output pins if running on SBC hardware."""
        if self._gpio is None:
            return False
        gpio = self._gpio
        gpio.setmode(gpio.BCM)
        for pin in (
            self.pins.mute_switch_pin,
            self.pins.offline_switch_pin,
            self.pins.record_button_pin,
            self.pins.ptt_button_pin,
        ):
            gpio.setup(pin, gpio.IN, pull_up_down=gpio.PUD_UP)
        for pin in (self.pins.led_red_pin, self.pins.led_green_pin, self.pins.led_blue_pin):
            gpio.setup(pin, gpio.OUT, initial=gpio.LOW)
        self._initialized = True
        return True

    def read_physical_switches(self) -> None:
        """Sync mute/offline state from physical toggle switches (active-low)."""
        if not self._initialized or self._gpio is None:
            return
        gpio = self._gpio
        self._muted = gpio.input(self.pins.mute_switch_pin) == gpio.LOW
        self._offline = gpio.input(self.pins.offline_switch_pin) == gpio.LOW

    def set_led_state(self, state: str) -> None:
        super().set_led_state(state)
        if not self._initialized or self._gpio is None:
            return
        gpio = self._gpio
        colors = {
            "IDLE": (0, 1, 0),
            "LISTENING": (0, 0, 1),
            "THINKING": (1, 1, 0),
            "SPEAKING": (0, 1, 1),
            "MEETING_RECORDING": (1, 0, 0),
            "MEETING_PROCESSING": (1, 0, 1),
        }
        r, g, b = colors.get(state, (0, 1, 0))
        gpio.output(self.pins.led_red_pin, gpio.HIGH if r else gpio.LOW)
        gpio.output(self.pins.led_green_pin, gpio.HIGH if g else gpio.LOW)
        gpio.output(self.pins.led_blue_pin, gpio.HIGH if b else gpio.LOW)

    def cleanup(self) -> None:
        if self._initialized and self._gpio is not None:
            self._gpio.cleanup()
            self._initialized = False


def create_hardware(mode: str = "auto") -> MockHardware:
    """Create GpioHardware on Jetson/RPi when requested or auto-detected, else MockHardware."""
    if mode == "gpio":
        hw = GpioHardware()
        hw.setup()
        return hw
    if mode == "auto":
        hw = GpioHardware()
        if hw.has_physical_gpio:
            hw.setup()
            return hw
    return MockHardware()
