"""
NeuralForge AI — GPU Monitor.

Read-only NVIDIA GPU monitoring through NVML.
"""

from __future__ import annotations

import argparse
import json
import time

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import pynvml


@dataclass
class GPUInfo:
    index: int
    name: str
    uuid: str

    temperature_c: int | None
    gpu_utilization: int | None
    memory_utilization: int | None
    memory_total_mb: float | None
    memory_used_mb: float | None
    memory_free_mb: float | None
    memory_percent: float | None
    power_draw_w: float | None
    power_limit_w: float | None
    fan_speed_percent: int | None
    graphics_clock_mhz: int | None
    memory_clock_mhz: int | None

    def to_dict(self) -> dict:
        return asdict(self)


class GPUMonitor:
    VERSION = "1.0.0"
    @staticmethod
    def safe_call(function, *args):
        try:
            return function(*args)
        except pynvml.NVMLError:
            return None

    @staticmethod
    def decode(value) -> str:
        if isinstance(value, bytes):
            return value.decode(
                "utf-8",
                errors="replace",
            )

        return str(value)

    @staticmethod
    def bytes_to_mb(value) -> float:
        return round(
            value / 1024 / 1024,
            2,
        )

    @staticmethod
    def milliwatts_to_watts(value):

        if value is None:
            return None

        return round(value / 1000, 2)

    def inspect_gpu(
        self,
        index: int,
    ) -> GPUInfo:

        handle = pynvml.nvmlDeviceGetHandleByIndex(
            index,
        )

        name = pynvml.nvmlDeviceGetName(handle)
        uuid = pynvml.nvmlDeviceGetUUID(handle)

        memory = self.safe_call(
            pynvml.nvmlDeviceGetMemoryInfo,
            handle,
        )

        utilization = self.safe_call(
            pynvml.nvmlDeviceGetUtilizationRates,
            handle,
        )

        temperature = self.safe_call(
            pynvml.nvmlDeviceGetTemperature,
            handle,
            pynvml.NVML_TEMPERATURE_GPU,
        )

        power_draw = self.safe_call(
            pynvml.nvmlDeviceGetPowerUsage,
            handle,
        )

        power_limit = self.safe_call(
            pynvml.nvmlDeviceGetPowerManagementLimit,
            handle,
        )

        fan_speed = self.safe_call(
            pynvml.nvmlDeviceGetFanSpeed,
            handle,
        )

        graphics_clock = self.safe_call(
            pynvml.nvmlDeviceGetClockInfo,
            handle,
            pynvml.NVML_CLOCK_GRAPHICS,
        )

        memory_clock = self.safe_call(
            pynvml.nvmlDeviceGetClockInfo,
            handle,
            pynvml.NVML_CLOCK_MEM,
        )

        memory_percent = None

        if memory is not None and memory.total > 0:
            memory_percent = round(
                memory.used / memory.total * 100,
                2,
            )

        return GPUInfo(
            index=index,
            name=self.decode(name),
            uuid=self.decode(uuid),
            temperature_c=temperature,

            gpu_utilization=(
                utilization.gpu
                if utilization is not None
                else None
            ),

            memory_utilization=(
                utilization.memory
                if utilization is not None
                else None
            ),

            memory_total_mb=(
                self.bytes_to_mb(memory.total)
                if memory is not None
                else None
            ),

            memory_used_mb=(
                self.bytes_to_mb(memory.used)
                if memory is not None
                else None
            ),

            memory_free_mb=(
                self.bytes_to_mb(memory.free)
                if memory is not None
                else None
            ),

            memory_percent=memory_percent,

            power_draw_w=self.milliwatts_to_watts(
                power_draw,
            ),

            power_limit_w=self.milliwatts_to_watts(
                power_limit,
            ),

            fan_speed_percent=fan_speed,
            graphics_clock_mhz=graphics_clock,
            memory_clock_mhz=memory_clock,
        )

    def summary(self) -> dict:
        result = {
            "status": "unavailable",
            "version": self.VERSION,
            "mode": "read_only",
            "provider": "NVIDIA NVML",

            "checked_at": datetime.now(
                timezone.utc,
            ).isoformat(),

            "driver_version": None,
            "gpu_count": 0,
            "gpus": [],
            "errors": [],
        }

        initialized = False

        try:
            pynvml.nvmlInit()
            initialized = True

            driver = self.safe_call(
                pynvml.nvmlSystemGetDriverVersion,
            )

            if driver is not None:
                result["driver_version"] = self.decode(
                    driver,
                )

            count = pynvml.nvmlDeviceGetCount()
            result["gpu_count"] = count

            for index in range(count):
                try:
                    gpu = self.inspect_gpu(index)
                    result["gpus"].append(
                        gpu.to_dict(),
                    )
                except pynvml.NVMLError as error:

                    result["errors"].append(
                        f"GPU {index}: {error}",
                    )

            if count == 0:
                result["status"] = "unavailable"
            elif len(result["gpus"]) == count:
                result["status"] = "online"
            elif result["gpus"]:
                result["status"] = "partial"
            else:
                result["status"] = "error"

        except pynvml.NVMLError as error:

            result["errors"].append(
                str(error),
            )

        finally:
            if initialized:
                try:
                    pynvml.nvmlShutdown()
                except pynvml.NVMLError as error:
                    result["errors"].append(
                        str(error),
                    )
        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NeuralForge GPU Monitor",
    )

    parser.add_argument(
        "--watch",
        action="store_true",
        help="Continuously monitor NVIDIA GPUs",
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Refresh interval in seconds",
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error(
            "--interval must be greater than zero",
        )

    monitor = GPUMonitor()

    try:
        while True:
            print(
                json.dumps(
                    monitor.summary(),
                    indent=2,
                    ensure_ascii=False,
                ),
                flush=True,
            )

            if not args.watch:
                break

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nGPU Monitor stopped.")


if __name__ == "__main__":
    main()
