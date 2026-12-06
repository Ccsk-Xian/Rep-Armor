
"""Upload an exported labeled dataset, saving per-image CSV and summary JSON."""

import argparse
from contextlib import ExitStack
import csv
import json
import math
from pathlib import Path
import statistics
import struct
import time
import zlib

FIELDS = (
    "image", "label", "top1", "correct", "time_ms", "cycles", "MACCs",
    "OPS_eq_2xMAC", "GMACC_per_s", "GOPS_eq", "energy_est_mJ",
)
SUMMARY = (
    "count", "correct", "top1_pct", "mean_ms", "min_ms", "max_ms",
    "MACCs", "mean_energy_est_mJ",
)


def read_reply(port, tag, timeout=45):
    end = time.monotonic() + timeout
    pending = bytearray()
    while time.monotonic() < end:
        pending.extend(port.readline(513))
        if len(pending) > 512:
            raise RuntimeError("Overlong response; check baud rate and firmware")
        if not pending.endswith(b"\n"):
            continue
        line = pending.decode("ascii", errors="strict").strip()
        pending.clear()
        fields = line.split(",")
        if fields[0] == "ERR" or line.startswith("# ERR"):
            raise RuntimeError(line)
        if fields[0] == tag:
            return fields[1:]
        if line and not line.startswith("#"):
            raise RuntimeError(f"Unexpected board response: {line}")
    raise TimeoutError(f"Did not receive {tag}; check port, close terminal, and reset the board")


def send(port, payload):
    if port.write(payload) != len(payload):
        raise RuntimeError("Short UART write; reset the board before retrying")


def read_info(port, meta):
    send(port, b"I")
    version, h, w, c, size, classes, macc, scale, zero, power, model = read_reply(port, "INFO")
    actual = (int(h), int(w), int(c), int(size), int(classes), scale.upper(), int(zero))
    expected = (*meta["shape"][1:], meta["bytes_per_image"], meta["classes"],
                meta["scale_bits"], meta["zero_point"])
    if version != "1" or actual != expected or model != Path(meta["tflite"]).stem:
        raise ValueError(f"Export does not match firmware: board model={model}, board input={actual}, "
                         f"export model={meta['tflite']}, export input={expected}")
    return dict(model=model, power_mW=int(power), MACCs=int(macc))


def transfer(port, meta, count, image_file, label_file, writer):
    info = read_info(port, meta)
    print(f"Board: {info['model']}  |  {count} {meta['split']} images", flush=True)
    send(port, b"S" + struct.pack("<I", count))
    if read_reply(port, "START", timeout=90) != [str(count)]:
        raise RuntimeError("Board accepted a different image count")

    durations, energies = [], []
    total_correct = 0
    size = meta["bytes_per_image"]
    wire_time = size * 10 / port.baudrate
    for index in range(1, count + 1):
        payload = image_file.read(size)
        label_bytes = label_file.read(2)
        if len(payload) != size or len(label_bytes) != 2:
            raise ValueError(f"Truncated export at image {index}")
        label, = struct.unpack("<H", label_bytes)
        if label >= meta["classes"]:
            raise ValueError(f"Invalid label {label} at image {index}")
        prefix = struct.pack("<II", index, label)
        crc = zlib.crc32(payload, zlib.crc32(prefix))
        send(port, b"F" + prefix + struct.pack("<I", crc))
        if read_reply(port, "READY") != [str(index)]:
            raise RuntimeError("Board ready for a different frame")
        send(port, payload)
        values = read_reply(port, "R", timeout=45 + wire_time)
        if len(values) != len(FIELDS):
            raise RuntimeError(f"Incomplete result at image {index}")
        row = dict(zip(FIELDS, values))
        prediction = int(row["top1"])
        correct = int(prediction == label)
        if (int(row["image"]) != index or int(row["label"]) != label
            or int(row["correct"]) != correct or not 0 <= prediction < meta["classes"]
            or int(row["MACCs"]) != info["MACCs"]):
            raise RuntimeError(f"Board result disagrees with sent record at image {index}")
        writer.writerow(row)
        durations.append(float(row["time_ms"]))
        if row["energy_est_mJ"] != "NA":
            energies.append(float(row["energy_est_mJ"]))
        total_correct += correct
        if index == 1 or index % 10 == 0 or index == count:
            print(f"{index}/{count}: label={label}, top1={prediction}, "
                  f"inference={row['time_ms']} ms, correct so far={total_correct}", flush=True)

    values = read_reply(port, "SUMMARY")
    if len(values) != len(SUMMARY):
        raise RuntimeError("Incomplete board summary")
    board = dict(zip(SUMMARY, values))
    top1_pct = 100 * total_correct / count
    if (int(board["count"]) != count or int(board["correct"]) != total_correct
        or abs(float(board["top1_pct"]) - top1_pct) > 0.00051):
        raise RuntimeError("Board and PC accuracy totals disagree")
    return dict(
        info, dataset=meta["dataset"], split=meta["split"], count=count, correct=total_correct,
        top1_pct=top1_pct, mean_ms=statistics.mean(durations),
        sd_ms=statistics.stdev(durations) if count > 1 else None,
        min_ms=min(durations), max_ms=max(durations),
        mean_energy_est_mJ=statistics.mean(energies) if len(energies) == count else None,
        firmware_summary=board,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="ST-LINK virtual COM port, e.g. COM5")
    parser.add_argument("--data", required=True, type=Path, help="Downloaded export directory")
    parser.add_argument("--output", required=True, type=Path, help="Prefix for CSV and JSON results")
    parser.add_argument("--limit", type=int, help="Process only this many of the exported records")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    meta = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    if (meta["format"] != "mcu-int8-v1" or meta["layout"] != "NHWC" or meta["dtype"] != "int8"
        or len(meta["shape"]) != 4 or meta["shape"][0] != 1 or meta["shape"][-1] != 3
        or meta["bytes_per_image"] != math.prod(meta["shape"])):
        parser.error("Unsupported dataset format, dimensions, or storage layout")
    images, labels = args.data / "images.int8", args.data / "labels.u16"
    if (images.stat().st_size != meta["count"] * meta["bytes_per_image"]
        or labels.stat().st_size != meta["count"] * 2):
        parser.error("Export is incomplete or does not match metadata.json")
    count = meta["count"] if args.limit is None else args.limit
    if not 1 <= count <= min(meta["count"], 1000000) or args.baud < 1:
        parser.error("Invalid image count or baud rate")
    csv_path, json_path = Path(str(args.output) + ".csv"), Path(str(args.output) + ".json")
    if csv_path.exists() or json_path.exists():
        parser.error("Result files already exist; use a new output prefix")

    import serial

    wire_seconds = meta["bytes_per_image"] * 10 / args.baud
    print(f"UART transfer alone is about {count * wire_seconds / 60:.1f} min; "
          "keep the serial terminal closed.", flush=True)
    try:
        with ExitStack() as stack:
            port = stack.enter_context(serial.Serial(
                args.port, args.baud, timeout=1, write_timeout=max(30, wire_seconds + 10)))
            x = stack.enter_context(images.open("rb"))
            y = stack.enter_context(labels.open("rb"))
            f = stack.enter_context(csv_path.open("x", encoding="utf-8", newline="", buffering=1))
            time.sleep(1.25)
            port.reset_input_buffer()
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            result = transfer(port, meta, count, x, y, writer)
    except (RuntimeError, TimeoutError, ValueError, serial.SerialException) as exc:
        parser.exit(1, f"Upload stopped: {exc}\nPartial CSV, if any: {csv_path}. Reset the board before retrying.\n")
    with json_path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f'{result["split"]} Top-1: {result["top1_pct"]:.3f}% ({result["correct"]}/{count}); '
          f'{result["mean_ms"]:.3f} ms/image. Saved {csv_path} and {json_path}.')


if __name__ == "__main__":
    main()



