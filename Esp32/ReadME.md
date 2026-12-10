ESP32-S3 ESP-DL Benchmark

Deploy and benchmark an INT8 image classifier with `224 × 224` RGB inputs. The project includes the [model and source code](main/), [prebuilt firmware](firmware/), and [sample results](results/).

**Requirements:** ESP32-S3-N16R8 (16 MB flash, 8 MB Octal PSRAM) and ESP-IDF 5.5.6 on Windows. Open **ESP-IDF 5.5 CMD** in the project root. Replace `COM6` with your board's port and close any serial monitor before flashing.

## Flash the prebuilt firmware

No rebuild is needed. Flashing replaces the current firmware and partition table.

```cmd
cd firmware
python -m esptool --chip esp32s3 -p COM6 -b 460800 --before default_reset --after hard_reset write_flash "@flash_args"
cd ..
```

## Build from source (optional)

Run from the project root if you changed the source. The first build downloads ESP-DL and its dependencies.

```cmd
idf.py set-target esp32s3
idf.py build
idf.py -p COM6 -b 460800 flash
```

If dependency downloads fail, run `set "IDF_COMPONENT_STORAGE_URL=https://components-file.espressif.cn"` and retry the build.

## Capture benchmark results

From the project root, run:

```cmd
python tools\capture_benchmark.py --port COM6 --reset --output board_run.log
```

The script resets the board and writes `board_run.log` and `board_run.csv`. Use a new output filename for each run. The firmware runs a self-test, performs 3 warm-up inferences, and times 100 fixed random inputs. Timing excludes input generation and serial output. Random inputs do not measure accuracy; energy is reported as `NA` when power is not measured.

