"""Production drivers behind the HAL (cameraeol.hal). Each one imports its vendor library lazily, so the
station, the simulator and the tests run without any of them installed.

    ur_rtde    Universal Robots e-Series (UR5e) through RTDE: ur_rtde (SDU Robotics), pip install ur_rtde
    genicam    GigE Vision / USB3 Vision cameras through GenTL: harvesters, pip install harvesters,
               plus the camera vendor's .cti producer
    lighting   light controller on a serial line or TCP socket: pyserial, pip install pyserial
    ../eeprom  calibration storage in the module's I2C EEPROM (24C64 class), through smbus2 on the
               companion computer or any bus object with read/write

Every driver ships a fake with the same interface (tests/test_drivers.py), so the station can be
dry-run against the whole production stack without hardware: python -m cameraeol cell dry-run.
"""
