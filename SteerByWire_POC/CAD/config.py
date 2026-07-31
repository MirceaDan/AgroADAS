"""AgroADAS steering PoC - centralized parametric configuration.

All geometric dimensions are defined in millimeters unless explicitly noted.
Every CAD script imports values from this file to avoid hard-coded numbers.
"""

# ---------------------------------------------------------------------------
# Core gear parameters
# ---------------------------------------------------------------------------
MODULE = 0.8
PRESSURE_ANGLE_DEG = 20.0

PINION_TEETH = 10
SECTOR_TEETH = 24

# ---------------------------------------------------------------------------
# Steering sector envelope and kinematic range
# ---------------------------------------------------------------------------
SECTOR_OUTER_DIAMETER = 50.0
SECTOR_ANGLE_DEG = 90.0
STEERING_LIMIT_DEG = 35.0

# Shared thickness values
PINION_THICKNESS = 5.0
SECTOR_THICKNESS = 5.0

# ---------------------------------------------------------------------------
# Hole and shaft interface parameters
# ---------------------------------------------------------------------------
PIVOT_DIAMETER = 3.2
MOTOR_SHAFT_DIAMETER = 3.0

# Ratio used to define D-flat position for the motor shaft hole.
# 0.78 is a practical value for common N20 D-shafts.
MOTOR_SHAFT_FLAT_RATIO = 0.78

# ---------------------------------------------------------------------------
# N20 motor body envelope
# ---------------------------------------------------------------------------
MOTOR_WIDTH = 12.0
MOTOR_HEIGHT = 10.0
MOTOR_LENGTH = 24.0

# ---------------------------------------------------------------------------
# Pinion and sector feature tuning
# ---------------------------------------------------------------------------
DEFAULT_FILLET_SEGMENTS = 10
PINION_CHAMFER = 0.35

STOP_TAB_WIDTH = 3.0
STOP_TAB_LENGTH = 4.0

# ---------------------------------------------------------------------------
# Motor mount parameters
# ---------------------------------------------------------------------------
MOTOR_MOUNT_CLEARANCE = 0.25
MOTOR_MOUNT_WALL = 2.0
MOTOR_MOUNT_BASE_THICKNESS = 3.0
MOTOR_MOUNT_BOLT_DIAMETER = 2.2
MOTOR_MOUNT_RIB_THICKNESS = 1.6

# ---------------------------------------------------------------------------
# Pivot geometry parameters
# ---------------------------------------------------------------------------
PIVOT_SPACER_DIAMETER = 10.0
PIVOT_SPACER_HEIGHT = 8.0